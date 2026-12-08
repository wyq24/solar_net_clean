import argparse
import copy
import logging
import pathlib
import timeit
import os
import re
import torch
import numpy as np
from pathlib import Path
from astropy.io import fits
from scipy.io import loadmat
from torch.utils.data import Dataset

from lib.operator import Operator
from utils.gen_imaging_weights import gen_imaging_weights
import math

#WWW====
from lib.operator import logger
#WWW ===

def remove_lightning_console_log():
    logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)
    logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.WARNING)

def save_reconstructions(reconstructions, out_dir, rec_file_ext='_rec', res_file_ext='_dirty'):
    """Saves the reconstructions of the test dataset into fits files.

    Parameters
    ----------
    reconstructions : dict[str, np.array]
        A dictionary mapping input filenames to corresponding reconstructions.\
    out_dir : str
        Path to the output directory where the reconstructions should be saved.
    rec_file_ext : str, optional
        Extension for the reconstructed image file to be saved, by default '_rec'
    res_file_ext : str, optional
        Extension for the residual dirty image file, by default '_dirty'
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    for fname, recons in reconstructions.items():
        fname = fname.split('/')[-1]
        ##logger.debug(f"fname, {fname}")
        fits.writeto(os.path.join(out_dir, fname.split(res_file_ext)[0], f'{rec_file_ext}.fits'), recons[0][1].squeeze().cpu().numpy(), overwrite=True)
        
def read_fits_as_tensor(path):
    x = fits.getdata(path)
    x = torch.tensor(x.astype(np.float64)).unsqueeze(0).unsqueeze(0)
    return x

_PRODUCT_RE = re.compile(r"^sun_id_(?P<sample_id>.+)_(?:dirty|gdth|PSF|resN\d+|recN\d+)\.fits$")


def _sample_id_from_product_name(filename):
    match = _PRODUCT_RE.match(os.path.basename(filename))
    if match:
        return match.group("sample_id")
    return None


def _first_sorted_match(directory, patterns):
    root = pathlib.Path(directory)
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if matches:
            return str(matches[0])
    return None


def _sample_patterns(sample_id, exact_suffix_patterns, legacy_suffix_patterns=()):
    patterns = [f"sun_id_{sample_id}{suffix}" for suffix in exact_suffix_patterns]
    if "_" not in sample_id:
        patterns.extend(f"sun_id_{sample_id}{suffix}" for suffix in legacy_suffix_patterns)
    return patterns

def read_uv_from_processed_mat_full_weight(mat_filename):
    cur_dict =  loadmat(mat_filename)
    if 'weight_type' in cur_dict:
        cur_dict['weight_type'] = cur_dict['weight_type'][0][0][0]
    #cur_dict['weight_type'] = cur_dict['weight_type'][0][0][0]
    for k, v in cur_dict.items():
        if isinstance(v, np.ndarray):
            cur_dict[k] = torch.tensor(v)
    cur_dict['uv'] = cur_dict['uv'].squeeze(0).squeeze(0)
    cur_dict['nWimag'] = cur_dict['nWimag'].squeeze(0)
    return cur_dict

def read_uv_from_processed_mat(mat_filename, *, make_half_weight=None):
    """
    Loads uv and imaging weights from a processed .mat file.

    Preferred path (no training-time recomputation):
      - if MAT contains a precomputed operator half-weight field (`imweight`,
        `imweight_half`, or `nWimag_half`), use it directly.

    Backward-compatible path for older MAT files:
      - derive operator half-weight from stored FULL imaging weight:
            imweight = nW * sqrt(W_img)
        where `W_img` is read from `nWimag`.

    `make_half_weight` controls fallback behavior when no explicit precomputed
    half-weight field exists:
      - None/True : derive half-weight from (`nW`, `nWimag`) [legacy behavior]
      - False     : use stored `nWimag` as-is

    Returns a dict whose `nWimag` is what training/operator should consume.
    """
    cur = loadmat(mat_filename)
    logger.debug(cur.keys())
    if 'weight_type' in cur:
        cur['weight_type'] = cur['weight_type'][0][0][0]
    #cur['weight_type'] = cur['weight_type'][0][0][0]


    # convert numpy arrays to torch tensors
    for k, v in list(cur.items()):
        if isinstance(v, np.ndarray):
            cur[k] = torch.tensor(v)

    # uv to (1,2,N) in radians already (your pipeline stores it that way)
    uv = cur['uv'].squeeze(0).squeeze(0)     # (1,2,N)
    cur['uv'] = uv.to(torch.float32)

    def _to_b1n(x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32).squeeze()
        while x.dim() < 3:
            x = x.unsqueeze(0)
        if x.shape[1] != 1:
            x = x.unsqueeze(1)
        return x

    # Prefer precomputed operator half-weight from MAT.
    precomputed_key = None
    for key in ("imweight", "imweight_half", "nWimag_half"):
        if key in cur:
            precomputed_key = key
            break

    if precomputed_key is not None:
        imweight = _to_b1n(cur[precomputed_key])
        cur['nWimag'] = imweight
        cur['imweight'] = imweight
        cur['imweight_source'] = f"mat:{precomputed_key}"
    else:
        # Backward-compatible interpretation: `nWimag` stores FULL W_img.
        W_img = _to_b1n(cur['nWimag'])
        if make_half_weight is None:
            make_half_weight = True

        if make_half_weight:
            # nW is the natural half-weight (often 1/sigma); if missing, treat as 1
            nW = _to_b1n(cur.get('nW', torch.tensor([1.0], dtype=torch.float32)))
            imweight = nW * torch.sqrt(W_img.clamp_min(0))
            cur['nWimag'] = imweight                       # half-weight for the Operator
            cur['W_img'] = W_img                           # keep full weight if you need it later
            cur['imweight'] = imweight
            cur['imweight_source'] = "derived:nW*sqrt(W_img)"
        else:
            cur['nWimag'] = W_img                          # leave as stored on demand
            cur['imweight'] = W_img
            cur['imweight_source'] = "mat:nWimag(as_is)"

    cur['nWimag'] = cur['nWimag'].squeeze(0)
    cur['imweight'] = cur['imweight'].squeeze(0)

    return cur

def read_uv_from_ms2mat_res(args, device=None):
    # args = argparse.Namespace()
    # args.data_file = cfile
    # args.super_resolution = 1.0
    # args.im_dim_x = 512
    # args.im_dim_y = 512
    # args.weight_type = 'uniform'
    # args.gen_nWimag = True
    # args.weight_gridsize = 2.0
    # args.weight_robustness = 0.0
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dict = loadmat(args.data_file)
    u = data_dict['u'].astype(np.float64).squeeze()
    v = data_dict['v'].astype(np.float64).squeeze()
    logger.debug(f"y_ms2mat shape: {data_dict['y'].shape}")
    data_dict.update({'y':torch.from_numpy(np.expand_dims(np.expand_dims(np.squeeze(data_dict['y']), axis=0), axis=0))})

    # convert the UV values:
    N_pix = args.im_dim_x
    pix_arcsec = float(getattr(args, "cell_arcsec", 4.80132))
    # arcsec → radians:
    pix_rad = pix_arcsec * np.pi / (180.0 * 3600.0)

    u_rad = 2 * np.pi * u * pix_rad # now in [−π,π]
    v_rad = 2 * np.pi * v * pix_rad
    logger.debug(f"The maximum U is {np.nanmax(u_rad)} while the maximum V is {np.nanmax(v_rad)}")

    # package for your NUFFT (e.g. torchkbnufft expects shape (1,2,n_vis)):
    uv = torch.tensor(np.stack([-v_rad, u_rad], axis=0)[None, ...])
    save_arr(uv.squeeze()[0], "dbg_io_new/u_rad")
    logger.debug(f"current uv shape is {uv.shape}")
    #if uv.size(-1) == 2:
    #    uv = uv.permute(0, 2, 1)

    data_dict.update({"uv": uv})
    data_dict.update({"u": u})
    data_dict.update({"v": v})

    try:
        if data_dict['nW'].shape[-1] == 1 or data_dict['nW'].shape[-1] == data_dict['u'].shape[-1]:
            nW = data_dict['nW']
        else:
            tau_index, nW_unique = zip(*sorted(zip(data_dict['tau_index'].squeeze(), data_dict['nW'].squeeze())))
            tau_index = tau_index + (max(data_dict['u'].shape),)
            nW = np.zeros(max(data_dict['u'].shape))
            for i in range(len(tau_index) - 1):
                nW[tau_index[i]:tau_index[i + 1]] = nW_unique[i]
        nW = torch.tensor(nW.squeeze().astype(np.float32))
        while nW.dim() < 3:
            nW = nW.unsqueeze(0)
        print('INFO: using provided nW.')

    except:
        # raise ValueError(f'Imaging weights nW not found in the uv file.')
        nW = torch.tensor([1])
    nW = nW.to(device)
    #save_arr(nW.squeeze(), 'dbg_io/nw')
    data_dict.update({'nW': nW})

    print("Generating imaging weights ...")
    print(f'Weight type: {args.weight_type}')
    if args.weight_type == "briggs":
        if 'weight_robustness' not in data_dict:
            match args.weight_robustness:
                case "random":
                    weight_robustness = (
                        args.weight_robustness_min
                        + (args.weight_robustness_max - args.weight_robustness_min) * np.random.uniform()
                    )
                case "zero":
                    weight_robustness = 0.0
        else:
            weight_robustness = data_dict["weight_robustness"]
        print(f'Weight robustness: {args.weight_robustness}') #WWW
    else:
        weight_robustness = None
    nWimag = gen_imaging_weights(
        u=data_dict["uv"][0, 1, :].clone(),
        v=-data_dict["uv"][0, 0, :].clone(),
        nW=data_dict["nW"],
        im_size=(args.im_dim_x, args.im_dim_y),
        weight_type=args.weight_type,
        weight_gridsize=args.weight_gridsize,
        weight_robustness=args.weight_robustness #WWW
    )
    nWimag = nWimag.to(device)
    data_dict.update({'nWimag': nWimag})

    return data_dict

def read_uv(args: argparse.Namespace,
            im_size: tuple,
            device=torch.device('cpu'), 
            multi_noise : bool = False):
    """Read u, v and imweight from specified path.

    Parameters
    ----------
    uv_path : str
        Path to the file containing u, v and imweight.
    fname_uv : str
        Filename of the uv file.
    imweight_name : str, optional
        Specific name of variable containing the weighting to be used in the uv file, by default 'nWimag'.
    device : torch.device, optional
        Device to be used, by default torch.device('cpu')

    Returns
    -------
    uv: torch.Tensor
        Fourier sampling pattern, shape (2, N)
    imweight : torch.Tensor
            Weighting to be applied to the measurement, shape (1, N)
    """
    
    # load provided uv_file_path
    uv_file = loadmat(args.data_file)
    if 'super_resolution' in uv_file and uv_file['super_resolution'].item() != super_resolution:
        print(f'WARNING: super resolution in the uv file ({uv_file["super_resolution"].item()}) does not match the provided super resolution ({super_resolution}).')
        print(f'WARNING: overwriting specified super resolution with the one found in the uv file.')
        super_resolution = uv_file['super_resolution'].item()
    else:
        super_resolution = args.super_resolution
    ##logger.debug(f"current super-resolution is {super_resolution}")
    
    # read u and v
    u = uv_file['u'].astype(np.float64).squeeze()
    v = uv_file['v'].astype(np.float64).squeeze()
    # u_ori = copy.deepcopy(u)
    # v_ori = copy.deepcopy(u)
    # uv_ori = torch.tensor(np.stack((-v_ori, u_ori), axis=1)).unsqueeze(0)
    # if uv_ori.size(-1) == 2:
    #     uv_ori = uv_ori.permute(0, 2, 1)
    # uv_ori = uv_ori.to(device)
    #data_dict = {'uv_ori': uv_ori}



    uv = torch.tensor(np.stack((-v, u), axis=1)).unsqueeze(0)
    if uv.size(-1) == 2:
        uv = uv.permute(0, 2, 1)
    max_proj_baseline = torch.sqrt(torch.max(uv[:, 0,:]**2 + uv[:, 1,:]**2)).item()

    # # if uv coordinates are in meters, convert to wavelength
    # if 'unit' in uv_file:
    #     if uv_file['unit'].item() == 'm':
    #         print('INFO: converting uv coordinate unit from meters to wavelength.')
    #         from scipy.constants import c
    #         wavelength = c / uv_file['frequency'].item()
    #         uv = uv / wavelength
    

    # convert uv coordinates to radians
    uv = uv * torch.pi / (super_resolution * max_proj_baseline)
    uv = uv.to(device)
    data_dict = {'uv': uv}
    #data_dict.update({'uv_ori': uv_ori})

    try:
        if uv_file['nW'].shape[-1] == 1 or uv_file['nW'].shape[-1] == uv_file['u'].shape[-1]:
            nW = uv_file['nW']
        else:
            tau_index, nW_unique = zip(*sorted(zip(uv_file['tau_index'].squeeze(), uv_file['nW'].squeeze())))
            tau_index = tau_index + (max(uv_file['u'].shape),)
            nW = np.zeros(max(uv_file['u'].shape))
            for i in range(len(tau_index)-1):
                nW[tau_index[i]:tau_index[i+1]] = nW_unique[i]
        nW = torch.tensor(nW.squeeze().astype(np.float32))
        while nW.dim() < 3:
            nW = nW.unsqueeze(0)
        print('INFO: using provided nW.')
        
    except:
        # raise ValueError(f'Imaging weights nW not found in the uv file.')
        nW = torch.tensor([1])
    nW = nW.to(device)
    data_dict.update({'nW': nW})
    data_dict['y'] = uv_file['y']

    # read image weighting according to specified imweight_name (nWimag by default)
    if not args.gen_nWimag:
        try:
            print(f'INFO: using provided imaging weights "{args.imweight_name}".')
            nWimag = torch.tensor(uv_file[args.imweight_name].astype(np.float32).squeeze()).unsqueeze(0).unsqueeze(0)
        except:
            raise ValueError(f'Imaging weights {args.imweight_name} not found in the uv file.')
    else:
        print("Generating imaging weights ...")
        print(f'Weight type: {args.weight_type}')
        if args.weight_type == "briggs":
            if 'weight_robustness' not in data_dict:
                match args.weight_robustness:
                    case "random":
                        weight_robustness = (
                            args.weight_robustness_min
                            + (args.weight_robustness_max - args.weight_robustness_min) * np.random.uniform()
                        )
                    case "zero":
                        weight_robustness = 0.0
            else:
                weight_robustness = data_dict["weight_robustness"]
            print(f'Weight robustness: {args.weight_robustness}') #WWW
        else:
            weight_robustness = None
        nWimag = gen_imaging_weights(
            u=data_dict["uv"][0, 1, :].clone(), 
            v=-data_dict["uv"][0, 0, :].clone(), 
            nW=data_dict["nW"], 
            im_size=im_size, 
            weight_type=args.weight_type, 
            weight_gridsize=args.weight_gridsize, 
            weight_robustness=args.weight_robustness #WWW
        )
    nWimag = nWimag.to(device)
    data_dict.update({'nWimag': nWimag})
   
        
    if multi_noise:
        assert 'time' in uv_file, 'time vector not found in the uv file.'
        data_dict.update({'time': torch.tensor(uv_file['time'].squeeze()).to(device)})
    
    return data_dict




def infer_dirty_path(gdth_path):
    """
    Convert ..._gdth.fits → ..._dirty.fits
    Adjust to your on-disk naming convention if different.
    """
    dirty_parent = Path(str(gdth_path.parent)+'_dirty')
    #print("!!!!!!!!!!!!!!!!!!!!!!!1",dirty_parent/gdth_path.name.replace('_gdth', '_dirty'))
    return dirty_parent/gdth_path.name.replace('_gdth', '_dirty')
def infer_psf_path(gdth_path):
    """
    Convert ..._gdth.fits → ..._PSF.fits
    Adjust to your on-disk naming convention if different.
    """
    dirty_parent = Path(str(gdth_path.parent)+'_PSF')
    #print("!!!!!!!!!!!!!!!!!!!!!!!1",dirty_parent/gdth_path.name.replace('_gdth', '_dirty'))
    return dirty_parent/gdth_path.name.replace('_gdth', '_PSF')

def read_fits_as_tensor(path, device='cpu'):
    arr = fits.getdata(path).astype(np.float32)
    if arr.ndim == 2:       # [H,W] → [1,H,W]
        arr = np.expand_dims(arr, 0)
    return torch.tensor(arr, device=device)

# ---------------------------------------------------------------
def get_data(args, device, res_device, filename):
    """
    Key changes:
      1. Read dirty directly from the <gdth-matching dirty.fits> on disk;
      2. Use ground-truth + Operator forward to generate synthetic dirty;
      3. Optionally save dirty_diff = hard_disk_dirty − synthetic_dirty for debugging.
    """
    im_size = (args.im_dim_x, args.im_dim_y)
    #op = Operator(im_size=im_size, op_type=args.operator_type, device=res_device)
    op = Operator(
        im_size_out=im_size,
        cell_arcsec=float(getattr(args, "cell_arcsec", 4.80132)),
        pad_factor=1.5,
        device=device,
    )

    # ---------- 1·Read uv / imweight ----------
    assert str(args.data_file).endswith('.mat'), "This implementation assumes .mat stores (u,v,nWimag)"



    # ---------- 2·Ground truth ----------
    assert args.gdth_file is not None, "gdth_file must be provided"
    gdth = read_fits_as_tensor(args.gdth_file, device=device)        # [1,H,W]
    gdth = gdth.unsqueeze(1)

    # ---------- 3·Read dirty from disk ----------
    dirty_path = infer_dirty_path(args.gdth_file)
    assert os.path.exists(dirty_path), f"dirty file not found: {dirty_path}"
    dirty = read_fits_as_tensor(dirty_path, device=device)
    # fits.writeto(os.path.join(args.output_path, 'dirty.fits'),
    #              dirty.clone().squeeze().numpy(force=True),
    #              overwrite=True)

    # ---------- 4·Generate synthetic dirty from GT + uv ----------
    ts = timeit.default_timer()

    mat_dict = read_uv_from_processed_mat(args.data_file)
    uv_t = mat_dict["uv"].unsqueeze(0)
    nWimag_t = mat_dict["nWimag"].unsqueeze(0)
    print(f"uv_t !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!{uv_t.shape}")
    print(f"nWimag_t !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!{nWimag_t.shape}")
    op.set_uv_imweight(uv_t, nWimag_t)

    dirty = dirty.unsqueeze(0)

    syn_time = timeit.default_timer() - ts
    #logger.info(f"time to synthesize dirty from GDTH: {syn_time:.4f}s")

    # ---------- 5·DEBUG: Save three images for pixel-level comparison ----------
    #       For full training, comment out this entire DEBUG block
    # if args.verbose:
    #     save_arr(dirty.squeeze().cpu().numpy(),      'dbg_io/dirty_disk')
    #     save_arr(dirty_syn.squeeze().cpu().numpy(),  'dbg_io/dirty_synth')
    #     diff = (dirty - dirty_syn).abs().squeeze().cpu().numpy()
    #     save_arr(diff,                               'dbg_io/dirty_diff')
    #     logger.info(f"DEBUG - dirty L2 diff = {np.linalg.norm(diff):.4e}")

    # ---------- 6·PSF ----------
    #PSF = op.gen_PSF(oversampling=1, normalize=False)
    psf_path = infer_psf_path(args.gdth_file)
    PSF = fits.getdata(psf_path)
    cheader = fits.getheader(psf_path)
    cbarea = [cheader['psf_sum']]
    cbarea = np.expand_dims(cbarea, axis=0)
    if PSF.dtype.byteorder not in ('=', '|'):  # non-native byte order (and not byte-order-insensitive)
        PSF = PSF.astype(np.float32).view(PSF.dtype.newbyteorder('='))
    else:
        PSF = PSF.astype(np.float32)
    PSF = torch.tensor(PSF)

    op.set_PSF(PSF,cbarea)
    #PSF = torch.zeros(gdth.shape, dtype=torch.float32)
    #PSF = 0.0
    #PSF = np.zeros_like(gdth)
    #PSF = torch.tensor(PSF)


    #PSF = np.expand_dims(PSF / PSF.max(), axis=0)


    data = {
        'dirty': dirty,      # ← directly from disk
        'gdth':  gdth,
        'uv':    uv_t,
        'nWimag': nWimag_t,
        'fname': filename,
        'psf':   PSF,
        'barea': cbarea,
    }
    return data, op, syn_time

class Data_N1(Dataset):
    """
    A PyTorch Dataset that provides access to image slices.
    """

    def __init__(self, hparams, data_partition, transform):
        self.transform = transform
        self.dirty = []
        self.clean = []
        self.mat_files = []
        self.uv = []  # keep in sync with self.res / self.rec
        self.nWimag = []
        self.hparams = hparams
        root = os.path.join(self.hparams.data_path, f'{data_partition}') # ground truth
        #root2 = os.path.join(self.hparams.data_path, f'{data_partition}{self.hparams.res_ext}') # dirty/ residual dirty
        root2 = os.path.join(self.hparams.data_path, f'{data_partition}{self.hparams.res_file_ext}') # dirty/ residual dirty WWW!!!!!
        mat_path = os.path.join(self.hparams.data_path, f'{data_partition}{self.hparams.mat_ext}') # dynamic range of the exponentiated image (1/a)
        if self.hparams.layers > 1:
            self.PSF = []
            PSF_path = os.path.join(self.hparams.data_path,
                                   f'{data_partition}{self.hparams.PSF_file_ext}')  # dynamic range of the exponentiated image (1/a)
            #logger.debug(f"PSF_path, {os.path.exists(PSF_path)}")

        files_dt = list(pathlib.Path(root2).iterdir())

        for fname in sorted(files_dt):
            dirty_pth = str(fname.resolve())

            # Try reading the dirty image
            try:
                im = fits.getdata(dirty_pth)
                ##logger.debug(f"shape of im is {im.shape}")
                im = np.expand_dims(im, 0)
                num_slices = im.shape[0]
                dirty_entries = [(dirty_pth, slice) for slice in range(num_slices)]
            except Exception as e:
                print(f"Failed to read dirty image: {dirty_pth}, error: {e}")
                continue

            # Match all companion products by the full sample id. For Wulver
            # multi-SPW data this includes date, slot, and channel.
            dirty_basename = os.path.basename(dirty_pth)
            sample_id = _sample_id_from_product_name(dirty_basename)

            if sample_id:
                # Build possible ground-truth filename patterns
                possible_gt_names = _sample_patterns(
                    sample_id,
                    ["_gdth.fits"],
                    ["_gdth.fits", "_*_gdth.fits"],
                )

                # Try to find matching ground-truth file
                clean_pth = _first_sorted_match(root, possible_gt_names)

                if clean_pth:
                    #print(f"clean path is {clean_pth}")
                    #try:
                    if True:
                        im = fits.getdata(clean_pth)
                        im = np.expand_dims(im, 0)
                        num_slices = im.shape[0]
                        clean_entries = [(clean_pth, slice) for slice in range(num_slices)]
                        psf_entries = []

                        # # ---- PSF handling (if needed) ----
                        if self.hparams.layers > 1:
                            # Find PSF files using similar patterns
                            possible_psf_names = _sample_patterns(
                                sample_id,
                                ["_PSF.fits"],
                                ["_PSF.fits", "_*_PSF.fits"],
                            )

                            #you have to skipped the PSF dealing with high-freq case (really big PSF)
                            PSF_pth = _first_sorted_match(PSF_path, possible_psf_names)
                            #PSF_path = self.hparams.PSF_path

                            if PSF_pth:
                                try:
                                    im = fits.getdata(PSF_pth)
                                    im = np.expand_dims(im, 0)
                                    num_slices = im.shape[0]
                                    psf_entries = [(PSF_pth, slice) for slice in range(num_slices)]
                                except Exception as e:
                                    print(f"Failed to read PSF file: {PSF_pth}, error: {e}")
                                    continue
                            else:
                                print(f"[N1] No PSF file matched sample {sample_id}, skipping sample")
                                continue

                        # ---- MAT file handling ----
                        # Also match corresponding .mat file with patterns
                        possible_mat_names = _sample_patterns(
                            sample_id,
                            [".mat"],
                            [".mat", "_*.mat"],
                        )

                        mat_file = _first_sorted_match(mat_path, possible_mat_names)
                        #logger.debug(f"Current mat_pat is {mat_path}, pattern is {pattern}") #WWW

                        if mat_file:
                            entry_counts = [len(dirty_entries), len(clean_entries)]
                            if self.hparams.layers > 1:
                                entry_counts.append(len(psf_entries))
                            if len(set(entry_counts)) != 1:
                                print(f"Data_N1: slice-count mismatch for sample {sample_id}: {entry_counts}")
                                continue
                            self.dirty += dirty_entries
                            self.clean += clean_entries
                            if self.hparams.layers > 1:
                                self.PSF += psf_entries
                            self.mat_files.extend([mat_file] * len(dirty_entries))
                        else:
                            print(f"Data_N1: no .mat file matched sample {sample_id}")
                            continue

                    else:
                        print("debug")
                    #except Exception as e:
                    #    print(f"Failed to read ground-truth file: {clean_pth}, error: {e}")
                    #    continue
                else:
                    print(f"No ground-truth file matched sample {sample_id}, skipping sample")
                    continue
            else:
                print(f"Could not extract sample id from filename {dirty_basename}, skipping sample")
                continue

        # Ensure lists have consistent lengths
        sample_counts = [len(self.dirty), len(self.clean), len(self.mat_files)]
        if self.hparams.layers > 1:
            sample_counts.append(len(self.PSF))
        min_len = min(sample_counts)
        if min_len == 0:
            raise ValueError(f"No usable training samples found! Dir: {root}")

        self.dirty = self.dirty[:min_len]
        self.clean = self.clean[:min_len]

        if self.hparams.layers > 1:
            if len(self.PSF) > min_len:
                self.PSF = self.PSF[:min_len]

        if len(self.mat_files) > min_len:
            self.mat_files = self.mat_files[:min_len]

        print('Number of dirty images:', len(self.dirty))
        print('Number of ground truth images:', len(self.clean))
        if self.hparams.layers > 1:
            print('Number of PSF images:', len(self.PSF))


    def __len__(self):
        return len(self.dirty)

    def __getitem__(self, i):
        fname, slice = self.clean[i]
        fname_dt, slice_dt = self.dirty[i]

        original_image = np.expand_dims(fits.getdata(fname), axis=0)  # Adding a channel dimension. shape of output is [1, W, H]
        dirty = np.expand_dims(fits.getdata(fname_dt), axis=0)  # Adding a channel dimension. shape of output is [1, W, H]

        if self.hparams.layers > 1:
            fname_PSF, slice_PSF = self.PSF[i]
            PSF = fits.getdata(fname_PSF)
            cheader = fits.getheader(fname_PSF)
            cbarea = [cheader['psf_sum']]
            cbarea = np.expand_dims(cbarea, axis=0)
            #PSF = np.expand_dims(PSF/PSF.max(), axis=0)
            PSF = np.expand_dims(PSF, axis=0)

            #uv = fits.getdata(fname_uv)
        else:
            PSF = 0.
            # Keep batch schema stable for layers==1; Operator.set_PSF expects barea.
            cbarea = np.expand_dims([1.0], axis=0)
        #
        # logger.debug(f"PSF shape: {PSF.shape, type(PSF)}")

        #PSF = 0.0
        #PSF = np.zeros_like(dirty)


        #======================================================================

        data_dict = read_uv_from_processed_mat(self.mat_files[i])
        uv_t = data_dict["uv"]
        nWimag_t = data_dict["nWimag"]


        try:
            a_expo = data_dict['a_expo'].squeeze()
        except:
            a_expo = 0.
        ##logger.debug(f"a_expo, {a_expo}")
        return self.transform(original_image, dirty, PSF, fname_dt.split('/')[-1], slice, a_expo, uv=uv_t, nWimag=nWimag_t, barea = cbarea)

class Data_Ni(Dataset):
    """
    A PyTorch Dataset that provides access to image slices.
    """

    def __init__(self, hparams, data_partition, transform): #WWW
        from lib.operator import logger #WWW
        self.transform = transform
        self.res = []
        self.clean = []
        self.rec = []
        self.uv = []  # keep in sync with self.res / self.rec
        self.nWimag = []


        self.mat_files = []
        self.hparams = hparams
        root = os.path.join(self.hparams.data_path, f'{data_partition}')  # ground truth
        ##logger.debug(f"root ,  {root}")  #WWW
        #root2 = os.path.join(self.hparams.data_path, f'{data_partition}{self.hparams.res_ext}')  # residual dirty
        root2 = os.path.join(self.hparams.data_path, f'{data_partition}{self.hparams.res_file_ext}')  # residual dirty
        ##logger.debug(f"root2 ,  {root2}")  #WWW
        root3 = os.path.join(self.hparams.data_path, f'{data_partition}{self.hparams.rec_file_ext}')  # reconstruction
        ##logger.debug(f"root3 ,  {root3}")  #WWW
        mat_path = os.path.join(self.hparams.data_path,
                                f'{data_partition}{self.hparams.mat_ext}')  # dynamic range of the exponentiated image (1/a)
        PSF_path = os.path.join(self.hparams.data_path,
                                f'{data_partition}{self.hparams.PSF_file_ext}')  # dynamic range of the exponentiated image (1/a)
        ##logger.debug(f"mat_path ,  {mat_path}")  #WWW

        if self.hparams.layers > 1:
            self.PSF = []
            #PSF_path = self.hparams.PSF_path
        ##logger.debug(f"PSF_path ,  {PSF_path}")  # WWW

        files_res = list(pathlib.Path(root2).iterdir())
        ##logger.debug(f"files_res ,  {files_res}")

        for fname in sorted(files_res):
            res_pth = str(fname.resolve())
            ##logger.debug(f"res_pth ,  {res_pth}")

            # Try reading residual image
            try:
                im = fits.getdata(res_pth)
                im = np.expand_dims(im, 0)
                num_slices = im.shape[0]
                res_entries = [(res_pth, slice) for slice in range(num_slices)]
            except Exception as e:
                print(f"Failed to read residual image: {res_pth}, error: {e}")
                continue

            # Match all companion products by the full sample id. For Wulver
            # multi-SPW data this includes date, slot, and channel.
            res_basename = os.path.basename(res_pth)
            sample_id = _sample_id_from_product_name(res_basename)

                # Build possible ground-truth filename patterns
            if sample_id:
                possible_gt_names = _sample_patterns(
                    sample_id,
                    ["_gdth.fits"],
                    ["_gdth.fits", "_*_gdth.fits"],
                )

                # Try to find matching ground-truth file
                clean_pth = _first_sorted_match(root, possible_gt_names)

                if clean_pth:
                    ##logger.debug(f"clean_pth ,  {clean_pth}")  # WWW
                    try:
                        im = fits.getdata(clean_pth)
                        im = np.expand_dims(im, 0)
                        num_slices = im.shape[0]
                        clean_entries = [(clean_pth, slice) for slice in range(num_slices)]
                        rec_entries = []
                        psf_entries = []

                        # Build possible reconstruction filename patterns
                        possible_rec_names = _sample_patterns(
                            sample_id,
                            [f"{self.hparams.rec_file_ext}.fits", "_recN*.fits"],
                            [f"{self.hparams.rec_file_ext}.fits", "_recN*.fits", "_*_recN*.fits"],
                        )

                        # Try to find matching reconstruction image
                        rec_pth = _first_sorted_match(root3, possible_rec_names)

                        if rec_pth:
                            ##logger.debug(f"rec_pth ,  {rec_pth}")  # WWW

                            try:
                                im = fits.getdata(rec_pth)
                                im = np.expand_dims(im, 0)
                                num_slices = im.shape[0]
                                rec_entries = [(rec_pth, slice) for slice in range(num_slices)]
                            except Exception as e:
                                print(f"Failed to read reconstruction image: {rec_pth}, error: {e}")
                                continue
                        else:
                            print(f"No reconstruction image matched sample {sample_id}, skipping sample")
                            continue

                        # you have to skipped the PSF dealing with high-freq case (really big PSF)
                        # # ---- PSF handling (if needed) ----
                        if self.hparams.layers > 1:
                            # Find PSF files using similar patterns
                            possible_psf_names = _sample_patterns(
                                sample_id,
                                ["_PSF.fits"],
                                ["_PSF.fits", "_*_PSF.fits"],
                            )

                            PSF_pth = _first_sorted_match(PSF_path, possible_psf_names)

                            if PSF_pth:
                               # #logger.debug(f"PSF_pth ,  {PSF_pth}")  # WWW

                                try:
                                    im = fits.getdata(PSF_pth)
                                    im = np.expand_dims(im, 0)
                                    num_slices = im.shape[0]
                                    psf_entries = [(PSF_pth, slice) for slice in range(num_slices)]
                                except Exception as e:
                                    print(f"Failed to read PSF file: {PSF_pth}, error: {e}")
                                    continue
                            else:
                                print(f"[Ni] No PSF file matched sample {sample_id}, skipping sample")
                                continue

                        # ---- MAT file handling ----
                        # Also match corresponding .mat file with patterns
                        possible_mat_names = _sample_patterns(
                            sample_id,
                            [".mat"],
                            [".mat", "_*.mat"],
                        )

                        mat_file = _first_sorted_match(mat_path, possible_mat_names)
                        #logger.debug(f"mat_path ,  {mat_path}, {pattern}")  # WWW

                        if mat_file:
                            #logger.debug(f"mat_file ,  {mat_file}")  # WWW

                            entry_counts = [len(res_entries), len(clean_entries), len(rec_entries)]
                            if self.hparams.layers > 1:
                                entry_counts.append(len(psf_entries))
                            if len(set(entry_counts)) != 1:
                                print(f"Data_Ni: slice-count mismatch for sample {sample_id}: {entry_counts}")
                                continue
                            self.res += res_entries
                            self.clean += clean_entries
                            self.rec += rec_entries
                            if self.hparams.layers > 1:
                                self.PSF += psf_entries
                            self.mat_files.extend([mat_file] * len(res_entries))
                        else:
                            print(f"No .mat file matched sample {sample_id}")
                            continue

                    except Exception as e:
                        print(f"Failed to read ground-truth file: {clean_pth}, error: {e}")
                        continue
                else:
                    print(f"No ground-truth file matched sample {sample_id}, skipping sample")
                    continue
            else:
                print(f"Could not extract sample id from filename {res_basename}, skipping sample")
                continue

        # Ensure lists have consistent lengths
        sample_counts = [len(self.res), len(self.clean), len(self.rec), len(self.mat_files)]
        if self.hparams.layers > 1:
            sample_counts.append(len(self.PSF))
        min_len = min(sample_counts)
        if min_len == 0:
            raise ValueError(f"No usable training samples found! Dir: {root}")

        self.res = self.res[:min_len]
        self.clean = self.clean[:min_len]
        self.rec = self.rec[:min_len]

        if self.hparams.layers > 1:
            if len(self.PSF) > min_len:
                self.PSF = self.PSF[:min_len]

        if len(self.mat_files) > min_len:
            self.mat_files = self.mat_files[:min_len]

        print('Number of res images:', len(self.res))
        print('Number of clean images:', len(self.clean))
        print('Number of rec images:', len(self.rec))
        if self.hparams.layers > 1:
            print('Number of PSF images:', len(self.PSF))

    def __len__(self):
        return len(self.res)

    def __getitem__(self, i):
        fname, slice = self.clean[i]
        fname_res, slice_res = self.res[i]
        fname_rec, slice_rec = self.rec[i]

        original_image = np.expand_dims(fits.getdata(fname),
                                        axis=0)  # Adding a channel dimension. shape of output is [1, W, H]
        res = np.expand_dims(fits.getdata(fname_res),
                             axis=0)  # Adding a channel dimension. shape of output is [1, W, H]
        rec = np.expand_dims(fits.getdata(fname_rec), axis=0)

        if self.hparams.layers > 1:
            fname_PSF, slice_PSF = self.PSF[i]
            PSF = fits.getdata(fname_PSF)
            #PSF = np.expand_dims(PSF / PSF.max(), axis=0)
            PSF = np.expand_dims(PSF, axis=0)
            cheader = fits.getheader(fname_PSF)
            cbarea = [cheader['psf_sum']]
            cbarea = np.expand_dims(cbarea, axis=0)
        else:
            PSF = 0.
            # Keep batch schema stable for layers==1; Operator.set_PSF expects barea.
            cbarea = np.expand_dims([1.0], axis=0)

        #PSF = 0.0
        #PSF = torch.zeros(rec.shape, dtype=torch.float32)
        #PSF = np.zeros_like(rec)


        data_dict = read_uv_from_processed_mat(self.mat_files[i])
        uv_t = data_dict["uv"]
        nWimag_t = data_dict["nWimag"]


        save_arr(uv_t, f'dbg_io/uv_t_from_read_uv')
        save_arr(nWimag_t, f'dbg_io/nWimag_t_from_read_uv')

        try:
            a_expo = data_dict['a_expo'].squeeze()
        except:
            a_expo = 0.
        #     except:
        #         try:
        #             a_expo = mat_file['expo_factor'].squeeze()
        #         except:
        #             a_expo = 0.
        # except:
        #     a_expo = 0.
        return self.transform(original_image, res, rec, PSF, fname_res.split('/')[-1], slice, a_expo, uv = uv_t, nWimag=nWimag_t, barea = cbarea)




# def get_dirty(data_file, op):
#
#     data_dict = loadmat(data_file)
#     u = data_dict["u"]
#     v = data_dict["v"]
#     y = torch.from_numpy(data_dict["y"])
#     uv = torch.tensor(np.stack((v, u), axis=1)).unsqueeze(0)
#     op.set_uv_imweight(uv, torch.from_numpy(data_dict["nWimag"]))
#     print(f"!!!!!!!!!op.uv {op.uv.shape}")
#     print(f"!!!!!!!!!op.imweight {op.imweight.shape}")
#     print(f"!!!!!!!!!y {y.shape}")
#
#     print(f"!!!!!!!!!!")
#     dirty = op.backproj_data(y * op.imweight)  # WWW the image weight has already been appiled
#     return dirty


import matplotlib.pyplot as plt, numpy as np, os
from astropy.io import fits
import torch

def save_img(tensor, path, cmap='viridis'):
    """
    tensor: [H,W] or [1,H,W] or [C,H,W] (float/complex)
    Save PNG + FITS for easy comparison
    """
    t = tensor.detach().cpu()
    if torch.is_complex(t):
        t = torch.abs(t)
    t = t.squeeze().float().numpy()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    #fits.writeto(path + '.fits', t, overwrite=True)
    plt.imsave(path + '.png', t, cmap=cmap)

def save_arr(arr, name, cmap='inferno'):
    """
    arr : numpy.ndarray  (2-D)  or 1-D
    name: 'dbg/03_dirty_real'  (without extension)
    """
    os.makedirs(os.path.dirname(name), exist_ok=True)
    if arr.ndim == 1:                  # visualize 1-D vector
        plt.figure(figsize=(6,2))
        plt.plot(arr, lw=0.4)
        plt.tight_layout(); plt.savefig(name+'.png', dpi=200)
        plt.close()
    else:
        plt.imsave(name+'.png', arr, cmap=cmap)
        #fits.writeto(name+'.fits', arr, overwrite=True)
