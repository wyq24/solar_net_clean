from model.inference import forward
from utils.evaluate import snr
from data.transforms import to_log
from utils.io_model import get_data, remove_lightning_console_log
from utils.args import parse_args_inference
from utils.util_model import get_DNNs, load_net
from utils.util_model import create_net_inference as create_net
from utils.misc import vprint
from data.transforms import normalize_instance, normalize
#from utils.data import normalize_instance, normalize this is wrong
from utils.op_R2D2Net import gen_op_R2D2Net

import timeit
import torch
import os
import numpy as np
import multiprocessing as mp
import sys
import re
from astropy.io import fits
from pathlib import Path
from typing import Optional, Tuple


class ModelCache:
    def __init__(self, args):
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.res_device = self.device if args.res_on_gpu else torch.device('cpu')
        self.num_iter = int(args.num_iter)
        self.ckpt_path = str(args.ckpt_path)
        self.layers = int(args.layers)
        # get DNN weights and create DNN without loading weights
        self.dnns_dict = get_DNNs(args.num_iter, args.ckpt_path, self.device)
        self.net = create_net(args, self.device)


def parse_args_from_yaml(yaml_path: str | Path):
    old_argv = sys.argv[:]
    try:
        sys.argv = ["imager_dup_reuse_ckpt.py", "--yaml_file", str(yaml_path)]
        return parse_args_inference()
    finally:
        sys.argv = old_argv


def paired_residual_dir(rec_dir: Path) -> Path:
    text = str(rec_dir)
    if "py_rec" in text:
        return Path(text.replace("py_rec", "py_res"))
    updated = re.sub(r"_recN(\d+)$", r"_resN\1", text)
    if updated != text:
        return Path(updated)
    name = rec_dir.name
    if "rec" in name:
        return rec_dir.with_name(name.replace("rec", "res", 1))
    return rec_dir.with_name(f"{name}_res")


def run_inference(args, cache: Optional[ModelCache] = None) -> Tuple[Path, Path]:
    remove_lightning_console_log()
    filename = str(args.data_file).split('/')[-1].split('.mat')[0].split('.fits')[0]
    total_num_iter = args.num_iter
    save_output = args.save_all_outputs
    print(args)
    compute_metrics = False if args.gdth_file is None else True
    print(compute_metrics)
    if cache is not None:
        if int(args.num_iter) != cache.num_iter or str(args.ckpt_path) != cache.ckpt_path:
            raise ValueError("ModelCache does not match args (num_iter or ckpt_path mismatch).")
        device = cache.device
        res_device = cache.res_device
        dnns_dict = cache.dnns_dict
        net = cache.net
    else:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        res_device = device if args.res_on_gpu else torch.device('cpu')
        dnns_dict = get_DNNs(args.num_iter, args.ckpt_path, device)
        net = create_net(args, device)
    
    # create a pool of workers for residual computation
    if not args.res_on_gpu and args.operator_type == 'table':
        pool = mp.Pool(processes=args.cpus)
        #pool = mp.Pool(processes=16)
    else:
        pool = None
    vprint(f'INFO: Using {device} for DNN inference and {res_device} for residual computation.', args.verbose, 1)
    results_save = 'all iterations' if args.save_all_outputs else 'final iteration'
    vprint(f'INFO: Results from {results_save} will be saved in {args.output_path}.', args.verbose, 1)

    # initialise dictionary to store timing information
    timing = {f'N{i+1}': {'DNN inference time': None, 'Residual dirty image computation time': None} for i in range(total_num_iter)}
    # initialise dictionary to store reconstruction and residual dirty images
    if args.save_all_outputs:
        rec_dict = {f'N{i+1}': None for i in range(total_num_iter)}
        res_dict = {f'N{i+1}': None for i in range(total_num_iter)}
    else:
        rec_dict = {f'N{total_num_iter}': None}
        res_dict = {f'N{total_num_iter}': None}
    
    # obtain data from args.data_file and generate starting residual dirty image and measurement operator(s)
    data, op, dirty_time = get_data(args, device, res_device, filename)
    
    if args.layers > 1:
        # create PSF with 2x FOV
        time_PSF = timeit.default_timer()
        # data['PSF_2x_img_size'] = op.gen_PSF(oversampling=2, normalize=True)
        # print(f'INFO: time to compute the PSF needed in R2D2-Net: {timeit.default_timer() - time_PSF:.6f} sec')
        # if args.save_psf2x:
        #     fits.writeto(os.path.join(args.output_path, 'psf_2x_img_size.fits'), data['PSF_2x_img_size'].clone().squeeze().numpy(force=True), overwrite=True)
        # create operator for DC layer inside R2D2Net
        op_R2D2Net = gen_op_R2D2Net(op.im_size_out,
                                    data,
                                    device)
    else:
        op_R2D2Net = None
    if args.save_aux:
        fits.writeto(os.path.join(args.output_path, 'dirty.fits'), data['dirty'].clone().squeeze().numpy(force=True), overwrite=True)
        fits.writeto(os.path.join(args.output_path, 'psf.fits'), data['psf'].clone().squeeze().numpy(force=True), overwrite=True)
    
    # normalize dirty image and ground truth by mean of dirty image
    data['dirty_n'], data['mean'] = normalize_instance(data['dirty'], eps=1e-110)
    data['gdth_n'] = normalize(data['gdth'], data['mean'], eps=1e-110)
    
    dirty_norm = np.linalg.norm(data['dirty'].clone().squeeze().numpy(force=True))
    
    output = torch.zeros_like(data['dirty']).to(device)
    output_n = torch.zeros_like(data['dirty']).to(device)
    res_n = data['dirty_n']
    
    ################################################################################################
    print('-' * 10)
    print(f'{args.series} algorithm starts ...')
    start_imaging = timeit.default_timer()
    for i in range(args.num_iter):
        vprint(f'Iteration {i+1} ...', args.verbose, 1)
        start_dnn = timeit.default_timer()
        # load network weights from cpu to gpu
        net = load_net(net, i+1, args, dnns_dict)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        with torch.no_grad():
            output = forward(args, i, net, res_n, output_n, data, op_R2D2Net, device)
        dnn_time = timeit.default_timer() - start_dnn
        vprint(f'INFO: DNN inference & model update time: {dnn_time:.6f} sec', args.verbose, 1)
        torch.cuda.empty_cache() 
        timing[f'N{i+1}']['DNN inference time'] = dnn_time
        start_res = timeit.default_timer()
        # generate residual dirty image
        print('args.res_on_gpu', args.res_on_gpu, flush=True)
        #if args.res_on_gpu or args.operator_type != 'table':
        #from utils.io import save_arr
        #save_arr(data['dirty'].squeeze().real, "dbg_io_new/data_dirty")
        #save_arr(output.squeeze().real, "dbg_io_new/output")
        #print(f"current psf size: {op.psf.shape}")

        res = op.gen_res(data['dirty'], output)
        #save_arr(res.squeeze().real, "dbg_io_new/res")

        #else:
        #    #res = pool.apply(op.gen_res, (data['dirty'], output))
        #    # move to CPU for the pool
        #    dirty_cpu  = data['dirty'].cpu()
        #    output_cpu = output.cpu()
        #    res_cpu = pool.apply(op.gen_res, (dirty_cpu, output_cpu))
        #    # move back to GPU (if subsequent processing stays on GPU)
        #    res = res_cpu.to(device)
        res_time = timeit.default_timer() - start_res
        vprint(f'INFO: residual dirty image computation time: {res_time:.6f} sec', args.verbose, 1)
        
        timing[f'N{i+1}']['Residual dirty image computation time'] = res_time
        if save_output or (i == (total_num_iter-1)):
            rec_dict[f'N{i+1}'] = output
            res_dict[f'N{i+1}'] = res
        # Normalization for next iteration
        output_n, data['mean'] = normalize_instance(output, eps=1e-110)
        res_n = normalize(res, data['mean'], eps=1e-110)
        vprint('', args.verbose, 1)
    if pool is not None:
        pool.close()
    imaging_time = timeit.default_timer() - start_imaging
    ################################################################################################
    print(f'{args.series} algorithm finished.')
    print('-' * 10)
    # report timing
    model_update_time_total = sum([timing[f"N{i+1}"]["DNN inference time"] for i in range(args.num_iter)])
    model_update_time_avg = model_update_time_total / args.num_iter
    res_time_total = sum([timing[f"N{i+1}"]["Residual dirty image computation time"] for i in range(args.num_iter)])
    res_time_avg = res_time_total / args.num_iter
    imaging_time = model_update_time_total + res_time_total
    
    vprint('** Timings:', args.verbose, 1)
    print(f'** Total imaging time: {imaging_time:.6f} sec')
    vprint(f'** Total DNN inference & model update time: {model_update_time_total:.6f} sec', args.verbose, 1)
    vprint(f'** Total residual dirty image computation time: {res_time_total:.6f} sec', args.verbose, 1)
    vprint(f'** Average DNN inference & model update time: {model_update_time_avg:.6f} sec', args.verbose, 1)
    vprint(f'** Average residual dirty image computation time: {res_time_avg:.6f} sec', args.verbose, 1)
    
    # save reconstruction and residual dirty images
    split = Path(args.data_file).parent.name.replace('_mat', '')  # trainingset_fullnumpy
    stem = Path(args.data_file).stem  # sun_id_20180704_22
    root = Path(args.data_file).parent

    #rec_dir = root / f"{split}{args.rec_ext}"
    #res_dir = root / f"{split}{args.res_ext}"
    rec_dir = Path(args.output_path)
    res_dir = paired_residual_dir(rec_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    #rec_path = rec_dir / f"{stem}{args.rec_ext}.fits"
    #res_path = res_dir / f"{stem}{args.res_ext}.fits"

    c_suffix_rec = args.output_path.split('_')[-1]
    c_suffix_res = c_suffix_rec.replace("rec","res")
    rec_path = rec_dir / f"{stem}_{c_suffix_rec}.fits"
    res_path = res_dir / f"{stem}_{c_suffix_res}.fits"

    if args.save_all_outputs:
        pass #WWW to be modified
        for i in range(args.num_iter-1):

            split = Path(args.data_file).parent.name.replace('_mat', '')  # trainingset_fullnumpy
            stem = Path(args.data_file).stem  # sun_id_20180704_22
            root = Path(args.data_file).parent

            rec_dir = root / f"{split}{args.rec_ext}"
            res_dir = root / f"{split}{args.res_ext}"
            rec_dir.mkdir(parents=True, exist_ok=True)
            res_dir.mkdir(parents=True, exist_ok=True)

            rec_path = rec_dir / f"{stem}{args.rec_ext}.fits"
            res_path = res_dir / f"{stem}{args.res_ext}.fits"
            if args.layers == 1:
                fits.writeto(rec_path,
                #fits.writeto(os.path.join(args.output_path, f'R2D2_N{i+1}_model_image.fits'),
                             rec_dict[f'N{i+1}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)
                fits.writeto(res_path,
                #fits.writeto(os.path.join(args.output_path, f'R2D2_N{i+1}_normalised_residual_dirty_image.fits'),
                             res_dict[f'N{i+1}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)
            else:
                #fits.writeto(os.path.join(args.output_path, f'R3D3_{args.layers}L_N{i+1}_model_image.fits'),
                fits.writeto(rec_path,
                             rec_dict[f'N{i + 1}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)
                fits.writeto(res_path,
                #fits.writeto(os.path.join(args.output_path, f'R3D3_{args.layers}L_N{i+1}_normalised_residual_dirty_image.fits'),
                             res_dict[f'N{i + 1}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)
    if args.layers == 1:
        #fits.writeto(os.path.join(args.output_path, 'R2D2_model_image.fits'),
        fits.writeto(rec_path,
                     rec_dict[f'N{total_num_iter}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)
        #fits.writeto(os.path.join(args.output_path, 'R2D2_normalised_residual_dirty_image.fits'),
        fits.writeto(res_path,
                     res_dict[f'N{total_num_iter}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)
    else:
        #fits.writeto(os.path.join(args.output_path, f'R3D3_{args.layers}L_model_image.fits'),
        fits.writeto(rec_path,
                     rec_dict[f'N{total_num_iter}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)
        #fits.writeto(os.path.join(args.output_path, f'R3D3_{args.layers}L_normalised_residual_dirty_image.fits'),
        fits.writeto(res_path,
                     res_dict[f'N{total_num_iter}'].clone().squeeze().detach().cpu().numpy(), overwrite=True)


    print('-' * 10)
    print('** Evaluation metrics')
    # compute and report metrics
    if compute_metrics:
        SNR = snr(data['gdth'].squeeze().numpy(force=True), output.squeeze().numpy(force=True))
        if args.target_dynamic_range not in [None, 0.]:
            logSNR = snr(to_log(data['gdth'],args.target_dynamic_range).squeeze().numpy(force=True), 
                         to_log(output,args.target_dynamic_range).squeeze().numpy(force=True))
            print(f'** SNR: {SNR:.6f} dB, logSNR: {logSNR:.6f} dB')
        else:
            print(f'** SNR: {SNR:.6f} dB')
    sigma_res = np.linalg.norm(res.squeeze().numpy(force=True)) / dirty_norm
    res_std = np.std(res.squeeze().numpy(force=True))
    print(f'** Data fidelity: standard deviation of the residual dirty image: {res_std:.6f}')
    print(f'** Data fidelity: ||residual|| / ||dirty||: {sigma_res:.6f}')
    print('-' * 10)
    
    print('THE END.')
    return rec_path, res_path


if __name__ == "__main__":
    args = parse_args_inference()
    run_inference(args, cache=None)
