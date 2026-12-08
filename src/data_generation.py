#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data generation utilities for RI datasets (full I/O restored)
------------------------------------------------------------
This script:
  • Computes imaging weights nWimag from (u,v) and writes *fullnumpy_mat* .mat files
  • Builds an Operator and writes PSF (with PSF_PEAK, PSF_SUM in FITS headers)
  • Generates dirty images from visibilities (synthetic if y absent) and saves FITS
  • Provides gen_visibilities / gen_res helpers matching the Operator contract
  • Includes blur_gt_with_existing_psf to validate PSF-convolution against NUFFT

Directory layout (matches Data_N1 / Data_Ni):
  <data_path>/<partition>/sun_id_*_gdth.fits                    (ground truth)
  <data_path>/<partition><res_file_ext>/sun_id_*_dirty.fits     (dirty)
  <data_path>/<partition><PSF_file_ext>/sun_id_*_PSF.fits       (PSF; header has PSF_SUM)
  <data_path>/<partition><mat_ext>/sun_id_*.mat                 (uv (rad), nWimag, meta)
  <data_path>/<partition><all_mat_ext>/sun_id_*.mat             (source mats; may be incomplete)

CLI:
  python data_generation.py --yaml_file path/to/config.yaml
"""

from __future__ import annotations

import argparse, os, sys, math, json, glob, pathlib, warnings
import timeit
from pathlib import Path

import numpy as np
import scipy.io as sio
from astropy.io import fits
import torch
from utils.time_utils import timer
# ----- imaging weights (utils or local) -----
#try:
from utils.gen_imaging_weights import gen_imaging_weights
#except Exception:
#    try:
#        from gen_imaging_weights import gen_imaging_weights
#    except Exception as e:
#        raise ImportError("Could not import gen_imaging_weights from utils/ or current dir") from e

REAL_OBS = False
ARCSEC_TO_RAD = math.pi / 648000.0

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def uv_lambda_to_radian(u_lam: np.ndarray, v_lam: np.ndarray, pixel_arcsec: float) -> tuple[np.ndarray, np.ndarray]:
    pix_rad = pixel_arcsec * ARCSEC_TO_RAD
    u_rad = 2.0 * math.pi * u_lam * pix_rad
    v_rad = 2.0 * math.pi * v_lam * pix_rad
    return u_rad, v_rad

def pack_uv_radian(u_rad: np.ndarray, v_rad: np.ndarray) -> np.ndarray:
    """Pack (u_rad, v_rad) into NUFFT-expected layout (1,2,N) with (-v, u)."""
    return np.stack([-v_rad, u_rad], axis=0)[None, ...]

def detect_placeholder_nW(nW: np.ndarray) -> bool:
    """Detect the 'all 1.4142135' placeholder (≈√2)."""
    x = np.asarray(nW, dtype=np.float64).ravel()
    if x.size == 0:
        return False
    mu, sig = float(x.mean()), float(x.std())
    return (abs(mu - 1.41421356) < 5e-3) and (sig < 5e-3)
@timer.timed()
def blur_gt_with_existing_psf(gt: np.ndarray, psf: np.ndarray, normalize_by_peak: bool = True) -> np.ndarray:
    """
    FFT-convolve GT with an existing PSF and center-crop back to GT size.
    If normalize_by_peak=True, divide by PSF peak to match Operator.backproj semantics.
    gt : (H,W) or (1,H,W) or (B,1,H,W)
    psf: (H,W) or (1,H,W) or (B,1,H,W)
    """
    gt = np.asarray(gt, dtype=np.float32)
    psf = np.asarray(psf, dtype=np.float32)

    # Squeeze to (H,W)
    gt2 = gt.squeeze()
    psf2 = psf.squeeze()
    H, W = gt2.shape[-2], gt2.shape[-1]
    Hp, Wp = psf2.shape[-2], psf2.shape[-1]

    fft_H, fft_W = max(H, Hp), max(W, Wp)
    gt_f  = np.fft.fft2(gt2, s=(fft_H, fft_W))
    psf_f = np.fft.fft2(psf2, s=(fft_H, fft_W))
    conv  = np.fft.ifft2(gt_f * psf_f).real

    # center‑crop to (H,W)
    h0, w0 = (fft_H - H) // 2, (fft_W - W) // 2
    conv_c = conv[..., h0:h0+H, w0:w0+W]

    if normalize_by_peak:
        peak = float(psf2.max()) if psf2.size > 0 else 1.0
        if peak > 0:
            conv_c = conv_c / peak
    return conv_c.astype(np.float32)

def save_fits(path: Path, arr: np.ndarray, header_cards: dict | None = None) -> None:
    hdu = fits.PrimaryHDU(arr.astype(np.float32))
    if header_cards:
        for k, v in header_cards.items():
            hdu.header[k] = v
    _ensure_dir(path.parent)
    fits.HDUList([hdu]).writeto(str(path), overwrite=True)

def save_mat(path: Path, data: dict) -> None:
    _ensure_dir(path.parent)
    out = {}
    for k, v in data.items():
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        out[k] = v
    sio.savemat(str(path), out, do_compression=True)

def _default_args():
    return dict(
        data_path=".",
        partition="trainingset",
        im_dim_x=512, im_dim_y=512,
        pixel_arcsec=4.80132,
        pad_factor=1.5,
        weight_type="uniform",          # "uniform" | "natural" | "briggs"
        weight_gridsize=2.0,
        weight_robustness=0.0,
        res_file_ext="_dirty",
        PSF_file_ext="_PSF",
        mat_ext="_mat",
        all_mat_ext="_mat",
    )

def load_yaml_into(ns: dict, yaml_path: str | None):
    if yaml_path is None:
        return ns
    try:
        import yaml
        with open(yaml_path, "r") as f:
            cfg = yaml.safe_load(f)
        for k, v in cfg.items():
            ns[k] = v
    except Exception as e:
        warnings.warn(f"Failed to parse YAML: {e}")
    ns['partition'] = ns['dataset']+'set'
    return ns

def find_ground_truths(base: Path, partition: str) -> list[Path]:
    gt_dir = base / (partition+'_fullnumpy')
    return sorted(gt_dir.glob("sun_id_*_gdth.fits"))

def choose_original_mat(
    base: Path,
    partition: str,
    all_mat_ext: str,
    sample_id: str,
    specific_mat: str | None = None,
) -> Path | None:
    if specific_mat:
        mat_path = Path(specific_mat)
        return mat_path if mat_path.exists() else None

    mat_dir = base / "all_set"
    if not mat_dir.exists():
        return None
    cand = list(mat_dir.glob(f"*{sample_id}_*.mat"))
    if cand:
        return cand[0]
    cand = list(mat_dir.glob(f"*{sample_id}.mat"))
    if cand:
        return cand[0]
    return None


def sample_id_from_gt_path(gt_path: Path) -> str | None:
    stem = gt_path.stem
    prefix = "sun_id_"
    suffix = "_gdth"
    if not stem.startswith(prefix) or not stem.endswith(suffix):
        return None
    sample_id = stem[len(prefix):-len(suffix)]
    return sample_id or None
@timer.timed()
def run_generation(args: dict) -> None:
    base = Path(args["data_path"])

    out_dirty_dir = base / f'{args["partition"]}_fullnumpy{args["res_file_ext"]}'
    out_psf_dir   = base / f'{args["partition"]}_fullnumpy{args["PSF_file_ext"]}'
    out_mat_dir   = base / f'{args["partition"]}_fullnumpy{args["mat_ext"]}'
    _ensure_dir(out_dirty_dir); _ensure_dir(out_psf_dir); _ensure_dir(out_mat_dir)

    gt_files = find_ground_truths(base, args["partition"])
    # --- Filter to a single GT if 'specific_gt' is provided ---
    spec_only = bool(args.get("process_only_specific", False))
    spec_gt = args.get("specific_gt")
    #if spec_gt:
    gt_path = Path(spec_gt)
    gt_files = [gt_path]
        # if spec_only:
        #     gt_files = [gt_path] if gt_path.exists() else []
        # else:
        #     gt_files = [gt_path] + [g for g in gt_files if g != gt_path]
    if not gt_files:
        print(f"[WARN] No gt FITS under {base/args['partition']} (sun_id_*_gdth.fits)")
        return

    H, W = int(args["im_dim_x"]), int(args["im_dim_y"])

    # We keep imports here to avoid heavy imports at file import time
    import torch
    from lib.operator import Operator

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for gt_path in gt_files:
        sample_id = sample_id_from_gt_path(gt_path)
        if sample_id is None:
            print(f"[SKIP] Unexpected GT name: {gt_path.name}")
            continue

        # ----- choose source .mat from all_set -----
        mat_src = choose_original_mat(
            base,
            args["partition"],
            args["all_mat_ext"],
            sample_id,
            specific_mat=args.get("data_file"),
        )
        if mat_src is None:
            print(f"[WARN] No source .mat found for {sample_id}; skipping.")
            continue
        data = sio.loadmat(str(mat_src))

        # ----- (u,v) → radians/pixel -----
        if "uv" in data:
            uv = np.array(data["uv"]).squeeze()
            if uv.ndim == 2 and uv.shape[0] == 2:
                uv = uv[None, ...]  # (1,2,N)
            u_rad = uv[0, 1, :]
            v_rad = -uv[0, 0, :]
        elif "u" in data and "v" in data:
            u = np.array(data["u"]).squeeze()
            v = np.array(data["v"]).squeeze()
            u_rad, v_rad = uv_lambda_to_radian(u, v, args["pixel_arcsec"])
            uv = pack_uv_radian(u_rad, v_rad)
        else:
            print(f"[WARN] Neither 'uv' nor ('u','v') present in {mat_src.name}; skipping.")
            continue

        N = u_rad.size

        # ----- nW (natural weights) -----
        if "nW" in data:
            nW = np.array(data["nW"]).astype(np.float32).squeeze()
            if detect_placeholder_nW(nW):
                nW = np.ones_like(nW, dtype=np.float32)
        else:
            nW = np.ones(N, dtype=np.float32)
        nW_t = torch.tensor(nW.reshape(1,1,N), dtype=torch.float32, device=device)

        # ----- compute nWimag -----
        # gen_imaging_weights expects per‑vis arrays in radians/pixel
        u_rad_t = torch.tensor(u_rad, dtype=torch.float32, device=device)
        v_rad_t = torch.tensor(v_rad, dtype=torch.float32, device=device)
        if 'real_observation' in data and data['real_observation']:
            print("[weights] using nWimag from MAT (OBS branch)")
            nWimag = torch.as_tensor(data["nWimag"], dtype=torch.float32, device=device)
            while nWimag.ndim < 3:
                nWimag = nWimag.unsqueeze(0)
            if nWimag.shape[1] != 1:
                nWimag = nWimag.unsqueeze(1)
            #nWimag = 2*nWimag**0.5
            #nWimag_half = torch.from_numpy(data['nWimag'])
            #nWimag = nWimag_half ** 2
        else:
            print("[weights] recomputing W_img via gen_imaging_weights(...) (SIM branch)")
            print('start calculating weighting')
            ts = timeit.default_timer()
            with torch.no_grad():
                nWimag = gen_imaging_weights(
                    u=u_rad_t, v=v_rad_t, nW=nW_t,
                    im_size=(H, W),
                    weight_type=args["weight_type"],
                    weight_gridsize=args["weight_gridsize"],
                    weight_robustness=args["weight_robustness"],
                )
                nWimag = torch.as_tensor(nWimag, dtype=torch.float32, device=device)
                while nWimag.ndim < 3:
                    nWimag = nWimag.unsqueeze(0)
                if nWimag.shape[1] != 1:
                    nWimag = nWimag.unsqueeze(1)

        #save the full weight!
        #nWimag = torch.sqrt(nWimag) #!!!!!!!!!!!!!!!!!!

            cal_time = timeit.default_timer() - ts
            print(f'INFO: time to compute nWimag ): {cal_time:.6f} sec')

        # ----- Operator -----
        op = Operator(im_size_out=(H, W), pad_factor=float(args["pad_factor"]), device=device)
        #op = Operator(im_size_out=(H, W), backend="cufinufft" if torch.cuda.is_available() else "finufft", device="cuda" if torch.cuda.is_available() else "cpu")
        #op = Operator(im_size_out=(H, W), backend="cufinufft" if torch.cuda.is_available() else "tkbn", device="cuda" if torch.cuda.is_available() else "cpu")

        uv_t = torch.tensor(uv, dtype=torch.float32, device=device)  # (1,2,N)
        # ---- SANITY: are we pure uniform or uniform×natural? ----
        # At this point:
        #   nWimag : (1,1,N) -- interpreted as FULL W_img in your code
        #   nW_t   : (1,1,N) -- sqrt(natural); defined earlier in the file (or ones if absent)

        half_used = torch.sqrt(nWimag)  # this is what you pass to the Operator
        w_eff = (half_used ** 2).reshape(-1)  # effective imaging weight actually used

        W_img = nWimag.reshape(-1)  # pure uniform target
        nW2W = (nW_t ** 2 * nWimag).reshape(-1)  # uniform × natural target

        def _corr(a, b, eps=1e-12):
            a = (a - a.mean()) / (a.std() + eps)
            b = (b - b.mean()) / (b.std() + eps)
            return torch.corrcoef(torch.stack([a, b]))[0, 1].item()

        corr_pure = _corr(w_eff, W_img)
        corr_mix = _corr(w_eff, nW2W)
        print(f"[sanity] corr(pure-uniform)={corr_pure:.4f}  corr(uniform×natural)={corr_mix:.4f}  "
              f"mean(half)={half_used.mean().item():.3e}")

        # recompute SIM-style W_img once for comparison (not used for imaging)
        Wimg_sim = gen_imaging_weights(u=u_rad_t, v=v_rad_t, nW=nW_t,
                                       im_size=(H, W),
                                       weight_type='uniform',
                                       weight_gridsize=args['weight_gridsize'],
                                       weight_robustness=args['weight_robustness'])
        Wimg_sim = torch.as_tensor(Wimg_sim, dtype=torch.float32, device=device)
        # OBS .mat holds HALF; square it to compare to full W_img
        Wimg_mat_full = nWimag

        def _corr(a, b, eps=1e-12):
            a = (a - a.mean()) / (a.std() + eps);
            b = (b - b.mean()) / (b.std() + eps)
            return torch.corrcoef(torch.stack([a.view(-1), b.view(-1)]))[0, 1].item()

        print(f"[!!!!!!!!!!sanity!!!!!!!!!!] corr(Wimg_mat_full, Wimg_sim) = {_corr(Wimg_mat_full, Wimg_sim):.4f}")
        #if 'real_observation' in data and data['real_observation']:
        #    op.set_uv_imweight(uv_t, nWimag)
        #else:
        op.set_uv_imweight(uv_t, torch.sqrt(nWimag))
        #op.set_uv_imweight(uv_t, torch.ones_like(nWimag))


        # ----- PSF -----
        with torch.no_grad():
            PSF = op.gen_PSF(batch_size=1, oversampling=1, normalize=False).cpu().numpy().squeeze()
        psf_peak = float(PSF.max())
        psf_sum  = float(np.clip(PSF, 0, None).sum() / max(psf_peak, 1e-12))
        psf_header = {"PSF_PEAK": psf_peak, "PSF_SUM": psf_sum, "PADFAC": float(args["pad_factor"])}
        save_fits(out_psf_dir / f"sun_id_{sample_id}_PSF.fits", PSF, psf_header)

        # ----- dirty from vis (synthetic if y absent) -----
        gt = fits.getdata(str(gt_path)).astype(np.float32)
        gt_t = torch.tensor(gt, dtype=torch.float32, device=device).reshape(1,1,H,W)

        if "y" in data:
            # Expect (B,1,N) complex or (B,2,N) real/imag
            y = data["y"]
            if np.iscomplexobj(y):
                y_t = torch.tensor(y, dtype=torch.complex64, device=device)
                if y_t.ndim == 1:
                    y_t = y_t.view(1,1,-1)
                elif y_t.ndim == 2:
                    y_t = y_t.view(1,1,-1)
            else:
                y = np.asarray(y)
                if y.ndim == 3 and y.shape[1] == 2:
                    y_t = torch.view_as_complex(torch.tensor(y.transpose(0,2,1), dtype=torch.float32, device=device)).unsqueeze(1)
                else:
                    # synthesize if format unknown
                    raise ValueError('y should read from mat file directly')
                    #y_t = op.A(gt_t)
        else:
            raise ValueError('y should read from mat file directly')
        assert uv.shape[-1] == y_t.shape[-1], (uv.shape, y_t.shape)
        print("[y] dtype:", y_t.dtype, "shape:", tuple(y_t.shape))
        print("[y] amp median/p99:",
              float(torch.median(torch.abs(y_t)).cpu()),
              float(torch.quantile(torch.abs(y_t).reshape(-1), 0.99).cpu()))
            #y_t = op.A(gt_t)
        print('start calculating compute dirty')
        ts = timeit.default_timer()
        with torch.no_grad():
            #backproj_data does not apply imweight, so apply it here.
            #dirty = op.backproj_data(y_t*torch.sqrt(nWimag)).cpu().numpy().squeeze()
            #if REAL_OBS:
            #    dirty = op.backproj_data(y_t * nWimag).cpu().numpy().squeeze()
            #else:
            dirty = op.backproj_data(y_t * torch.sqrt(nWimag)).cpu().numpy().squeeze()
        save_fits(out_dirty_dir / f"sun_id_{sample_id}_dirty.fits", dirty)
        dirty_time = timeit.default_timer() - ts
        print(f'INFO: time to compute dirty image (op.backproj_data(y_t*nWimag)): {dirty_time:.6f} sec')

        # ----- diagnostic: PSF convolution of GT -----
        #dirty_psf = op.backproj(gt_t).numpy()
        #save_fits(out_dirty_dir / f"sun_id_{date_key}_dirty_psf.fits", dirty_psf)

        # ----- write enriched fullnumpy_mat -----
        out_mat = {
            "uv": uv,                               # (1,2,N) radians/pixel
            "u": np.asarray(data["u"]).squeeze() if "u" in data else u_rad / (2*np.pi*args["pixel_arcsec"]*ARCSEC_TO_RAD),
            "v": np.asarray(data["v"]).squeeze() if "v" in data else v_rad / (2*np.pi*args["pixel_arcsec"]*ARCSEC_TO_RAD),
            "nW": nW.astype(np.float32),            # (N,)
            "nWimag": nWimag.cpu().numpy(),         # (1,1,N)
            "imweight": (nW_t * torch.sqrt(nWimag)).cpu().numpy(),  # (1,1,N) operator half-weight (legacy-equivalent)
            "weight_type": np.array(args["weight_type"]).astype(np.object_),
            "weight_gridsize": np.array(float(args["weight_gridsize"])),
            "weight_robustness": np.array(float(args["weight_robustness"])),
            "pixel_arcsec": np.array(float(args["pixel_arcsec"])),
            "im_dim_x": np.array(int(H)), "im_dim_y": np.array(int(W)),
            "psf_sum": np.array(psf_sum, dtype=np.float32),
            "psf_peak": np.array(psf_peak, dtype=np.float32),
            "pad_factor": np.array(float(args["pad_factor"])),
        }
        for k in ("a_expo", "time", "y"):
            if k in data:
                out_mat[k] = data[k]
        save_mat(out_mat_dir / f"sun_id_{sample_id}.mat", out_mat)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_file", type=str, default=None)
    # optional CLI overrides
    for k in _default_args().keys():
        parser.add_argument(f"--{k}", type=str, default=None)
    cli = parser.parse_args()

    args_ns = _default_args()
    args_ns = load_yaml_into(args_ns, cli.yaml_file)

    # apply CLI overrides (cast types where possible)
    for k, v in vars(cli).items():
        if k == "yaml_file" or v is None:
            continue
        # cast numbers appropriately
        if k in ("im_dim_x","im_dim_y"):
            args_ns[k] = int(v)
        elif k in ("pixel_arcsec","pad_factor","weight_gridsize","weight_robustness"):
            args_ns[k] = float(v)
        else:
            args_ns[k] = v

    run_generation(args_ns)

if __name__ == "__main__":
    main()
