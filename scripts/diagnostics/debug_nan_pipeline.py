#!/usr/bin/env python3
"""
Diagnostic script to trace NaN/Inf sources through the training input pipeline.

It mirrors the dataset + transform logic used during training and (optionally)
runs a single forward pass to see where NaNs appear.

Examples:
  # Inspect first few N1 samples (dirty → target)
  python data_inspection/debug_nan_pipeline.py \
      --data-path /path/to/data/sun_spw21_30 \
      --num-iter 1 --res-file-ext _dirty --mat-ext _mat --num-samples 3

  # Inspect Ni (iter>1) with recon/residual folders
  python data_inspection/debug_nan_pipeline.py \
      --data-path /path/to/data/sun_spw21_30 \
      --num-iter 2 --res-file-ext _resN1 --rec-file-ext _recN1 \
      --mat-ext _mat --num-samples 2

  # Also run a forward pass to catch operator/loss NaNs
  python data_inspection/debug_nan_pipeline.py \
      --data-path /path/to/data/sun_spw21_30 \
      --num-iter 1 --res-file-ext _dirty --mat-ext _mat \
      --run-model --layers 6 --series R3D3 --batch-size 1
"""

from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, List, Tuple

def find_repo_root(start: Path) -> Path:
    """Find the repository root after scripts are organized into subfolders."""
    for candidate in (start, *start.parents):
        if (candidate / "src").is_dir() and (candidate / "config").is_dir():
            return candidate
    raise RuntimeError(f"Could not find repo root from {start}")


REPO_ROOT = find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import default_collate

from src.data.transforms import DataTransform_N1, DataTransform_Ni, to_log
from src.utils.io_model import Data_N1, Data_Ni
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tensor_stats(name: str, t: torch.Tensor) -> str:
    t = t.detach()
    finite = torch.isfinite(t)
    nonfinite = (~finite).sum().item()
    # min_v = torch.nanmin(t).item()
    # max_v = torch.nanmax(t).item()
    # mean = torch.nanmean(t).item()
    # std = torch.nanstd(t).item()
    min_v = torch.min(t).item()
    max_v = torch.max(t).item()
    mean = torch.mean(t).item()
    std = torch.std(t).item()
    zero_frac = (t == 0).float().mean().item()
    neg_frac = (t < 0).float().mean().item()
    return (
        f"{name:12s} shape={tuple(t.shape)}, nonfinite={nonfinite}, "
        f"min={min_v:.3e}, max={max_v:.3e}, mean={mean:.3e}, std={std:.3e}, "
        f"zero%={100*zero_frac:5.2f}, neg%={100*neg_frac:5.2f}"
    )


def check_to_log(name: str, t: torch.Tensor, a_expo: torch.Tensor) -> str:
    """Run to_log to catch the all-zero clamp → NaN case."""
    try:
        logged = to_log(t, a_expo)
        bad = ~torch.isfinite(logged)
        return (
            f"{name:12s} to_log: nonfinite={bad.sum().item()}, "
            #f"max={torch.nanmax(logged).item():.3e}"
            f"max={torch.max(logged).item():.3e}"
        )
    except Exception as exc:  # pragma: no cover - diagnostic
        return f"{name:12s} to_log: ERROR {exc}"


def build_hparams(args: argparse.Namespace):
    """Reuse parse_args_pl to satisfy R2D2_model expectations."""
    from src.utils.args import parse_args_pl

    backup = sys.argv
    sys.argv = [
        "diag.py",
        "--mode",
        "train",
        "--series",
        args.series,
        "--layers",
        str(args.layers),
        "--num_iter",
        str(args.num_iter),
        "--data_path",
        str(args.data_path),
        "--res_file_ext",
        args.res_file_ext,
        "--rec_file_ext",
        args.rec_file_ext,
        "--mat_ext",
        args.mat_ext,
        "--PSF_file_ext",
        args.psf_file_ext,
        "--batch_size",
        str(args.batch_size),
        "--precision",
        "32-true",
    ]
    try:
        return parse_args_pl()
    finally:
        sys.argv = backup


def make_ds(args: argparse.Namespace):
    hp = SimpleNamespace(
        data_path=args.data_path,
        res_file_ext=args.res_file_ext,
        rec_file_ext=args.rec_file_ext,
        mat_ext=args.mat_ext,
        PSF_file_ext=args.psf_file_ext,
        layers=args.layers,
    )
    if args.num_iter == 1:
        return Data_N1(hp, args.partition, DataTransform_N1())
    return Data_Ni(hp, args.partition, DataTransform_Ni())


def save_image_with_colorbar(arr: torch.Tensor, title: str, out_dir: Path) -> None:
    """Save a 2D image with colorbar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arr_np = arr.detach().cpu().squeeze().float().numpy()
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(arr_np, cmap="inferno")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    outfile = out_dir / f"{title.replace(' ', '_')}.png"
    fig.savefig(outfile, dpi=200)
    plt.close(fig)
    print(f"Saved {outfile}")


def inspect_sample(
    sample: List, num_iter: int, sample_idx: int, save_images: bool, out_dir: Path
) -> None:
    if num_iter == 1:
        dirty, dirty_n, target, target_n, PSF, fname, slice_idx, mean, a_expo = sample[
            :9
        ]
        uv = sample[9] if len(sample) > 9 else None
        nWimag = sample[10] if len(sample) > 10 else None
    else:
        res, res_n, target, target_n, rec, rec_n, PSF, fname, slice_idx, mean, a_expo = (
            sample[:11]
        )
        uv = sample[11] if len(sample) > 11 else None
        nWimag = sample[12] if len(sample) > 12 else None

    print(f"\nSample {fname} slice {slice_idx}")
    if num_iter == 1:
        print(tensor_stats("dirty", dirty))
        print(tensor_stats("dirty_n", dirty_n))
    else:
        print(tensor_stats("res", res))
        print(tensor_stats("res_n", res_n))
        print(tensor_stats("rec_n", rec_n))
    print(tensor_stats("target", target))
    print(tensor_stats("target_n", target_n))
    if uv is not None:
        print(tensor_stats("uv", uv))
    if nWimag is not None:
        print(tensor_stats("nWimag", nWimag))
    if isinstance(PSF, torch.Tensor):
        print(tensor_stats("PSF", PSF))

    print(check_to_log("target_n", target_n, a_expo))
    if num_iter == 1:
        print(check_to_log("dirty_n", dirty_n, a_expo))
    else:
        print(check_to_log("res_n", res_n, a_expo))

    if save_images and sample_idx == 0:
        if num_iter == 1:
            save_image_with_colorbar(dirty, "sample0_dirty", out_dir)
            save_image_with_colorbar(dirty_n, "sample0_dirty_n", out_dir)
        else:
            save_image_with_colorbar(res, "sample0_res", out_dir)
            save_image_with_colorbar(res_n, "sample0_res_n", out_dir)
            save_image_with_colorbar(rec_n, "sample0_rec_n", out_dir)
        save_image_with_colorbar(target, "sample0_target", out_dir)
        save_image_with_colorbar(target_n, "sample0_target_n", out_dir)


def run_model_probe(
    args: argparse.Namespace, batch: List[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optional: run a forward pass and report NaNs."""
    from src.model.R2D2_model import R2D2_model

    hparams = build_hparams(args)
    model = R2D2_model(hparams).eval()
    with torch.no_grad():
        collated = default_collate([batch])
        output, target = model.forward(collated, "val")
        output_finite = torch.isfinite(output).all()
        target_finite = torch.isfinite(target).all()
        print(
            f"\nForward probe: output finite={output_finite}, "
            f"target finite={target_finite}"
        )
        print(tensor_stats("fwd_output", output))
        print(tensor_stats("fwd_target", target))
        print(check_to_log("fwd_output", output, collated[-4]))  # a_expo index
        return output, target


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect training pipeline for NaNs.")
    p.add_argument("--data-path", type=Path, default=os.environ.get("SOLARCLEANNET_DATA_PATH", "data/sun_spw42"))
    p.add_argument(
        "--partition",
        default="trainingset_fullnumpy",
        help="Dataset split folder stem (trainingset_fullnumpy, validationset_fullnumpy, ...)",
    )
    p.add_argument("--num-iter", type=int, default=1, help="1 for N1, >1 for Ni.")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--series", default="R3D3")
    p.add_argument("--res-file-ext", default="_dirty")
    p.add_argument("--rec-file-ext", default="_recN1")
    p.add_argument("--mat-ext", default="_mat")
    p.add_argument("--psf-file-ext", default="_PSF")
    p.add_argument("--num-samples", type=int, default=2, help="How many samples to log.")
    p.add_argument("--run-model", action="store_true", help="Run a forward pass.")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size for hparams.")
    p.add_argument(
        "--save-images",
        default=True,
        action="store_true",
        help="Save images (dirty/res/target and normalized variants) for the first sample.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "plots",
        help="Directory to write diagnostic images.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = make_ds(args)
    total = len(ds)
    print(
        f"Loaded dataset {args.partition} (num_iter={args.num_iter}) with {total} samples"
    )
    take = min(args.num_samples, total)
    for idx in range(take):
        sample = ds[idx]
        inspect_sample(
            sample,
            num_iter=args.num_iter,
            sample_idx=idx,
            save_images=args.save_images,
            out_dir=args.out_dir,
        )
        if args.run_model:
            run_model_probe(args, sample)

    print(
        "\nIf you see NaNs after to_log, the image likely went all-zero after clamping. "
        "If tensors look fine but forward probe NaNs, check bf16 overflow or operator/loss."
    )


if __name__ == "__main__":
    main()
