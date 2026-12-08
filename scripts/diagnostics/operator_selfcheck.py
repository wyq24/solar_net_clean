#!/usr/bin/env python3
"""
Operator self-checks for src/lib/operator.py.

What it tests (CPU, synthetic data):
 1) Adjointness: <A x, y> ≈ <x, At y>
 2) PSF peak normalization: backproj(delta) peak == 1
 3) backproj_data(y) matches At(y)/PSF_peak when y = A(gt)
 4) Residual definitions:
      res_gen = gen_res(dirty, recon)
      res_expected = dirty - backproj(recon)
      res_vis = backproj_data(A(recon) - A(gt))
     Reports pairwise differences so you can see which definition is used.
 5) Saves quick-look PNGs: dirty, backproj_dirty, recon, res_gen, res_expected, res_vis, psf.

Run:
  python data_inspection/operator_test/operator_selfcheck.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


# Ensure local imports work when run from repo root
def find_repo_root(start: Path) -> Path:
    """Find the repository root after scripts are organized into subfolders."""
    for candidate in (start, *start.parents):
        if (candidate / "src").is_dir() and (candidate / "config").is_dir():
            return candidate
    raise RuntimeError(f"Could not find repo root from {start}")


REPO_ROOT = find_repo_root(Path(__file__).resolve())
import sys

sys.path.insert(0, str(REPO_ROOT / "src"))
from lib.operator import Operator  # type: ignore


@dataclass
class TestConfig:
    im_size: Tuple[int, int] = (128, 128)
    pad_factor: float = 1.5
    numpoints: int = 7
    num_samples: int = 5000
    seed: int = 137
    device: str = "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_uv_imweight(cfg: TestConfig, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    # Uniform random UV coverage within [-pi, pi] rad/pixel
    uv = torch.empty(batch, 2, cfg.num_samples).uniform_(-math.pi, math.pi)
    # Natural weights (all ones) -> imweight = sqrt(w)
    imweight = torch.ones(batch, 1, cfg.num_samples, dtype=torch.float32)
    return uv, imweight


def make_phantom(cfg: TestConfig, batch: int = 1) -> torch.Tensor:
    H, W = cfg.im_size
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
    )
    gauss = torch.exp(-((xx**2 + yy**2) / 0.1))
    spot = torch.zeros_like(gauss)
    spot[H // 2, W // 2 + 15] = 1.0
    img = 0.8 * gauss + 0.3 * spot
    return img.reshape(1, 1, H, W).repeat(batch, 1, 1, 1)


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    num = (a - b).norm()
    den = b.norm().clamp_min(1e-12)
    return float((num / den).item())


def save_img(arr: torch.Tensor, path: Path, vmin=None, vmax=None) -> None:
    arr_np = arr.squeeze().cpu().numpy()
    plt.figure(figsize=(4, 4))
    plt.imshow(arr_np, origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    plt.colorbar(shrink=0.8)
    plt.title(path.stem)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=120)
    plt.close()


def main() -> None:
    cfg = TestConfig()
    set_seed(cfg.seed)
    out_dir = REPO_ROOT / "data_inspection" / "operator_test" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    uv, imweight = make_uv_imweight(cfg)
    gt = make_phantom(cfg)
    recon = 0.6 * gt  # simple scaled version to create non-zero residual

    op = Operator(
        im_size_out=cfg.im_size,
        pad_factor=cfg.pad_factor,
        op_type="table",
        device=cfg.device,
        numpoints=cfg.numpoints,
    )
    op.set_uv_imweight(uv, imweight)

    # 1) Adjointness
    x = torch.randn_like(gt, dtype=torch.float32)
    y = torch.randn(1, 1, cfg.num_samples, dtype=torch.complex64)
    lhs = (op.A(x) * y.conj()).sum()
    rhs = (x * op.At(y)).sum()
    adjoint_rel_err = abs(lhs - rhs).abs() / (abs(rhs) + 1e-12)

    # 2) PSF peak normalization
    psf = op.gen_PSF()
    psf_peak = psf.max()
    delta = torch.zeros_like(gt)
    delta[..., cfg.im_size[0] // 2, cfg.im_size[1] // 2] = 1.0
    backproj_delta = op.backproj(delta)
    backproj_center = backproj_delta[..., cfg.im_size[0] // 2, cfg.im_size[1] // 2]

    # 3) backproj_data consistency
    vis_gt = op.A(gt)
    dirty = op.backproj_data(vis_gt)
    dirty_expected = op.At(vis_gt).real / op.PSF_peak(batch_size=1)
    dirty_rel = rel_l2(dirty, dirty_expected)

    # Visibility differences
    vis_dirty = op.A(dirty)
    vis_diff_dirty_gt = vis_dirty - vis_gt
    vis_diff_l2 = vis_diff_dirty_gt.norm().item()
    vis_gt_l2 = vis_gt.norm().item()
    vis_diff_rel = vis_diff_l2 / (vis_gt_l2 + 1e-12)

    # 4) Residual comparisons
    res_gen = op.gen_res(dirty, recon)
    res_expected = dirty - op.backproj(recon)
    res_vis = op.backproj_data(op.A(recon) - vis_gt)
    res_gen_vs_expected = rel_l2(res_gen, res_expected)
    res_gen_vs_vis = rel_l2(res_gen, res_vis)

    # Save images
    vmin, vmax = float(dirty.min()), float(dirty.max())
    save_img(dirty, out_dir / "dirty.png", vmin, vmax)
    save_img(op.backproj(dirty), out_dir / "backproj_dirty.png", vmin, vmax)
    save_img(recon, out_dir / "recon.png", vmin, vmax)
    save_img(res_gen, out_dir / "res_gen_residual.png")
    save_img(res_expected, out_dir / "res_expected_dirty_minus_backproj.png")
    save_img(res_vis, out_dir / "res_vis_backproj_of_vis_diff.png")
    save_img(psf, out_dir / "psf.png")

    print("=== Operator self-check summary ===")
    print(f"Adjoint relative error:          {adjoint_rel_err.item():.3e}")
    print(f"PSF peak:                        {psf_peak.item():.6f}")
    print(f"backproj(delta) center value:    {backproj_center.item():.6f}")
    print(f"Dirty consistency rel L2:        {dirty_rel:.3e}")
    print(f"||A(dirty) - A(gt)|| / ||A(gt)|| {vis_diff_rel:.3e}  (abs {vis_diff_l2:.3e})")
    print(f"res_gen vs (dirty-backproj):     {res_gen_vs_expected:.3e}")
    print(f"res_gen vs backproj_data(diff):  {res_gen_vs_vis:.3e}")
    print(f"Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
