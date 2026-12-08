#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RI NUFFT operator (FOV-safe, symmetric A/At, PSF-peak normalization).

Contract
--------
* imweight must be **half-weight**:     imweight = nW * sqrt(W_img)   (shape B×1×N, float32)
* A(x)  =  imweight · F x     → complex vis (B,1,N)
* At(y) =  F^H (imweight · y) → complex image (B,1,H,W)
* backproj/backproj_data return **real** images normalized by the **true PSF peak**.
"""

from __future__ import annotations
from typing import Optional, Tuple
import math, torch
from torch import nn
from torchkbnufft import KbNufft, KbNufftAdjoint, calc_tensor_spmatrix

import logging, sys
logger = logging.getLogger("debugLogger")
if not logger.handlers:
    #logger.setLevel(logging.INFO)
    logger.setLevel(logging.DEBUG)
    #_h = logging.StreamHandler(sys.stdout)
    _h = logging.FileHandler("./operator_debug_windows.log")
    _h.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(_h)

__all__ = ["Operator", "logger"]


class Operator(nn.Module):
    def __init__(self,
                 im_size_out: Tuple[int,int]=(512,512),
                 cell_arcsec: float = 4.80132,
                 pad_factor: float  = 1.5,
                 op_type: str = "table",
                 device: str | torch.device | None = None,
                 numpoints: int = 7) -> None:
        super().__init__()
        self.im_size_out = (int(im_size_out[0]), int(im_size_out[1]))
        self.cell_arcsec = float(cell_arcsec)
        self.pad_factor  = float(pad_factor)
        self.op_type     = op_type
        self.numpoints   = int(numpoints)
        self.device      = torch.device(device) if device is not None else torch.device("cpu")

        # runtime state
        self.register_buffer("uv", torch.empty(0))         # (B,2,N), radians/pixel
        self.register_buffer("imweight", torch.empty(0))   # (B,1,N), float32 (half-weight)
        self.interp_mat: Optional[torch.Tensor] = None

        self.g: int = 1
        self.im_size_big = self.im_size_out

        # meta only
        self.psf_external: Optional[torch.Tensor] = None
        self.beam_area: Optional[torch.Tensor]   = None

        # caches
        self._cached_psf_peak: Optional[torch.Tensor] = None
        self._cached_psf_sum:  Optional[torch.Tensor] = None

        self._build_kernels()

    # ---------------- kernels ----------------
    def _build_kernels(self) -> None:
        H, W = self.im_size_out
        self.im_size_big = (H, W)
        self.grid_size = (int(math.ceil(H * self.pad_factor)),
                          int(math.ceil(W * self.pad_factor)))
        self.forwardOp = KbNufft(im_size=self.im_size_big, grid_size=self.grid_size,
                                 numpoints=self.numpoints).to(self.device)
        self.adjointOp = KbNufftAdjoint(im_size=self.im_size_big, grid_size=self.grid_size,
                                        numpoints=self.numpoints).to(self.device)

    # ---------------- uv + weights -----------
    def set_uv_imweight(self, uv: torch.Tensor, imweight: torch.Tensor) -> None:
        """
        uv: (B,2,N) radians/pixel
        imweight: (B,1,N) float32  == nW * sqrt(W_img)  (half-weight)
        """
        assert uv.ndim == 3 and uv.shape[1] == 2, f"uv must be (B,2,N), got {tuple(uv.shape)}"
        assert imweight.ndim == 3 and imweight.shape[1] == 1, f"imweight must be (B,1,N), got {tuple(imweight.shape)}"
        assert uv.shape[0] == imweight.shape[0] and uv.shape[2] == imweight.shape[2], "batch/N mismatch"

        self.uv = uv.to(dtype=torch.float32, device=self.device)
        self.imweight = imweight.to(dtype=torch.float32, device=self.device)

        if self.op_type == "sparse_matrix":
            self.interp_mat = calc_tensor_spmatrix(self.uv.squeeze(),
                                                   im_size=self.im_size_big,
                                                   grid_size=self.grid_size,
                                                   numpoints=self.numpoints)
        else:
            self.interp_mat = None

        self._cached_psf_peak = None
        self._cached_psf_sum  = None

        umax = float(self.uv.abs().max())
        if umax > math.pi * 1.02:
            logger.warning(f"|uv| max ({umax:.3f}) > π; increase pad_factor to ~1.5–2.0 to reduce aliasing.")

    def set_PSF(self, PSF: torch.Tensor, barea) -> None:
        """Store external PSF & FITS psf_sum (metadata only)."""
        self.psf_external = (PSF if isinstance(PSF, torch.Tensor) else torch.tensor(PSF)).to(self.device).to(torch.float32)
        self.beam_area    = torch.as_tensor(barea, dtype=torch.float32, device=self.device)

    # ---------------- helpers (API compat) ----------
    def _pad_to_big(self, x_small: torch.Tensor) -> torch.Tensor:  return x_small
    def _crop_to_out(self, x_big: torch.Tensor) -> torch.Tensor:   return x_big
    def _rebin_to_out(self, x_big: torch.Tensor) -> torch.Tensor:  return x_big
    def _scale_uv(self) -> torch.Tensor: return self.uv

    # ---------------- A / At ----------------
    def A(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: y = (√w) · F x  → complex (B,1,N)."""
        x = x.to(self.device)
        if not torch.is_complex(x): x = x.to(torch.complex64)
        y = self.forwardOp(x, self._scale_uv(), self.interp_mat)
        return y * self.imweight

    def At(self, y: torch.Tensor) -> torch.Tensor:
        """Adjoint: x = F^H (√w · y)  → complex (B,1,H,W)."""
        y = y.to(self.device)
        x = self.adjointOp(y * self.imweight, self._scale_uv(), self.interp_mat)
        return x  # keep complex; take .real when making images

    # ---------------- dirty / residual ---------------
    def backproj(self, model: torch.Tensor) -> torch.Tensor:
        """Φ†Φ model / PSF_peak → real dirty image."""
        B = model.shape[0]
        return self.At(self.A(model)).real / self.PSF_peak(B)

    def backproj_data(self, y: torch.Tensor) -> torch.Tensor:
        """
        Φ† y / PSF_peak → real dirty image.

        EXPECTS: `y` is **half‑weighted** once outside (y_half = y_raw * imweight).
        If your y already came from `A(gt)`, pass it as‑is.
        """
        B = y.shape[0]
        return self.At(y).real / self.PSF_peak(B)

    def gen_res(self, dirty: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Image‑domain residual: dirty − Φ†Φ x."""
        return dirty.to(self.device) - self.backproj(x)

    # ---------------- PSF utilities -------------------
    def gen_PSF(self, oversampling: int = 1, batch_size: int = 1, normalize: bool = False) -> torch.Tensor:
        H, W = self.im_size_out
        delta = torch.zeros(1, 1, H, W, dtype=torch.float32, device=self.device)
        delta[..., H // 2, W // 2] = 1.0
        if batch_size > 1:
            delta = delta.repeat(batch_size, 1, 1, 1)
        psf = self.At(self.A(delta)).real
        if normalize:
            psf = psf / psf.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return psf

    def PSF_peak(self, batch_size: int = 1) -> torch.Tensor:
        if self._cached_psf_peak is None or self._cached_psf_peak.shape[0] != batch_size:
            psf = self.gen_PSF(oversampling=1, batch_size=batch_size, normalize=False)
            self._cached_psf_peak = psf.amax(dim=(-2, -1), keepdim=True)
        return self._cached_psf_peak

    def PSF_sum(self, batch_size: int = 1) -> torch.Tensor:
        if self._cached_psf_sum is None or self._cached_psf_sum.shape[0] != batch_size:
            psf = self.gen_PSF(oversampling=1, batch_size=batch_size, normalize=False)
            peak = psf.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            self._cached_psf_sum = psf.clamp_min(0.0).sum(dim=(-2, -1), keepdim=True) / peak
        return self._cached_psf_sum

    # ---------------- misc ----------------
    @staticmethod
    def noise_like(y: torch.Tensor, tau: float) -> torch.Tensor:
        return (torch.randn_like(y) + 1j * torch.randn_like(y)) * (tau / math.sqrt(2.0))

    def op_norm(self, tol: float = 1e-4, max_iter: int = 500, verbose: int = 0) -> float:
        x = torch.randn(1,1,*self.im_size_out, device=self.device)
        x = x / (x.norm() + 1e-12)
        prev = torch.tensor(1.0, device=self.device)
        for _ in range(max_iter):
            x = self.At(self.A(x))
            val = x.norm()
            if ((val - prev).abs() / (prev + 1e-12)) < max(2e-6, tol): break
            prev = val; x = x / (val + 1e-12)
        if verbose: logger.info(f"||Φ||₂ ≈ {prev.item():.6f}")
        return float(prev.item())

