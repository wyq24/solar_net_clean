import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timeit
import os
#from model.customized_loss import SolarRadioInterferometryLoss,RadioInterferometryLoss,SimpleSolarLoss,NaNSafeSolarLoss
#from model.customized_loss_vis_term import SolarLossShim, SolarDeconvLossLean
from model.fft_bright_ar_vis_loss_shellbins_v2_uwdsr_start_residual import BrightFidelityFFTVisLoss
from model.bright_active_region_booster_loss_aggressive import BrightActiveRegionBoosterLoss
#from model.customized_loss import SolarDeconvLossLean

from data import transforms as T
from data.transforms import DataTransform_N1, DataTransform_Ni
from model.model import Model
from utils.util_model import create_net
from lib.operator import Operator
from lib.operator import logger
import argparse
try:
    from model.network.unetWDSR_model import set_debug_context as set_wdsr_debug_context
except Exception:
    set_wdsr_debug_context = None


def _to_stats_tensor(x):
    if x is None:
        return None, False
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    d = x.detach()
    is_complex = torch.is_complex(d)
    work = d.abs() if is_complex else d
    return work.to(torch.float32).cpu().reshape(-1), is_complex


def _finite_nan_inf_counts(x):
    if x is None:
        return 0, 0, 1.0
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    d = x.detach()
    if torch.is_complex(d):
        nan_mask = torch.isnan(d.real) | torch.isnan(d.imag)
        inf_mask = torch.isinf(d.real) | torch.isinf(d.imag)
        finite_mask = torch.isfinite(d.real) & torch.isfinite(d.imag)
    else:
        nan_mask = torch.isnan(d)
        inf_mask = torch.isinf(d)
        finite_mask = torch.isfinite(d)
    n_nan = int(nan_mask.sum().item())
    n_inf = int(inf_mask.sum().item())
    finite_frac = float(finite_mask.float().mean().item()) if d.numel() > 0 else 1.0
    return n_nan, n_inf, finite_frac


def _fraction_in_range(x, lo, hi):
    if x is None:
        return 0.0
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    d = x.detach()
    if torch.is_complex(d):
        d = d.abs()
    d = d.to(torch.float32)
    if d.numel() == 0:
        return 0.0
    return float(((d >= lo) & (d <= hi)).float().mean().item())


def _safe_quantiles(flat, max_elems=1_000_000):
    if flat is None or flat.numel() == 0:
        return 0.0, 0.0, 0.0, "empty"
    qsrc = "exact"
    q_in = flat
    if flat.numel() > max_elems:
        step = (int(flat.numel()) + int(max_elems) - 1) // int(max_elems)
        q_in = flat[::step]
        qsrc = f"sampled_stride{step}_n{int(q_in.numel())}"
    try:
        q01 = float(torch.quantile(q_in, 0.01).item())
        q50 = float(torch.quantile(q_in, 0.50).item())
        q99 = float(torch.quantile(q_in, 0.99).item())
        return q01, q50, q99, qsrc
    except RuntimeError:
        # Deterministic fallback if quantile still fails in edge runtimes.
        q01 = float(q_in.min().item())
        q50 = float(q_in.mean().item())
        q99 = float(q_in.max().item())
        return q01, q50, q99, qsrc + "_fallback_minmeanmax"


def summarize_tensor(name, x, prefix=""):
    if x is None:
        print(f"{prefix}{name}: None", flush=True)
        return None
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    flat, is_complex = _to_stats_tensor(x)
    n_nan, n_inf, finite_frac = _finite_nan_inf_counts(x)
    if flat is None or flat.numel() == 0:
        stats = {
            "shape": tuple(x.shape),
            "dtype": str(x.dtype),
            "device": str(x.device),
            "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0,
            "abs_mean": 0.0, "abs_max": 0.0, "finite_frac": finite_frac,
            "nan_count": n_nan, "inf_count": n_inf, "q01": 0.0, "q50": 0.0, "q99": 0.0,
        }
    else:
        abs_flat = flat.abs()
        q01, q50, q99, q_src = _safe_quantiles(flat)
        stats = {
            "shape": tuple(x.shape),
            "dtype": str(x.dtype),
            "device": str(x.device),
            "min": float(flat.min().item()),
            "max": float(flat.max().item()),
            "mean": float(flat.mean().item()),
            "std": float(flat.std(unbiased=False).item()),
            "abs_mean": float(abs_flat.mean().item()),
            "abs_max": float(abs_flat.max().item()),
            "finite_frac": finite_frac,
            "nan_count": n_nan,
            "inf_count": n_inf,
            "q01": q01,
            "q50": q50,
            "q99": q99,
            "q_src": q_src,
        }
    if "q_src" not in stats:
        stats["q_src"] = "empty"
    cx = " (complex->abs)" if is_complex else ""
    print(
        f"{prefix}{name}{cx}: shape={stats['shape']} dtype={stats['dtype']} device={stats['device']} "
        f"min={stats['min']:.6e} max={stats['max']:.6e} mean={stats['mean']:.6e} std={stats['std']:.6e} "
        f"abs_mean={stats['abs_mean']:.6e} abs_max={stats['abs_max']:.6e} finite={stats['finite_frac']:.6f} "
        f"nan={stats['nan_count']} inf={stats['inf_count']} q01={stats['q01']:.6e} q50={stats['q50']:.6e} q99={stats['q99']:.6e} "
        f"q_src={stats['q_src']}",
        flush=True,
    )
    return stats


def summarize_channelwise(name, x, max_channels=4, prefix=""):
    if x is None:
        print(f"{prefix}{name}: None", flush=True)
        return
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if x.ndim != 4:
        print(f"{prefix}{name}: channelwise skipped (ndim={x.ndim}, expected 4)", flush=True)
        return
    c_lim = min(int(max_channels), int(x.shape[1]))
    d = x.detach()
    if torch.is_complex(d):
        d = d.abs()
    d = d.to(torch.float32)
    for c in range(c_lim):
        xc = d[:, c, :, :].reshape(-1)
        if xc.numel() == 0:
            continue
        print(
            f"{prefix}{name}[c{c}]: mean={xc.mean().item():.6e} std={xc.std(unbiased=False).item():.6e} "
            f"min={xc.min().item():.6e} max={xc.max().item():.6e}",
            flush=True,
        )

def _loss_visibility_weights(nWimag):
    w = nWimag
    if hasattr(w, "ndim"):
        if w.ndim == 4 and w.shape[1] == 1 and w.shape[2] == 1:
            w = w[:, 0, 0, :]
        elif w.ndim == 3 and w.shape[1] == 1:
            w = w[:, 0, :]
        elif w.ndim == 3 and w.shape[2] == 1:
            w = w[:, :, 0]
    return w


def _parse_iter_selection(spec):
    if spec is None:
        return set()
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return set()
        items = set()
        for chunk in text.replace(";", ",").split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "-" in chunk:
                lo_s, hi_s = chunk.split("-", 1)
                lo_i = int(lo_s)
                hi_i = int(hi_s)
                lo_i, hi_i = min(lo_i, hi_i), max(lo_i, hi_i)
                items.update(range(lo_i, hi_i + 1))
            else:
                items.add(int(chunk))
        return items
    if isinstance(spec, (list, tuple, set)):
        return {int(x) for x in spec}
    return {int(spec)}


def _resolve_brightfix_iters(hparams):
    explicit = getattr(hparams, "brightfix_only_iters", None)
    if explicit is None:
        explicit = os.getenv("UWDSR_BRIGHTFIX_ONLY_ITERS", "")
    iters = _parse_iter_selection(explicit)
    if iters:
        return iters
    current_iter = int(getattr(hparams, "num_iter", 1))
    return set(range(2, current_iter + 1))


class R2D2_model(Model):
    def __init__(self, hparams):
        super().__init__(hparams)
        unet = create_net(hparams, self.device)
        # Always create the operator because forward() and both compute paths call it.
        im_size_out = (
            int(getattr(hparams, 'im_dim_x', 512)),
            int(getattr(hparams, 'im_dim_y', 512)),
        )
        self.operator = Operator(
            im_size_out=im_size_out,
            cell_arcsec=getattr(hparams, 'cell_arcsec', 4.80132),
            pad_factor=1.5,
            device=self.device,
        )
        if self.hparams.layers == 1:
            self.compute_forward = self.R2D2_forward
            self.unet = unet
        elif self.hparams.layers > 1:
            # USE NEW SERIES ARCHITECTURE
            self.compute_forward = self.R2D2Net_forward_series
            self.unet = []
            for i in range(self.hparams.layers):
                setattr(self, f'unet{i + 1}', unet[i])
                self.unet.append(getattr(self, f'unet{i + 1}'))

        self.DataTransform = DataTransform_N1 if self.hparams.num_iter == 1 else DataTransform_Ni
        self.current_outer_iter = int(getattr(self.hparams, "num_iter", 1))
        self.brightfix_only_iters = _resolve_brightfix_iters(self.hparams)
        disable_env = os.getenv("UWDSR_BRIGHTFIX_DISABLE", "0") == "1"
        self.use_loss_only_brightfix = (
            not bool(getattr(self.hparams, "brightfix_disable", False) or disable_env)
            and self.current_outer_iter in self.brightfix_only_iters
        )

        booster_disable_env = os.getenv("UWDSR_BOOSTER_DISABLE", "0") == "1"
        booster_explicit = getattr(self.hparams, "booster_only_iters", None)
        if booster_explicit is None:
            booster_explicit = os.getenv("UWDSR_BOOSTER_ONLY_ITERS", "")
        booster_iters = _parse_iter_selection(booster_explicit)
        if booster_iters:
            self.booster_only_iters = booster_iters
        else:
            booster_start = int(getattr(self.hparams, "booster_start_iter", 3))
            self.booster_only_iters = set(range(booster_start, self.current_outer_iter + 1))
        self.use_bright_booster = (
            not bool(getattr(self.hparams, "booster_disable", False) or booster_disable_env)
            and self.current_outer_iter in self.booster_only_iters
        )

        #if use_simple:
            # Simple L1 loss for comparison
        # self.loss_fn = F.l1_loss
        # self.loss_components = {}
        # self.use_enhanced_loss = False
        # print("Using simple L1 loss")

        # the following one is working
        # self.loss_fn = NaNSafeSolarLoss(
        #     alpha_intensity=getattr(hparams, 'alpha_intensity', 1.0),
        #     beta_flux=getattr(hparams, 'beta_flux', 1.2),
        #     gamma_physics=getattr(hparams, 'gamma_physics', 0.8),
        #     delta_structure=getattr(hparams, 'delta_structure', 3.0),
        #     disk_weight=getattr(hparams, 'disk_weight', 2.0),
        #     disk_threshold=getattr(hparams, 'disk_threshold', 0.1),
        #     smoothness_weight=getattr(hparams, 'smoothness_weight', 1.5),
        #     dynamic_range_threshold=getattr(hparams, 'dynamic_range_threshold', 50.0),
        #     device=self.device
        # )
        # #Store loss components for logging
        # self.loss_components = {}

        # self.loss_fn = BrightFidelityFFTVisLoss( #N=1
        #     w_base=getattr(hparams, 'loss_w_base', 0.08),
        #     w_bright=getattr(hparams, 'loss_w_bright', 1.00),
        #     w_flux=getattr(hparams, 'loss_w_flux', 0.18),
        #     w_ultracore=getattr(hparams, 'loss_w_ultracore', 0.00),
        #     w_core_peak=getattr(hparams, 'loss_w_core_peak', 0.00),
        #     w_core_edge=getattr(hparams, 'loss_w_core_edge', 0.00),
        #     w_ar_shape=getattr(hparams, 'loss_w_ar_shape', 0.10),
        #     w_vis_wnrmse=getattr(hparams, 'loss_w_vis_wnrmse', 0.05),
        #     w_vis_corr=getattr(hparams, 'loss_w_vis_corr', 0.00),
        #     w_vis_hp=getattr(hparams, 'loss_w_vis_hp', 0.00),
        #     w_vis_hp_corr=getattr(hparams, 'loss_w_vis_hp_corr', 0.00),
        #     w_pos=getattr(hparams, 'loss_w_pos', 0.02),
        #     bright_fracs=getattr(hparams, 'loss_bright_fracs', (0.002, 0.01, 0.02, 0.03, 0.05, 0.08)),
        #     bright_weights=getattr(hparams, 'loss_bright_weights', (2.2, 1.7, 1.3, 1.0, 0.65, 0.35)),
        #     blur_sigmas_px=getattr(hparams, 'loss_blur_sigmas_px', (1.0,)),
        #     pixel_arcsec=getattr(hparams, 'cell_arcsec', 4.80132),
        #     fft_oversample=getattr(hparams, 'loss_fft_oversample', 2),
        #     tau_img=getattr(hparams, 'loss_tau_img', 0.01),
        #     focal_gamma=getattr(hparams, 'loss_focal_gamma', 1.0),
        #     under_weight=getattr(hparams, 'loss_under_weight', 2.0),
        #     over_weight=getattr(hparams, 'loss_over_weight', 1.0),
        #     vis_long_power=getattr(hparams, 'loss_vis_long_power', 1.5),
        #     vis_long_floor=getattr(hparams, 'loss_vis_long_floor', 0.10),
        #     vis_warmup_steps=getattr(hparams, 'loss_vis_warmup_steps', 1500),
        #     softpeak_beta=getattr(hparams, 'loss_softpeak_beta', 16.0),
        #     shell_soft_frac=getattr(hparams, 'loss_shell_soft_frac', 0.01),
        #     shape_frac=getattr(hparams, 'loss_shape_frac', 0.08),
        #     ultracore_frac=getattr(hparams, 'loss_ultracore_frac', 0.001),
        #     core_edge_frac=getattr(hparams, 'loss_core_edge_frac', 0.01),
        #     uv_cap_margin=getattr(hparams, 'loss_uv_cap_margin', 0.98),
        #     uv_edge_taper_start=getattr(hparams, 'loss_uv_edge_taper_start', 0.90),
        #     uv_edge_taper_power=getattr(hparams, 'loss_uv_edge_taper_power', 2.0),
        #     strict_radial_uv_cap=getattr(hparams, 'loss_strict_radial_uv_cap', False),
        # ).to(self.device)
        # self.loss_fn = BrightFidelityFFTVisLoss(#N=2
        #     w_base=getattr(hparams, 'loss_w_base', 0.05),
        #     w_bright=getattr(hparams, 'loss_w_bright', 1.00),
        #     w_flux=getattr(hparams, 'loss_w_flux', 0.20),
        #     w_ultracore=getattr(hparams, 'loss_w_ultracore', 0.10),
        #     w_core_peak=getattr(hparams, 'loss_w_core_peak', 0.06),
        #     w_core_edge=getattr(hparams, 'loss_w_core_edge', 0.03),
        #     w_ar_shape=getattr(hparams, 'loss_w_ar_shape', 0.12),
        #     w_vis_wnrmse=getattr(hparams, 'loss_w_vis_wnrmse', 0.05),
        #     w_vis_corr=getattr(hparams, 'loss_w_vis_corr', 0.00),
        #     w_vis_hp=getattr(hparams, 'loss_w_vis_hp', 0.00),
        #     w_vis_hp_corr=getattr(hparams, 'loss_w_vis_hp_corr', 0.00),
        #     w_pos=getattr(hparams, 'loss_w_pos', 0.02),
        #     bright_fracs=getattr(hparams, 'loss_bright_fracs', (0.001, 0.005, 0.01, 0.02, 0.03, 0.05)),
        #     bright_weights=getattr(hparams, 'loss_bright_weights', (3.0, 2.1, 1.5, 1.0, 0.6, 0.3)),
        #     blur_sigmas_px=getattr(hparams, 'loss_blur_sigmas_px', (1.0,)),
        #     pixel_arcsec=getattr(hparams, 'cell_arcsec', 4.80132),
        #     fft_oversample=getattr(hparams, 'loss_fft_oversample', 2),
        #     tau_img=getattr(hparams, 'loss_tau_img', 0.005),
        #     focal_gamma=getattr(hparams, 'loss_focal_gamma', 1.2),
        #     under_weight=getattr(hparams, 'loss_under_weight', 2.5),
        #     over_weight=getattr(hparams, 'loss_over_weight', 1.0),
        #     vis_long_power=getattr(hparams, 'loss_vis_long_power', 1.5),
        #     vis_long_floor=getattr(hparams, 'loss_vis_long_floor', 0.10),
        #     vis_warmup_steps=getattr(hparams, 'loss_vis_warmup_steps', 1500),
        #     softpeak_beta=getattr(hparams, 'loss_softpeak_beta', 16.0),
        #     shell_soft_frac=getattr(hparams, 'loss_shell_soft_frac', 0.01),
        #     shape_frac=getattr(hparams, 'loss_shape_frac', 0.08),
        #     ultracore_frac=getattr(hparams, 'loss_ultracore_frac', 0.001),
        #     core_edge_frac=getattr(hparams, 'loss_core_edge_frac', 0.01),
        #     uv_cap_margin=getattr(hparams, 'loss_uv_cap_margin', 0.98),
        #     uv_edge_taper_start=getattr(hparams, 'loss_uv_edge_taper_start', 0.90),
        #     uv_edge_taper_power=getattr(hparams, 'loss_uv_edge_taper_power', 2.0),
        #     strict_radial_uv_cap=getattr(hparams, 'loss_strict_radial_uv_cap', False),
        # ).to(self.device)

        iter1_common_loss_kwargs = dict(
            pixel_arcsec=getattr(hparams, 'cell_arcsec', 4.80132),
            fft_oversample=getattr(hparams, 'loss_fft_oversample', 2),
            vis_long_power=getattr(hparams, 'loss_vis_long_power', 1.5),
            vis_long_floor=getattr(hparams, 'loss_vis_long_floor', 0.10),
            vis_warmup_steps=getattr(hparams, 'loss_vis_warmup_steps', 1500),
            softpeak_beta=getattr(hparams, 'loss_softpeak_beta', 16.0),
            uv_cap_margin=getattr(hparams, 'loss_uv_cap_margin', 0.98),
            uv_edge_taper_start=getattr(hparams, 'loss_uv_edge_taper_start', 0.90),
            uv_edge_taper_power=getattr(hparams, 'loss_uv_edge_taper_power', 2.0),
            strict_radial_uv_cap=getattr(hparams, 'loss_strict_radial_uv_cap', False),
        )
        later_common_loss_kwargs = dict(
            pixel_arcsec=getattr(hparams, 'cell_arcsec', 4.80132),
            fft_oversample=getattr(hparams, 'loss_fix_fft_oversample', getattr(hparams, 'loss_fft_oversample', 2)),
            vis_long_power=getattr(hparams, 'loss_fix_vis_long_power', getattr(hparams, 'loss_vis_long_power', 1.5)),
            vis_long_floor=getattr(hparams, 'loss_fix_vis_long_floor', getattr(hparams, 'loss_vis_long_floor', 0.10)),
            vis_warmup_steps=getattr(hparams, 'loss_fix_vis_warmup_steps', 300),
            softpeak_beta=getattr(hparams, 'loss_fix_softpeak_beta', getattr(hparams, 'loss_softpeak_beta', 16.0)),
            uv_cap_margin=getattr(hparams, 'loss_fix_uv_cap_margin', getattr(hparams, 'loss_uv_cap_margin', 0.98)),
            uv_edge_taper_start=getattr(hparams, 'loss_fix_uv_edge_taper_start', getattr(hparams, 'loss_uv_edge_taper_start', 0.90)),
            uv_edge_taper_power=getattr(hparams, 'loss_fix_uv_edge_taper_power', getattr(hparams, 'loss_uv_edge_taper_power', 2.0)),
            strict_radial_uv_cap=getattr(hparams, 'loss_fix_strict_radial_uv_cap', getattr(hparams, 'loss_strict_radial_uv_cap', False)),
        )
        iter1_loss_kwargs = dict(
            w_base=getattr(hparams, 'loss_w_base', 0.08),
            w_bright=getattr(hparams, 'loss_w_bright', 1.00),
            w_flux=getattr(hparams, 'loss_w_flux', 0.18),
            w_ultracore=getattr(hparams, 'loss_w_ultracore', 0.00),
            w_core_peak=getattr(hparams, 'loss_w_core_peak', 0.00),
            w_core_edge=getattr(hparams, 'loss_w_core_edge', 0.00),
            w_ar_shape=getattr(hparams, 'loss_w_ar_shape', 0.10),
            w_vis_wnrmse=getattr(hparams, 'loss_w_vis_wnrmse', 0.08),
            w_vis_corr=getattr(hparams, 'loss_w_vis_corr', 0.01),
            w_vis_hp=getattr(hparams, 'loss_w_vis_hp', 0.025),
            w_vis_hp_corr=getattr(hparams, 'loss_w_vis_hp_corr', 0.00),
            w_pos=getattr(hparams, 'loss_w_pos', 0.02),
            bright_fracs=getattr(hparams, 'loss_bright_fracs', (0.002, 0.01, 0.02, 0.03, 0.05, 0.08)),
            bright_weights=getattr(hparams, 'loss_bright_weights', (2.2, 1.7, 1.3, 1.0, 0.65, 0.35)),
            blur_sigmas_px=getattr(hparams, 'loss_blur_sigmas_px', (1.0,)),
            tau_img=getattr(hparams, 'loss_tau_img', 0.01),
            focal_gamma=getattr(hparams, 'loss_focal_gamma', 1.0),
            under_weight=getattr(hparams, 'loss_under_weight', 2.0),
            over_weight=getattr(hparams, 'loss_over_weight', 1.0),
            shell_soft_frac=getattr(hparams, 'loss_shell_soft_frac', 0.01),
            shape_frac=getattr(hparams, 'loss_shape_frac', 0.08),
            ultracore_frac=getattr(hparams, 'loss_ultracore_frac', 0.001),
            core_edge_frac=getattr(hparams, 'loss_core_edge_frac', 0.01),
            **iter1_common_loss_kwargs,
        )
        later_loss_kwargs = dict(
            w_base=getattr(hparams, 'loss_fix_w_base', 0.03),
            w_bright=getattr(hparams, 'loss_fix_w_bright', 0.70),
            w_flux=getattr(hparams, 'loss_fix_w_flux', 0.12),
            w_ultracore=getattr(hparams, 'loss_fix_w_ultracore', 0.28),
            w_core_peak=getattr(hparams, 'loss_fix_w_core_peak', 0.16),
            w_core_edge=getattr(hparams, 'loss_fix_w_core_edge', 0.06),
            w_topk_rel=getattr(hparams, 'loss_fix_w_topk_rel', 0.75),
            w_topk_flux=getattr(hparams, 'loss_fix_w_topk_flux', 0.28),
            w_topk_context=getattr(hparams, 'loss_fix_w_topk_context', 0.10),
            w_ar_shape=getattr(hparams, 'loss_fix_w_ar_shape', 0.06),
            w_vis_wnrmse=getattr(hparams, 'loss_fix_w_vis_wnrmse', 0.02),
            w_vis_corr=getattr(hparams, 'loss_fix_w_vis_corr', 0.00),
            w_vis_hp=getattr(hparams, 'loss_fix_w_vis_hp', 0.00),
            w_vis_hp_corr=getattr(hparams, 'loss_fix_w_vis_hp_corr', 0.00),
            w_pos=getattr(hparams, 'loss_fix_w_pos', 0.02),
            bright_fracs=getattr(hparams, 'loss_fix_bright_fracs', (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02)),
            bright_weights=getattr(hparams, 'loss_fix_bright_weights', (4.0, 3.0, 2.0, 1.3, 0.7, 0.35)),
            blur_sigmas_px=getattr(hparams, 'loss_fix_blur_sigmas_px', (1.0,)),
            tau_img=getattr(hparams, 'loss_fix_tau_img', 0.003),
            focal_gamma=getattr(hparams, 'loss_fix_focal_gamma', 1.45),
            under_weight=getattr(hparams, 'loss_fix_under_weight', 3.5),
            over_weight=getattr(hparams, 'loss_fix_over_weight', 0.9),
            shell_soft_frac=getattr(hparams, 'loss_fix_shell_soft_frac', 0.0075),
            shape_frac=getattr(hparams, 'loss_fix_shape_frac', 0.04),
            ultracore_frac=getattr(hparams, 'loss_fix_ultracore_frac', 0.0008),
            core_edge_frac=getattr(hparams, 'loss_fix_core_edge_frac', 0.006),
            topk_pixels=getattr(hparams, 'loss_fix_topk_pixels', 20),
            topk_taper_sigma_px=getattr(hparams, 'loss_fix_topk_taper_sigma_px', 2.0),
            topk_under_weight=getattr(hparams, 'loss_fix_topk_under_weight', 4.5),
            topk_over_weight=getattr(hparams, 'loss_fix_topk_over_weight', 0.75),
            **later_common_loss_kwargs,
        )
        # Iteration-aware booster defaults:
        # N3 can stay moderately broad; N4+ must be tighter and numerically safer.
        if self.current_outer_iter >= int(getattr(hparams, "booster_tight_start_iter", 4)):
            booster_loss_kwargs = dict(
                w_delta_roi=getattr(hparams, 'booster_w_delta_roi', 1.15),
                w_delta_peak_rel=getattr(hparams, 'booster_w_delta_peak_rel', 1.10),
                w_delta_peak_flux=getattr(hparams, 'booster_w_delta_peak_flux', 0.10),
                w_peak_rel=getattr(hparams, 'booster_w_peak_rel', 0.45),
                w_flux_roi=getattr(hparams, 'booster_w_flux_roi', 0.22),
                w_morph=getattr(hparams, 'booster_w_morph', 0.32),
                w_peak_context=getattr(hparams, 'booster_w_peak_context', 0.10),
                w_outside_delta=getattr(hparams, 'booster_w_outside_delta', 0.18),
                w_global_anchor=getattr(hparams, 'booster_w_global_anchor', 0.04),
                w_vis_corr=getattr(hparams, 'booster_w_vis_corr', 0.02),
                w_vis_hp=getattr(hparams, 'booster_w_vis_hp', 0.04),
                w_vis_hp_corr=getattr(hparams, 'booster_w_vis_hp_corr', 0.01),
                w_pos=getattr(hparams, 'booster_w_pos', 0.01),
                roi_bright_frac=getattr(hparams, 'booster_roi_bright_frac', 0.035),
                roi_missing_frac=getattr(hparams, 'booster_roi_missing_frac', 0.006),
                roi_corr_frac=getattr(hparams, 'booster_roi_corr_frac', 0.008),
                roi_under_frac=getattr(hparams, 'booster_roi_under_frac', 0.006),
                roi_residual_frac=getattr(hparams, 'booster_roi_residual_frac', 0.004),
                topk_pixels=getattr(hparams, 'booster_topk_pixels', 10),
                roi_taper_sigma_px=getattr(hparams, 'booster_roi_taper_sigma_px', 2.1),
                peak_taper_sigma_px=getattr(hparams, 'booster_peak_taper_sigma_px', 1.4),
                blur_sigma_px=getattr(hparams, 'booster_blur_sigma_px', 0.75),
                soft_mask_frac=getattr(hparams, 'booster_soft_mask_frac', 0.005),
                tau_img=getattr(hparams, 'booster_tau_img', 0.006),
                tau_delta=getattr(hparams, 'booster_tau_delta', 0.0035),
                delta_under_weight=getattr(hparams, 'booster_delta_under_weight', 3.0),
                delta_over_weight=getattr(hparams, 'booster_delta_over_weight', 0.9),
                peak_under_weight=getattr(hparams, 'booster_peak_under_weight', 3.5),
                peak_over_weight=getattr(hparams, 'booster_peak_over_weight', 0.8),
                flux_under_weight=getattr(hparams, 'booster_flux_under_weight', 1.8),
                flux_over_weight=getattr(hparams, 'booster_flux_over_weight', 0.8),
                delta_peak_flux_floor_frac=getattr(hparams, 'booster_delta_peak_flux_floor_frac', 0.35),
                delta_peak_flux_active_frac=getattr(hparams, 'booster_delta_peak_flux_active_frac', 0.20),
                delta_peak_flux_max_rel=getattr(hparams, 'booster_delta_peak_flux_max_rel', 6.0),
                support_eps_frac=getattr(hparams, 'booster_support_eps_frac', 1e-4),
                charbonnier_eps=getattr(hparams, 'booster_charbonnier_eps', 8e-4),
                pixel_arcsec=getattr(hparams, 'cell_arcsec', 4.80132),
                fft_oversample=getattr(hparams, 'booster_fft_oversample', 2),
                vis_long_power=getattr(hparams, 'booster_vis_long_power', 2.0),
                vis_long_floor=getattr(hparams, 'booster_vis_long_floor', 0.15),
                uv_cap_margin=getattr(hparams, 'booster_uv_cap_margin', 0.98),
                uv_edge_taper_start=getattr(hparams, 'booster_uv_edge_taper_start', 0.88),
                uv_edge_taper_power=getattr(hparams, 'booster_uv_edge_taper_power', 2.5),
                strict_radial_uv_cap=getattr(hparams, 'booster_strict_radial_uv_cap', False),
            )
        else:
            booster_loss_kwargs = dict(
                w_delta_roi=getattr(hparams, 'booster_w_delta_roi', 1.10),
                w_delta_peak_rel=getattr(hparams, 'booster_w_delta_peak_rel', 1.00),
                w_delta_peak_flux=getattr(hparams, 'booster_w_delta_peak_flux', 0.12),
                w_peak_rel=getattr(hparams, 'booster_w_peak_rel', 0.50),
                w_flux_roi=getattr(hparams, 'booster_w_flux_roi', 0.25),
                w_morph=getattr(hparams, 'booster_w_morph', 0.30),
                w_peak_context=getattr(hparams, 'booster_w_peak_context', 0.12),
                w_outside_delta=getattr(hparams, 'booster_w_outside_delta', 0.14),
                w_global_anchor=getattr(hparams, 'booster_w_global_anchor', 0.04),
                w_vis_corr=getattr(hparams, 'booster_w_vis_corr', 0.02),
                w_vis_hp=getattr(hparams, 'booster_w_vis_hp', 0.04),
                w_vis_hp_corr=getattr(hparams, 'booster_w_vis_hp_corr', 0.01),
                w_pos=getattr(hparams, 'booster_w_pos', 0.01),
                roi_bright_frac=getattr(hparams, 'booster_roi_bright_frac', 0.04),
                roi_missing_frac=getattr(hparams, 'booster_roi_missing_frac', 0.008),
                roi_corr_frac=getattr(hparams, 'booster_roi_corr_frac', 0.010),
                roi_under_frac=getattr(hparams, 'booster_roi_under_frac', 0.008),
                roi_residual_frac=getattr(hparams, 'booster_roi_residual_frac', 0.005),
                topk_pixels=getattr(hparams, 'booster_topk_pixels', 12),
                roi_taper_sigma_px=getattr(hparams, 'booster_roi_taper_sigma_px', 2.4),
                peak_taper_sigma_px=getattr(hparams, 'booster_peak_taper_sigma_px', 1.6),
                blur_sigma_px=getattr(hparams, 'booster_blur_sigma_px', 0.80),
                soft_mask_frac=getattr(hparams, 'booster_soft_mask_frac', 0.005),
                tau_img=getattr(hparams, 'booster_tau_img', 0.006),
                tau_delta=getattr(hparams, 'booster_tau_delta', 0.0035),
                delta_under_weight=getattr(hparams, 'booster_delta_under_weight', 3.0),
                delta_over_weight=getattr(hparams, 'booster_delta_over_weight', 0.9),
                peak_under_weight=getattr(hparams, 'booster_peak_under_weight', 3.5),
                peak_over_weight=getattr(hparams, 'booster_peak_over_weight', 0.8),
                flux_under_weight=getattr(hparams, 'booster_flux_under_weight', 1.8),
                flux_over_weight=getattr(hparams, 'booster_flux_over_weight', 0.8),
                delta_peak_flux_floor_frac=getattr(hparams, 'booster_delta_peak_flux_floor_frac', 0.25),
                delta_peak_flux_active_frac=getattr(hparams, 'booster_delta_peak_flux_active_frac', 0.15),
                delta_peak_flux_max_rel=getattr(hparams, 'booster_delta_peak_flux_max_rel', 8.0),
                support_eps_frac=getattr(hparams, 'booster_support_eps_frac', 1e-4),
                charbonnier_eps=getattr(hparams, 'booster_charbonnier_eps', 8e-4),
                pixel_arcsec=getattr(hparams, 'cell_arcsec', 4.80132),
                fft_oversample=getattr(hparams, 'booster_fft_oversample', 2),
                vis_long_power=getattr(hparams, 'booster_vis_long_power', 2.0),
                vis_long_floor=getattr(hparams, 'booster_vis_long_floor', 0.15),
                uv_cap_margin=getattr(hparams, 'booster_uv_cap_margin', 0.98),
                uv_edge_taper_start=getattr(hparams, 'booster_uv_edge_taper_start', 0.88),
                uv_edge_taper_power=getattr(hparams, 'booster_uv_edge_taper_power', 2.5),
                strict_radial_uv_cap=getattr(hparams, 'booster_strict_radial_uv_cap', False),
            )
        self.iter1_loss_fn = BrightFidelityFFTVisLoss(**iter1_loss_kwargs).to(self.device)
        self.later_loss_fn = BrightFidelityFFTVisLoss(**later_loss_kwargs).to(self.device)
        self.booster_loss_fn = BrightActiveRegionBoosterLoss(**booster_loss_kwargs).to(self.device)
        if self.use_bright_booster:
            self.loss_fn = self.booster_loss_fn
            self.loss_profile_name = "bright_active_region_booster_v2"
        elif self.use_loss_only_brightfix:
            self.loss_fn = self.later_loss_fn
            self.loss_profile_name = "later_iter_brightfix"
        else:
            self.loss_fn = self.iter1_loss_fn
            self.loss_profile_name = "iter1_plus_vis"
        self.loss_components = {}
        # If you clip to >=0 in forward, no need for a positivity term here (we don’t include one).
        # Physics off unless you pass vis:
        #cfg["w_vis"] = 0.0
        #cfg["w_closure"] = 0.0

        # Diagnostic-only switch (off by default).
        env_dbg = os.getenv("DEBUG_UWDSR", "0") == "1"
        self.debug_uwdsr = bool(getattr(self.hparams, "debug_uwdsr", False) or env_dbg)
        self._debug_batch_idx = -1
        self._debug_stage = ""
        self._debug_max_epochs = int(getattr(self.hparams, "debug_uwdsr_max_epochs", 2))
        self._debug_max_batches = int(getattr(self.hparams, "debug_uwdsr_max_batches", 2))
        self.health_metrics = {}
        if self._is_rank0():
            print(
                f"[LOSS_PROFILE] iter={self.current_outer_iter} "
                f"brightfix_enabled={self.use_loss_only_brightfix} brightfix_iters={sorted(self.brightfix_only_iters)} "
                f"booster_enabled={self.use_bright_booster} booster_iters={sorted(self.booster_only_iters)} "
                f"loss_profile={self.loss_profile_name}",
                flush=True,
            )
        self._print_architecture_summary()

    def _is_rank0(self):
        rank = int(getattr(self, "global_rank", 0))
        return rank == 0

    def _first_unet(self):
        if isinstance(self.unet, list):
            return self.unet[0]
        return self.unet

    def _print_architecture_summary(self):
        if os.getenv("LOCAL_RANK", "0") not in {"", "0"}:
            return
        if str(getattr(self.hparams, "architecture", "uwdsr")).lower() != "uwdsr":
            return
        net = self._first_unet()
        image_mean = getattr(net, "image_mean", None)
        output_scale = getattr(net, "output_scale", None)
        head_std = getattr(net, "output_head_init_std", None)
        print(
            f"[UWDSR] residual setup: image_mean={image_mean} output_scale={output_scale} "
            f"output_head_init_std={head_std}",
            flush=True,
        )

    def _infer_batch_size(self, batch):
        if torch.is_tensor(batch) and batch.ndim > 0:
            return int(batch.shape[0])
        if isinstance(batch, (list, tuple)):
            for item in batch:
                if torch.is_tensor(item) and item.ndim > 0:
                    return int(item.shape[0])
        return None

    def _should_print_health(self):
        return (
            self._is_rank0()
            and self._debug_stage in {"train", "val"}
            and int(self._debug_batch_idx) == 0
            and int(self.current_epoch) < 5
        )

    def _emit_health_logs(self, stage, batch_size, loss):
        if isinstance(self.health_metrics, dict):
            for name, value in self.health_metrics.items():
                self.log(
                    f"{stage}_{name}",
                    value,
                    prog_bar=False,
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=batch_size,
                )
        if not self._should_print_health():
            return
        loss_scalar = float(loss.detach().item()) if torch.is_tensor(loss) else float(loss)
        parts = [f"loss={loss_scalar:.6e}"]
        for name in ("s1_delta_ratio", "output_input_ratio", "output_target_ratio", "final_output_abs_mean", "target_abs_mean"):
            if name in self.health_metrics:
                value = self.health_metrics[name]
                scalar = float(value.detach().item()) if torch.is_tensor(value) else float(value)
                parts.append(f"{name}={scalar:.6e}")
        print(
            f"[HEALTH][epoch={int(self.current_epoch)}][batch={int(self._debug_batch_idx)}][stage={stage}] "
            + " ".join(parts),
            flush=True,
        )

    def _should_debug(self, batch_idx=None):
        if not self.debug_uwdsr:
            return False
        if not self._is_rank0():
            return False
        bidx = self._debug_batch_idx if batch_idx is None else batch_idx
        return (int(self.current_epoch) < self._debug_max_epochs) and (int(bidx) < self._debug_max_batches)

    def _dbg_prefix(self, series_idx=None):
        bidx = self._debug_batch_idx
        base = f"[DBG][epoch={int(self.current_epoch)}][batch={int(bidx)}][stage={self._debug_stage}]"
        if series_idx is not None:
            return f"{base}[series={int(series_idx)+1}] "
        return base + " "

    def _warn_flags(self, name, stats, frac_mid=None, frac_zero=None, prefix=""):
        if stats is None:
            return
        flags = []
        if stats["nan_count"] > 0:
            flags.append("NaN detected")
        if stats["inf_count"] > 0:
            flags.append("Inf detected")
        if stats["std"] < 1e-8:
            flags.append("std < 1e-8")
        if stats["abs_max"] > 1e6:
            flags.append("abs_max > 1e6")
        if stats["finite_frac"] < 1.0:
            flags.append("finite fraction < 1.0")
        if frac_mid is not None and frac_mid > 0.8:
            flags.append(">80% in [0.45,0.55]")
        if frac_zero is not None and frac_zero > 0.8:
            flags.append(">80% in [-1e-3,1e-3]")
        if flags:
            print(f"{prefix}[RED_FLAG] {name}: " + "; ".join(flags), flush=True)

    def _debug_uv_weight_summary(self, uv, nWimag, prefix=""):
        uv_stats = summarize_tensor("uv", uv, prefix=prefix)
        self._warn_flags("uv", uv_stats, prefix=prefix)
        if torch.is_tensor(uv) and uv.numel() > 0:
            uv_d = uv.detach().to(torch.float32)
            if uv_d.ndim == 4 and uv_d.shape[1] == 1 and uv_d.shape[2] == 2:
                uv_d = uv_d[:, 0, :, :]
            if uv_d.ndim == 3 and uv_d.shape[1] == 2:
                u0 = uv_d[0, 0, :]
                v0 = uv_d[0, 1, :]
                nshow = min(5, u0.numel())
                print(
                    f"{prefix}uv sample0 first{nshow}: u={u0[:nshow].cpu().tolist()} v={v0[:nshow].cpu().tolist()}",
                    flush=True,
                )
                print(
                    f"{prefix}uv ranges: u[min,max]=({u0.min().item():.6e},{u0.max().item():.6e}) "
                    f"v[min,max]=({v0.min().item():.6e},{v0.max().item():.6e})",
                    flush=True,
                )

        w_stats = summarize_tensor("nWimag", nWimag, prefix=prefix)
        pos_frac = float((nWimag.detach() > 0).float().mean().item()) if torch.is_tensor(nWimag) and nWimag.numel() > 0 else 0.0
        print(f"{prefix}nWimag positive fraction={pos_frac:.6f}", flush=True)
        self._warn_flags("nWimag", w_stats, prefix=prefix)

    def _sync_operator_runtime(self):
        # Lightning/DDP can move modules after __init__; keep operator internals aligned.
        op_dev = self.device
        self.operator = self.operator.to(op_dev)
        self.operator.device = op_dev
        if getattr(self.operator, "interp_mat", None) is not None:
            self.operator.interp_mat = self.operator.interp_mat.to(op_dev)

    def forward(self, batch, stage):
        self._debug_stage = stage
        self.health_metrics = {}
        # Handle different batch structures based on num_iter
        if self.hparams.num_iter == 1:
            dirty, dirty_n, target, target_n, PSF, fname, slice, mean, a_expo, uv, nWimag, barea = batch
        else:
            res, res_n, target, target_n, rec, rec_n, PSF, fname, slice, mean, a_expo, uv, nWimag, barea = batch

        dbg_on = self._should_debug(self._debug_batch_idx)
        if set_wdsr_debug_context is not None:
            set_wdsr_debug_context(
                enabled=dbg_on,
                rank=int(getattr(self, "global_rank", 0)),
                epoch=int(self.current_epoch),
                batch_idx=int(self._debug_batch_idx),
                stage=stage,
                max_module_calls=2,
            )
        if dbg_on:
            pfx = self._dbg_prefix()
            print(f"{pfx}forward entry: num_iter={self.hparams.num_iter} layers={self.hparams.layers}", flush=True)
            if self.hparams.num_iter == 1:
                st = summarize_tensor("dirty", dirty, prefix=pfx); self._warn_flags("dirty", st, prefix=pfx)
                st = summarize_tensor("dirty_n", dirty_n, prefix=pfx); self._warn_flags("dirty_n", st, prefix=pfx)
            else:
                st = summarize_tensor("res", res, prefix=pfx); self._warn_flags("res", st, prefix=pfx)
                st = summarize_tensor("res_n", res_n, prefix=pfx); self._warn_flags("res_n", st, prefix=pfx)
                st = summarize_tensor("rec", rec, prefix=pfx); self._warn_flags("rec", st, prefix=pfx)
                st = summarize_tensor("rec_n", rec_n, prefix=pfx); self._warn_flags("rec_n", st, prefix=pfx)
            st = summarize_tensor("target", target, prefix=pfx); self._warn_flags("target", st, prefix=pfx)
            st = summarize_tensor("mean", mean, prefix=pfx); self._warn_flags("mean", st, prefix=pfx)
            self._debug_uv_weight_summary(uv, nWimag, prefix=pfx)

        self._sync_operator_runtime()
        self.operator.set_PSF(PSF, barea)
        self.operator.set_uv_imweight(uv.to(self.device), nWimag.to(self.device))

        output, time, loss = self.compute_forward(batch)
        batch_size = self._infer_batch_size(batch)
        if self.hparams.mode == 'test':
            print(f'{fname[0]}: Time: {time:.4f}')
        self.compute_metrics(output, target, a_expo, stage)
        self.log(
            f'{stage}_loss',
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self._emit_health_logs(stage, batch_size, loss)
        if stage == 'train':
            return loss
        elif stage == 'val':
            return output, target
        elif stage == 'test':
            return output, fname, slice

    def R2D2_forward(self, batch):
        if self.hparams.num_iter == 1:
            dirty, dirty_n, target, target_n, PSF, _, _, mean, _, uv, nWimag, barea = batch
            #dirty = dirty_n * (mean + 1e-110)  # For enhanced loss
            net_input = torch.cat([dirty_n, torch.zeros_like(dirty_n)], dim=1)
            prev_estimate_n = torch.zeros_like(dirty_n)
        else:
            res, res_n, target, target_n, rec, rec_n, PSF, _, _, mean, _, uv, nWimag, barea = batch
            #dirty = res_n * (mean + 1e-110)
            net_input = torch.cat([rec_n, res_n], dim=1)
            prev_estimate_n = rec_n

        self._sync_operator_runtime()
        dbg_on = self._should_debug(self._debug_batch_idx)
        if dbg_on:
            pfx = self._dbg_prefix()
            st = summarize_tensor("R2D2_forward/net_input", net_input, prefix=pfx)
            self._warn_flags("R2D2_forward/net_input", st, _fraction_in_range(net_input, 0.45, 0.55), _fraction_in_range(net_input, -1e-3, 1e-3), prefix=pfx)
            summarize_channelwise("R2D2_forward/net_input", net_input, prefix=pfx)
        start = timeit.default_timer()
        delta_n = self.unet(net_input)
        stop = timeit.default_timer()
        if dbg_on:
            pfx = self._dbg_prefix()
            st = summarize_tensor("R2D2_forward/delta_n_raw", delta_n, prefix=pfx)
            self._warn_flags("R2D2_forward/delta_n_raw", st, _fraction_in_range(delta_n, 0.45, 0.55), _fraction_in_range(delta_n, -1e-3, 1e-3), prefix=pfx)

        output_n = delta_n if self.hparams.num_iter == 1 else prev_estimate_n.to(delta_n.device) + delta_n

        if self.hparams.positivity:
        #    output_n = torch.clip(output_n, min=0, max=None)
            output_n = F.softplus(output_n, beta=2.0)
            if dbg_on:
                pfx = self._dbg_prefix()
                st = summarize_tensor("R2D2_forward/output_n_after_softplus", output_n, prefix=pfx)
                self._warn_flags("R2D2_forward/output_n_after_softplus", st, _fraction_in_range(output_n, 0.45, 0.55), _fraction_in_range(output_n, -1e-3, 1e-3), prefix=pfx)

        output = output_n * (mean + 1e-110)
        target = target_n * (mean + 1e-110)
        net_input_abs_mean = net_input.detach().abs().mean()
        delta_n_abs_mean = delta_n.detach().abs().mean()
        output_n_abs_mean = output_n.detach().abs().mean()
        output_abs_mean = output.detach().abs().mean()
        target_abs_mean = target.detach().abs().mean()
        self.health_metrics = {
            "s1_delta_ratio": delta_n_abs_mean / (net_input_abs_mean + 1e-12),
            "output_input_ratio": output_n_abs_mean / (net_input_abs_mean + 1e-12),
            "output_target_ratio": output_abs_mean / (target_abs_mean + 1e-12),
            "final_output_abs_mean": output_abs_mean,
            "target_abs_mean": target_abs_mean,
        }
        if dbg_on:
            pfx = self._dbg_prefix()
            st = summarize_tensor("R2D2_forward/output", output, prefix=pfx)
            self._warn_flags("R2D2_forward/output", st, _fraction_in_range(output, 0.45, 0.55), _fraction_in_range(output, -1e-3, 1e-3), prefix=pfx)
            st = summarize_tensor("R2D2_forward/target", target, prefix=pfx)
            self._warn_flags("R2D2_forward/target", st, _fraction_in_range(target, 0.45, 0.55), _fraction_in_range(target, -1e-3, 1e-3), prefix=pfx)

        # USE ENHANCED LOSS FUNCTION
        #!!!!!!!!!for the previous non-varing loss:
        # loss, loss_dict = self.loss_fn(output, target,
        #                                operator=self.operator if hasattr(self, 'operator') else None,
        #                                dirty=dirty)

        #for the varying!
        # vis_w = self._loss_visibility_weights(nWimag)
        # loss, loss_dict = self.loss_fn(
        #     output,
        #     target,
        #     uv=uv,
        #     visibility_weights=vis_w,
        #     global_step=int(self.global_step),
        # )
        vis_w = _loss_visibility_weights(nWimag)
        if dbg_on:
            pfx = self._dbg_prefix()
            st = summarize_tensor("R2D2_forward/vis_w", vis_w, prefix=pfx)
            self._warn_flags("R2D2_forward/vis_w", st, prefix=pfx)
            print(
                f"{pfx}loss kwargs(single): uv_passed={uv is not None} visibility_weights_passed={vis_w is not None} "
                f"operator_passed=False dirty_passed=False",
                flush=True,
            )
        loss_kwargs = {
            "uv": uv,
            "visibility_weights": vis_w,
            "global_step": int(self.global_step),
        }
        if self.hparams.num_iter > 1:
            loss_kwargs["reference_image"] = rec
            loss_kwargs["residual_image"] = res
        loss, loss_dict = self.loss_fn(
            output,
            target,
            **loss_kwargs,
        )
        if dbg_on:
            pfx = self._dbg_prefix()
            lv = float(loss.detach().item()) if torch.is_tensor(loss) else float(loss)
            print(f"{pfx}loss(single)={lv:.6e}", flush=True)
            if isinstance(loss_dict, dict):
                print(f"{pfx}loss_dict(single) keys={list(loss_dict.keys())}", flush=True)
                for k, v in loss_dict.items():
                    if torch.is_tensor(v):
                        sval = float(v.detach().item()) if v.numel() == 1 else float(v.detach().mean().item())
                    else:
                        sval = float(v)
                    print(f"{pfx}loss_dict(single)[{k}]={sval:.6e}", flush=True)
                    if not np.isfinite(sval):
                        print(f"{pfx}[RED_FLAG] loss_dict(single)[{k}] is non-finite", flush=True)

        self.loss_components = loss_dict
        return output, stop - start, loss

    def R2D2Net_forward_series(self, batch):
        """
        TRUE R2D2/R3D3 Series Architecture Implementation
        """
        dbg_on = self._should_debug(self._debug_batch_idx)
        if dbg_on:
            print(
                f"{self._dbg_prefix()}R2D2Net_forward_series entry: num_iter_case="
                f"{'N1' if self.hparams.num_iter == 1 else 'Ni'} layers={self.hparams.layers}",
                flush=True,
            )
        if self.hparams.num_iter == 1:
            dirty, dirty_n, target, _, PSF, _, _, mean, _, uv, nWimag, barea = batch
            #target_n = T.normalize(target, mean, eps=1e-110)
            # For first iteration in series, start with zeros
            current_estimate = torch.zeros_like(dirty_n)
            current_estimate_n = torch.zeros_like(dirty_n)
            # First series component input: normalized dirty + zero estimate
            series_input = torch.cat([dirty_n, current_estimate_n], dim=1)

            # dirty_for_loss = dirty  # original dirty (A^H y)
            # aux_dc = {"dc_dirty_mode": "base"}  # tell loss we're in 'base' mode
        else:
            res_prev, res_prev_n, target, target_n, rec, rec_n, PSF, _, _, mean, _, uv, nWimag, barea = batch
            rec_n = T.normalize(rec, mean, eps=1e-110)
            # For subsequent iterations, start with previous reconstruction
            current_estimate = rec
            current_estimate_n = rec_n
            # First series component input: previous residual + previous estimate
            series_input = torch.cat([res_prev_n, current_estimate_n], dim=1)

            # dirty_for_loss = res_prev  # residual before this series
            # aux_dc = {
            #     "dc_dirty_mode": "residual",  # tell loss we're in 'residual' mode
            #     "rec": rec  # used to form (x_final - rec)
            # }

        series_norm_mean = mean

        if dbg_on:
            pfx = self._dbg_prefix()
            if self.hparams.num_iter == 1:
                st = summarize_tensor("entry/dirty", dirty, prefix=pfx); self._warn_flags("entry/dirty", st, _fraction_in_range(dirty, 0.45, 0.55), _fraction_in_range(dirty, -1e-3, 1e-3), prefix=pfx)
                st = summarize_tensor("entry/dirty_n", dirty_n, prefix=pfx); self._warn_flags("entry/dirty_n", st, _fraction_in_range(dirty_n, 0.45, 0.55), _fraction_in_range(dirty_n, -1e-3, 1e-3), prefix=pfx)
            else:
                st = summarize_tensor("entry/res_prev", res_prev, prefix=pfx); self._warn_flags("entry/res_prev", st, _fraction_in_range(res_prev, 0.45, 0.55), _fraction_in_range(res_prev, -1e-3, 1e-3), prefix=pfx)
                st = summarize_tensor("entry/res_prev_n", res_prev_n, prefix=pfx); self._warn_flags("entry/res_prev_n", st, _fraction_in_range(res_prev_n, 0.45, 0.55), _fraction_in_range(res_prev_n, -1e-3, 1e-3), prefix=pfx)
                st = summarize_tensor("entry/rec", rec, prefix=pfx); self._warn_flags("entry/rec", st, _fraction_in_range(rec, 0.45, 0.55), _fraction_in_range(rec, -1e-3, 1e-3), prefix=pfx)
                st = summarize_tensor("entry/rec_n", rec_n, prefix=pfx); self._warn_flags("entry/rec_n", st, _fraction_in_range(rec_n, 0.45, 0.55), _fraction_in_range(rec_n, -1e-3, 1e-3), prefix=pfx)
            st = summarize_tensor("entry/target", target, prefix=pfx); self._warn_flags("entry/target", st, _fraction_in_range(target, 0.45, 0.55), _fraction_in_range(target, -1e-3, 1e-3), prefix=pfx)
            st = summarize_tensor("entry/mean", mean, prefix=pfx); self._warn_flags("entry/mean", st, prefix=pfx)
            self._debug_uv_weight_summary(uv, nWimag, prefix=pfx)
            st = summarize_tensor("entry/series_input_init", series_input, prefix=pfx); self._warn_flags("entry/series_input_init", st, _fraction_in_range(series_input, 0.45, 0.55), _fraction_in_range(series_input, -1e-3, 1e-3), prefix=pfx)
            summarize_channelwise("entry/series_input_init", series_input, prefix=pfx)
            st = summarize_tensor("entry/current_estimate_n_init", current_estimate_n, prefix=pfx); self._warn_flags("entry/current_estimate_n_init", st, _fraction_in_range(current_estimate_n, 0.45, 0.55), _fraction_in_range(current_estimate_n, -1e-3, 1e-3), prefix=pfx)

        self._sync_operator_runtime()
        start = timeit.default_timer()
        s1_delta_ratio = None
        s1_delta_abs_mean = None

        # ========== TRUE SERIES PROCESSING ==========
        for series_idx in range(self.hparams.layers):
            #logger.debug(f"Processing series component {series_idx + 1}")

            # Apply current series component (U-Net)
            # Keep AMP/autocast dtype; avoid forcing float32.
            series_input = series_input.to(self.device)
            current_estimate_n = current_estimate_n.to(self.device)
            #logger.debug(f"Apply current series component {series_idx + 1}")
            if dbg_on:
                pfxs = self._dbg_prefix(series_idx)
                st = summarize_tensor("series_input", series_input, prefix=pfxs)
                self._warn_flags("series_input", st, _fraction_in_range(series_input, 0.45, 0.55), _fraction_in_range(series_input, -1e-3, 1e-3), prefix=pfxs)
                summarize_channelwise("series_input", series_input, prefix=pfxs)
                if series_input.ndim == 4 and series_input.shape[0] > 0 and series_input.shape[1] >= 2:
                    ch0 = series_input[0, 0]
                    ch1 = series_input[0, 1]
                    ch0_abs_mean = float(ch0.detach().abs().mean().item())
                    ch1_abs_mean = float(ch1.detach().abs().mean().item())
                    ch0_l2 = float(torch.norm(ch0.detach()).item())
                    ch1_l2 = float(torch.norm(ch1.detach()).item())
                    print(
                        f"{pfxs}series_input sample0 channel stats: ch0_abs_mean={ch0_abs_mean:.6e} ch0_l2={ch0_l2:.6e} "
                        f"ch1_abs_mean={ch1_abs_mean:.6e} ch1_l2={ch1_l2:.6e}",
                        flush=True,
                    )

            # Series component output: incremental improvement
            delta_estimate_n = self.unet[series_idx](series_input)
            delta_abs_mean = delta_estimate_n.detach().abs().mean()
            inp_abs_mean = series_input.detach().abs().mean()
            delta_to_input_ratio = delta_abs_mean / (inp_abs_mean + 1e-12)
            if series_idx == 0:
                s1_delta_ratio = delta_to_input_ratio
                s1_delta_abs_mean = delta_abs_mean
            #logger.debug(f" Series component output: incremental improvement {series_idx + 1}")
            if dbg_on:
                pfxs = self._dbg_prefix(series_idx)
                st_delta = summarize_tensor("delta_estimate_n", delta_estimate_n, prefix=pfxs)
                self._warn_flags("delta_estimate_n", st_delta, _fraction_in_range(delta_estimate_n, 0.45, 0.55), _fraction_in_range(delta_estimate_n, -1e-3, 1e-3), prefix=pfxs)
                summarize_channelwise("delta_estimate_n", delta_estimate_n, prefix=pfxs)
                delta_abs_mean = float(delta_abs_mean.item()) if delta_estimate_n.numel() > 0 else 0.0
                delta_abs_max = float(delta_estimate_n.detach().abs().max().item()) if delta_estimate_n.numel() > 0 else 0.0
                delta_l2 = float(torch.norm(delta_estimate_n.detach()).item()) if delta_estimate_n.numel() > 0 else 0.0
                inp_abs_mean = float(inp_abs_mean.item()) if series_input.numel() > 0 else 0.0
                delta_to_input_ratio = float(delta_to_input_ratio.item())
                print(
                    f"{pfxs}delta stats: abs_mean={delta_abs_mean:.6e} abs_max={delta_abs_max:.6e} "
                    f"l2={delta_l2:.6e} delta_to_input_ratio={delta_to_input_ratio:.6e}",
                    flush=True,
                )
                is_near_const = (float(delta_estimate_n.detach().std(unbiased=False).item()) < 1e-8) or (
                    abs(float(delta_estimate_n.detach().min().item())) < 1e-8 and abs(float(delta_estimate_n.detach().max().item())) < 1e-8
                )
                print(f"{pfxs}delta nearly_constant={is_near_const}", flush=True)
                if not torch.isfinite(delta_estimate_n).all():
                    print(f"{pfxs}[RED_FLAG] delta_estimate_n has NaN/Inf", flush=True)

            # UPDATE ESTIMATE: Add incremental improvement
            current_estimate_n = current_estimate_n + delta_estimate_n
            #logger.debug(f" UPDATE ESTIMATE  {series_idx + 1}")
            if dbg_on:
                pfxs = self._dbg_prefix(series_idx)
                st = summarize_tensor("current_estimate_n_after_update", current_estimate_n, prefix=pfxs)
                self._warn_flags("current_estimate_n_after_update", st, _fraction_in_range(current_estimate_n, 0.45, 0.55), _fraction_in_range(current_estimate_n, -1e-3, 1e-3), prefix=pfxs)
                delta_abs_mean = float(delta_estimate_n.detach().abs().mean().item()) if delta_estimate_n.numel() > 0 else 0.0
                cur_abs_mean = float(current_estimate_n.detach().abs().mean().item()) if current_estimate_n.numel() > 0 else 0.0
                update_ratio = delta_abs_mean / (cur_abs_mean + 1e-12)
                print(f"{pfxs}update_ratio={update_ratio:.6e}", flush=True)

            # Scale back to physical units for residual computation
            current_estimate = current_estimate_n * (series_norm_mean + 1e-110)
            #logger.debug(f"  Scale back to physical units for residual computation {series_idx + 1}")
            if dbg_on:
                pfxs = self._dbg_prefix(series_idx)
                st = summarize_tensor("current_estimate", current_estimate, prefix=pfxs)
                self._warn_flags("current_estimate", st, _fraction_in_range(current_estimate, 0.45, 0.55), _fraction_in_range(current_estimate, -1e-3, 1e-3), prefix=pfxs)

            # ===== RESIDUAL COMPUTATION FOR NEXT SERIES COMPONENT =====
            if series_idx < self.hparams.layers - 1:  # Not the last component

                if self.hparams.num_iter == 1:
                    # Compute residual: dirty - model prediction
                    logger.debug("Computing residual: dirty - current_estimate")
                    residual = self.operator.gen_res(dirty, current_estimate)
                else:
                    # Compute residual: previous_residual - improvement
                    logger.debug("Computing residual: res_prev - estimate_improvement")
                    estimate_improvement = current_estimate - rec
                    residual = self.operator.gen_res(res_prev, estimate_improvement)

                # Normalize estimate and residual for next series component
                if self.hparams.num_iter == 1:
                    current_estimate_n, series_norm_mean = T.normalize_instance(current_estimate, eps=1e-110)
                    residual_n = T.normalize(residual, series_norm_mean, eps=1e-110)
                else:
                    current_estimate_n = T.normalize(current_estimate, series_norm_mean, eps=1e-110)
                    residual_n = T.normalize(residual, series_norm_mean, eps=1e-110)

                # Prepare input for next series component
                current_estimate_n = current_estimate_n.to(residual.device)
                series_input = torch.cat([residual_n, current_estimate_n], dim=1)

                logger.debug(f"Series component {series_idx + 1} processed, residual computed")
                if dbg_on:
                    pfxs = self._dbg_prefix(series_idx)
                    st = summarize_tensor("residual", residual, prefix=pfxs)
                    self._warn_flags("residual", st, _fraction_in_range(residual, 0.45, 0.55), _fraction_in_range(residual, -1e-3, 1e-3), prefix=pfxs)
                    st = summarize_tensor("residual_n", residual_n, prefix=pfxs)
                    self._warn_flags("residual_n", st, _fraction_in_range(residual_n, 0.45, 0.55), _fraction_in_range(residual_n, -1e-3, 1e-3), prefix=pfxs)
                    st = summarize_tensor("current_estimate_n_renorm", current_estimate_n, prefix=pfxs)
                    self._warn_flags("current_estimate_n_renorm", st, _fraction_in_range(current_estimate_n, 0.45, 0.55), _fraction_in_range(current_estimate_n, -1e-3, 1e-3), prefix=pfxs)
                    st = summarize_tensor("series_input_next", series_input, prefix=pfxs)
                    frac_mid = _fraction_in_range(series_input, 0.45, 0.55)
                    frac_zero = _fraction_in_range(series_input, -1e-3, 1e-3)
                    self._warn_flags("series_input_next", st, frac_mid, frac_zero, prefix=pfxs)
                    print(
                        f"{pfxs}series_norm_mean={float(series_norm_mean.detach().mean().item()) if torch.is_tensor(series_norm_mean) else float(series_norm_mean):.6e} "
                        f"series_input_next_mean={float(series_input.detach().mean().item()):.6e} "
                        f"series_input_next_std={float(series_input.detach().std(unbiased=False).item()):.6e} "
                        f"frac_in[0.45,0.55]={frac_mid:.6f} frac_in[-1e-3,1e-3]={frac_zero:.6f}",
                        flush=True,
                    )

        stop = timeit.default_timer()

        # Final output in physical units
        final_output = current_estimate
        final_output_abs_mean = final_output.detach().abs().mean()
        target_abs_mean = target.detach().abs().mean()
        self.health_metrics = {
            "s1_delta_ratio": s1_delta_ratio if s1_delta_ratio is not None else torch.tensor(0.0, device=final_output.device),
            "s1_delta_abs_mean": s1_delta_abs_mean if s1_delta_abs_mean is not None else torch.tensor(0.0, device=final_output.device),
            "output_target_ratio": final_output_abs_mean / (target_abs_mean + 1e-12),
            "final_output_abs_mean": final_output_abs_mean,
            "target_abs_mean": target_abs_mean,
        }
        if dbg_on:
            pfx = self._dbg_prefix()
            st = summarize_tensor("final_output_pre_positivity", final_output, prefix=pfx)
            self._warn_flags("final_output_pre_positivity", st, _fraction_in_range(final_output, 0.45, 0.55), _fraction_in_range(final_output, -1e-3, 1e-3), prefix=pfx)
            st = summarize_tensor("target_for_loss", target, prefix=pfx)
            self._warn_flags("target_for_loss", st, _fraction_in_range(target, 0.45, 0.55), _fraction_in_range(target, -1e-3, 1e-3), prefix=pfx)

        # Optionally apply positivity constraint
        loss_input = final_output
        if getattr(self.hparams, 'positivity', False):
            pos_out = F.softplus(final_output, beta=2.0)
            final_output = pos_out
            loss_input = final_output
            if dbg_on:
                pfx = self._dbg_prefix()
                st = summarize_tensor("final_output_post_softplus", pos_out, prefix=pfx)
                self._warn_flags("final_output_post_softplus", st, _fraction_in_range(pos_out, 0.45, 0.55), _fraction_in_range(pos_out, -1e-3, 1e-3), prefix=pfx)
                print(f"{pfx}positivity enabled: loss receives softplus tensor=True", flush=True)
        elif dbg_on:
            print(f"{self._dbg_prefix()}positivity disabled: loss receives pre-softplus tensor=True", flush=True)
        #    final_output = torch.clip(final_output, min=0, max=None)

        final_output_abs_mean = final_output.detach().abs().mean()
        target_abs_mean = target.detach().abs().mean()
        self.health_metrics["output_target_ratio"] = final_output_abs_mean / (target_abs_mean + 1e-12)
        self.health_metrics["final_output_abs_mean"] = final_output_abs_mean

        # USE ENHANCED LOSS FUNCTION
        # loss, loss_dict = self.loss_fn(final_output, target,
        #                                operator=self.operator,
        #                                #measured_vis=uv,  # complex (B,N) or (...,2)
        #                                #visibility_weights=nWimag,  # float (B,N), optional
        #                                dirty=dirty_for_loss)

        # add loss in visibility domain
        # vis_w = self._loss_visibility_weights(nWimag)
        # loss, loss_dict = self.loss_fn(
        #     final_output,
        #     target,
        #     uv=uv,
        #     visibility_weights=vis_w,
        #     global_step=int(self.global_step),
        # )
        vis_w = _loss_visibility_weights(nWimag)
        loss_kwargs = {
            "uv": uv,
            "visibility_weights": vis_w,
            "global_step": int(self.global_step),
        }
        if self.hparams.num_iter > 1:
            loss_kwargs["reference_image"] = rec
            loss_kwargs["residual_image"] = res_prev
        if dbg_on:
            pfx = self._dbg_prefix()
            print(
                f"{pfx}loss kwargs(series): keys={list(loss_kwargs.keys())} "
                f"uv_passed={loss_kwargs.get('uv', None) is not None} "
                f"operator_passed=False dirty_passed=False visibility_weights_passed={loss_kwargs.get('visibility_weights', None) is not None}",
                flush=True,
            )
        loss, loss_dict = self.loss_fn(
            loss_input,
            target,
            **loss_kwargs,
        )
        if dbg_on:
            pfx = self._dbg_prefix()
            lv = float(loss.detach().item()) if torch.is_tensor(loss) else float(loss)
            print(f"{pfx}loss(series)={lv:.6e}", flush=True)
            if not np.isfinite(lv):
                print(f"{pfx}[RED_FLAG] loss(series) is non-finite", flush=True)
            if isinstance(loss_dict, dict):
                print(f"{pfx}loss_dict(series) keys={list(loss_dict.keys())}", flush=True)
                for k, v in loss_dict.items():
                    if torch.is_tensor(v):
                        sval = float(v.detach().item()) if v.numel() == 1 else float(v.detach().mean().item())
                    else:
                        sval = float(v)
                    print(f"{pfx}loss_dict(series)[{k}]={sval:.6e}", flush=True)
                    if not np.isfinite(sval):
                        print(f"{pfx}[RED_FLAG] loss_dict(series)[{k}] is non-finite", flush=True)



        self.loss_components = loss_dict
        logger.debug(f"Series processing complete. Final output shape: {final_output.shape}")

        return final_output, stop - start, loss

    def training_step(self, batch, batch_idx):
        """Enhanced training step with loss component logging"""
        self._debug_batch_idx = int(batch_idx)
        self._debug_stage = "train"
        loss = self.forward(batch, 'train')
        batch_size = self._infer_batch_size(batch)

        # Log individual loss components
        logs = {'loss': loss.item()}
        for key, value in self.loss_components.items():
            if isinstance(value, torch.Tensor):
                logs[f'loss_{key}'] = value.item()
                self.log(f'train_loss_{key}', value.item(), on_step=True, on_epoch=True, batch_size=batch_size)

        self.train_logs.append(dict(loss=loss.detach(), log=logs))
        return dict(loss=loss, log=logs)

    def validation_step(self, batch, batch_idx):
        self._debug_batch_idx = int(batch_idx)
        self._debug_stage = "val"
        output, target = self.forward(batch, 'val')
        batch_size = self._infer_batch_size(batch)
        for key, value in self.loss_components.items():
            if isinstance(value, torch.Tensor):
                scalar = value.detach().mean() if value.numel() > 1 else value.detach()
                self.log(
                    f'val_loss_{key}',
                    scalar,
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=batch_size,
                )
        self.val_logs.append({
            'output': output,
            'target': target,
        })

    def test_step(self, batch, batch_idx):
        self._debug_batch_idx = int(batch_idx)
        self._debug_stage = "test"
        output, fname, slice = self.forward(batch, 'test')
        self.test_logs.append({'output': output,
                               'fname': fname,
                               'slice': slice})

    def predict_step(self, batch, batch_idx):
        self._debug_batch_idx = int(batch_idx)
        self._debug_stage = "predict"
        predictions = self.forward(batch, 'test_single')
        return predictions

    def _grad_summary_for_module(self, module, tag, prefix):
        total_sq = 0.0
        max_abs = 0.0
        none_count = 0
        nonfinite_count = 0
        nparams = 0
        named = list(module.named_parameters())
        for _, p in named:
            nparams += 1
            g = p.grad
            if g is None:
                none_count += 1
                continue
            gd = g.detach()
            if not torch.isfinite(gd).all():
                nonfinite_count += 1
            gn = torch.norm(gd).item()
            total_sq += gn * gn
            gabs = gd.abs().max().item() if gd.numel() > 0 else 0.0
            max_abs = max(max_abs, gabs)
        total_norm = total_sq ** 0.5
        print(
            f"{prefix}grad[{tag}]: total_norm={total_norm:.6e} max_abs={max_abs:.6e} "
            f"none_grads={none_count}/{nparams} nonfinite_grads={nonfinite_count}",
            flush=True,
        )
        if (not np.isfinite(total_norm)) or (not np.isfinite(max_abs)):
            print(f"{prefix}[RED_FLAG] grad[{tag}] norm/max is non-finite", flush=True)

        weight_params = [(n, p) for n, p in named if "weight" in n]
        if weight_params:
            first_n, first_p = weight_params[0]
            last_n, last_p = weight_params[-1]
            for nm, pp, lab in ((first_n, first_p, "first_weight"), (last_n, last_p, "last_weight")):
                if pp.grad is None:
                    print(f"{prefix}grad[{tag}][{lab}={nm}]: grad=None", flush=True)
                    continue
                gd = pp.grad.detach()
                g_mean = float(gd.abs().mean().item()) if gd.numel() > 0 else 0.0
                g_max = float(gd.abs().max().item()) if gd.numel() > 0 else 0.0
                g_norm = float(torch.norm(gd).item()) if gd.numel() > 0 else 0.0
                finite = float(torch.isfinite(gd).float().mean().item()) if gd.numel() > 0 else 1.0
                print(
                    f"{prefix}grad[{tag}][{lab}={nm}]: abs_mean={g_mean:.6e} abs_max={g_max:.6e} "
                    f"norm={g_norm:.6e} finite_frac={finite:.6f}",
                    flush=True,
                )
                if finite < 1.0:
                    print(f"{prefix}[RED_FLAG] grad[{tag}][{lab}] finite fraction < 1.0", flush=True)

    def on_after_backward(self):
        if not self._should_debug(self._debug_batch_idx):
            return
        pfx = self._dbg_prefix()
        lr = None
        if len(self.trainer.optimizers) > 0 and len(self.trainer.optimizers[0].param_groups) > 0:
            lr = self.trainer.optimizers[0].param_groups[0].get("lr", None)
        clip_val = getattr(self.hparams, "gradient_clip_val", None)
        print(f"{pfx}after_backward: lr={lr} gradient_clip_val={clip_val}", flush=True)

        if isinstance(self.unet, list):
            for i, net_i in enumerate(self.unet):
                self._grad_summary_for_module(net_i, f"unet{i+1}", pfx)
        else:
            self._grad_summary_for_module(self.unet, "unet", pfx)

    def configure_optimizers(self):
        optim = torch.optim.RMSprop(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optim, self.hparams.lr_step_size, self.hparams.lr_gamma)
        return [optim], [scheduler]

    def train_data_transform(self):
        return self.DataTransform()

    def val_data_transform(self):
        return self.DataTransform()

    def test_data_transform(self):
        return self.DataTransform()

    # ===== PARAMETER TUNING STRATEGY =====

def solar_parameter_tuning_guide():
    """
    Step-by-step guide for tuning solar parameters
    """
    tuning_strategy = """

    SOLAR DISK PARAMETER TUNING STRATEGY:

    1. START WITH BASELINE:
       --delta_structure=3.0    # Emphasize large-scale structure
       --disk_weight=2.0        # Strong disk preservation
       --alpha_intensity=1.0    # Balanced source/disk weighting

    2. IF DISK IS TOO SMOOTH (losing sources):
       INCREASE: --alpha_intensity (1.0 → 1.5)
       DECREASE: --disk_weight (2.0 → 1.5)

    3. IF SOURCES ARE TOO DOMINANT (losing disk):
       INCREASE: --disk_weight (2.0 → 3.0)
       INCREASE: --delta_structure (3.0 → 4.0)
       DECREASE: --alpha_intensity (1.0 → 0.8)

    4. IF DISK HAS ARTIFACTS:
       INCREASE: --smoothness_weight (1.5 → 2.0)
       INCREASE: --gamma_physics (0.8 → 1.0)

    5. IF DISK BOUNDARIES ARE WRONG:
       ADJUST: --disk_threshold (0.1 → 0.05 or 0.15)

    6. MONITORING:
       Watch loss components: disk_loss vs intensity_loss
       High disk_loss = need more disk emphasis
       High intensity_loss = need more source emphasis
    """
    return tuning_strategy
