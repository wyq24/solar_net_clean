
import math
from typing import Dict, Optional, Sequence, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class BrightFidelityFFTVisLoss(nn.Module):
    """
    U-WDSR starter loss for solar R2D2/R3D3-style training.

    Design goal:
      - keep the main pressure on bright-shell fidelity
      - keep compute modest
      - keep the public call signature compatible with the existing R2D2_model
      - keep the shape / dimension handling robust

    This version intentionally starts simpler than the more aggressive v2 loss:
      * main image term: disjoint bright-shell relative loss
      * small shell-wise flux term
      * light active-region shape term
      * tiny support-aware visibility WNRMSE term (warm-started)
      * positivity penalty

    Extra terms from the heavier loss (ultracore, core-peak, core-edge,
    visibility correlation, long-baseline vis term) are still supported by the
    constructor for compatibility, but they default to zero and are only
    computed when their weight is > 0. This keeps resource use down.
    """

    def __init__(
        self,
        w_base: float = 0.08,
        w_bright: float = 1.00,
        w_flux: float = 0.18,
        w_ultracore: float = 0.00,
        w_core_peak: float = 0.00,
        w_core_edge: float = 0.00,
        w_topk_rel: float = 0.00,
        w_topk_flux: float = 0.00,
        w_topk_context: float = 0.00,
        w_ar_shape: Optional[float] = None,
        w_ar_blur: Optional[float] = None,  # backward-compatible alias
        w_vis_wnrmse: float = 0.05,
        w_vis_corr: float = 0.00,
        w_vis_hp: float = 0.00,
        w_vis_hp_corr: float = 0.00,
        w_pos: float = 0.02,
        bright_fracs: Sequence[float] = (0.002, 0.01, 0.02, 0.03, 0.05, 0.08),
        bright_weights: Sequence[float] = (2.2, 1.7, 1.3, 1.0, 0.65, 0.35),
        blur_sigmas_px: Sequence[float] = (1.0,),
        vis_hp_sigma_px: float = 6.0,   # accepted for compatibility; unused here
        pixel_arcsec: float = 4.80132,
        fft_oversample: int = 2,
        tau_img: float = 0.01,
        focal_gamma: float = 1.0,
        under_weight: float = 2.0,
        over_weight: float = 1.0,
        vis_long_power: float = 1.5,    # accepted for compatibility
        vis_long_floor: float = 0.10,   # accepted for compatibility
        vis_warmup_steps: int = 1500,
        charbonnier_eps: float = 1e-3,
        softpeak_beta: float = 16.0,
        shell_soft_frac: float = 0.01,
        shape_frac: Optional[float] = 0.08,
        support_eps_frac: float = 1e-4,
        ultracore_frac: float = 0.001,
        core_edge_frac: float = 0.01,
        topk_pixels: int = 20,
        topk_taper_sigma_px: float = 2.0,
        topk_under_weight: float = 4.5,
        topk_over_weight: float = 0.75,
        uv_cap_margin: float = 0.98,
        uv_edge_taper_start: float = 0.90,
        uv_edge_taper_power: float = 2.0,
        strict_radial_uv_cap: bool = False,
        uv_unit: str = "auto",
        uv_auto_rad_threshold: float = 128.0,
    ):
        super().__init__()

        if len(bright_fracs) != len(bright_weights):
            raise ValueError("bright_fracs and bright_weights must have the same length.")
        if fft_oversample < 1:
            raise ValueError("fft_oversample must be >= 1")
        if not (0.0 < uv_cap_margin <= 1.0):
            raise ValueError("uv_cap_margin must be in (0,1].")
        if not (0.0 <= uv_edge_taper_start <= 1.0):
            raise ValueError("uv_edge_taper_start must be in [0,1].")
        if uv_edge_taper_power <= 0:
            raise ValueError("uv_edge_taper_power must be > 0.")
        if uv_auto_rad_threshold <= 0:
            raise ValueError("uv_auto_rad_threshold must be > 0.")
        if int(topk_pixels) < 1:
            raise ValueError("topk_pixels must be >= 1.")
        if float(topk_taper_sigma_px) < 0.0:
            raise ValueError("topk_taper_sigma_px must be >= 0.")

        bright_fracs = tuple(sorted(float(x) for x in bright_fracs))
        if any((x <= 0.0 or x >= 1.0) for x in bright_fracs):
            raise ValueError("bright_fracs must be in (0,1).")
        if w_ar_shape is None:
            w_ar_shape = 0.10 if w_ar_blur is None else float(w_ar_blur)

        self.w_base = float(w_base)
        self.w_bright = float(w_bright)
        self.w_flux = float(w_flux)
        self.w_ultracore = float(w_ultracore)
        self.w_core_peak = float(w_core_peak)
        self.w_core_edge = float(w_core_edge)
        self.w_topk_rel = float(w_topk_rel)
        self.w_topk_flux = float(w_topk_flux)
        self.w_topk_context = float(w_topk_context)
        self.w_ar_shape = float(w_ar_shape)
        self.w_vis_wnrmse = float(w_vis_wnrmse)
        self.w_vis_corr = float(w_vis_corr)
        self.w_vis_hp = float(w_vis_hp)
        self.w_vis_hp_corr = float(w_vis_hp_corr)
        self.w_pos = float(w_pos)

        self.bright_fracs = bright_fracs
        self.bright_weights = tuple(float(x) for x in bright_weights)
        self.blur_sigmas_px = tuple(float(x) for x in blur_sigmas_px)

        self.pixel_arcsec = float(pixel_arcsec)
        self.pixel_rad = float(pixel_arcsec) * math.pi / (180.0 * 3600.0)
        self.fft_oversample = int(fft_oversample)
        self.tau_img = float(tau_img)
        self.focal_gamma = float(focal_gamma)
        self.under_weight = float(under_weight)
        self.over_weight = float(over_weight)
        self.vis_long_power = float(vis_long_power)
        self.vis_long_floor = float(vis_long_floor)
        self.vis_warmup_steps = int(vis_warmup_steps)
        self.charbonnier_eps = float(charbonnier_eps)
        self.softpeak_beta = float(softpeak_beta)
        self.shell_soft_frac = float(shell_soft_frac)
        self.shape_frac = None if shape_frac is None else float(shape_frac)
        self.support_eps_frac = float(support_eps_frac)
        self.ultracore_frac = float(ultracore_frac)
        self.core_edge_frac = float(core_edge_frac)
        self.topk_pixels = int(topk_pixels)
        self.topk_taper_sigma_px = float(topk_taper_sigma_px)
        self.topk_under_weight = float(topk_under_weight)
        self.topk_over_weight = float(topk_over_weight)
        self.uv_cap_margin = float(uv_cap_margin)
        self.uv_edge_taper_start = float(uv_edge_taper_start)
        self.uv_edge_taper_power = float(uv_edge_taper_power)
        self.strict_radial_uv_cap = bool(strict_radial_uv_cap)
        self.uv_unit = str(uv_unit).strip().lower()
        self.uv_auto_rad_threshold = float(uv_auto_rad_threshold)

        self.register_buffer("_warmup_anchor", torch.tensor(-1, dtype=torch.long), persistent=False)

        for i, sigma in enumerate(self.blur_sigmas_px):
            self.register_buffer(f"blur_kernel_{i}", self._gaussian2d_kernel(float(sigma)))
        self.register_buffer("sobel_x", torch.tensor(
            [[[-1.0, 0.0, 1.0],
              [-2.0, 0.0, 2.0],
              [-1.0, 0.0, 1.0]]], dtype=torch.float32
        ).unsqueeze(0))
        self.register_buffer("sobel_y", torch.tensor(
            [[[-1.0, -2.0, -1.0],
              [ 0.0,  0.0,  0.0],
              [ 1.0,  2.0,  1.0]]], dtype=torch.float32
        ).unsqueeze(0))

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        uv: Optional[torch.Tensor] = None,
        visibility_weights: Optional[torch.Tensor] = None,
        measured_vis: Optional[torch.Tensor] = None,
        global_step: int = 0,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        p = _ensure_nchw(_nanfinite(prediction))
        t = _ensure_nchw(_nanfinite(target))

        if p.shape != t.shape:
            raise ValueError(f"prediction and target must have same shape, got {p.shape} vs {t.shape}")
        if p.ndim != 4 or p.shape[1] != 1:
            raise ValueError(f"Expected single-channel image tensors shaped (B,1,H,W) or broadcastable to that, got {p.shape}")

        if self._warmup_anchor.item() < 0:
            self._warmup_anchor.fill_(int(global_step))
        ramp = min(max((int(global_step) - int(self._warmup_anchor.item())) / max(self.vis_warmup_steps, 1), 0.0), 1.0)
        ramp_t = p.new_tensor(float(ramp))

        ppos = p.clamp_min(0.0)
        tpos = t.clamp_min(0.0)
        support = self._support_mask(tpos)

        reference_image = kwargs.get("reference_image", None)
        corr_ppos = None
        corr_tpos = None
        corr_support = None
        if reference_image is not None:
            ref = _ensure_nchw(_nanfinite(reference_image))
            if ref.shape != p.shape:
                raise ValueError(
                    f"reference_image must have same shape as prediction/target, got {ref.shape} vs {p.shape}"
                )
            corr_ppos = (p - ref).clamp_min(0.0)
            corr_tpos = (t - ref).clamp_min(0.0)
            corr_support = self._support_mask(corr_tpos)

        shell_rel = p.new_tensor(0.0)
        shell_flux = p.new_tensor(0.0)
        ultracore_rel = p.new_tensor(0.0)
        core_peak = p.new_tensor(0.0)
        core_edge = p.new_tensor(0.0)
        topk_rel = p.new_tensor(0.0)
        topk_flux = p.new_tensor(0.0)
        topk_context = p.new_tensor(0.0)
        ar_shape = p.new_tensor(0.0)

        shell_union = torch.zeros_like(tpos)
        thresholds = []
        need_shells = any(x > 0.0 for x in (self.w_bright, self.w_flux, self.w_core_peak, self.w_ar_shape))
        if need_shells:
            shells, thresholds = self._build_shells(tpos, support, self.bright_fracs)
            for m in shells:
                shell_union = torch.maximum(shell_union, m)
            if self.w_bright > 0.0:
                shell_rel = self._bright_shell_relative_loss(p, t, tpos, shells)
            if self.w_flux > 0.0:
                shell_flux = self._shell_flux_loss(ppos, tpos, shells)

        if self.w_ultracore > 0.0:
            ultracore_mask = self._top_frac_mask(tpos, support, self.ultracore_frac)
            ultracore_rel = self._ultracore_relative_loss(p, t, tpos, ultracore_mask)

        if self.w_core_peak > 0.0:
            if not thresholds:
                _, thresholds = self._build_shells(tpos, support, self.bright_fracs)
            core_peak = self._core_peak_loss(ppos, tpos, support, thresholds)

        if self.w_core_edge > 0.0:
            core_edge_mask = self._top_frac_mask(tpos, support, self.core_edge_frac)
            core_edge = self._core_edge_loss(ppos, tpos, core_edge_mask)

        if any(x > 0.0 for x in (self.w_topk_rel, self.w_topk_flux, self.w_topk_context)):
            topk_work_ppos = ppos
            topk_work_tpos = tpos
            topk_work_support = support
            if (
                corr_ppos is not None
                and corr_tpos is not None
                and corr_support is not None
                and bool(torch.any(corr_support > 0.0).item())
                and float(corr_tpos.max().item()) > 0.0
            ):
                topk_work_ppos = corr_ppos
                topk_work_tpos = corr_tpos
                topk_work_support = corr_support

            topk_hard_mask = self._topk_mask(topk_work_tpos, topk_work_support, self.topk_pixels)
            topk_taper_mask = self._tapered_mask(topk_hard_mask, topk_work_support, sigma_px=self.topk_taper_sigma_px)
            if self.w_topk_rel > 0.0:
                topk_rel = self._topk_relative_loss(topk_work_ppos, topk_work_tpos, topk_work_tpos, topk_taper_mask)
            if self.w_topk_flux > 0.0:
                topk_flux = self._topk_flux_loss(topk_work_ppos, topk_work_tpos, topk_hard_mask)
            if self.w_topk_context > 0.0:
                topk_context = self._topk_context_loss(topk_work_ppos, topk_work_tpos, topk_hard_mask, topk_taper_mask)

        if self.w_ar_shape > 0.0:
            if shell_union.count_nonzero() == 0:
                shape_mask = self._shape_mask(tpos, support, support)
            else:
                shape_mask = self._shape_mask(tpos, support, shell_union)
            ar_shape = self._active_region_shape_loss(ppos, tpos, shape_mask)

        base = _weighted_mean(self._charbonnier(p - t), support) if self.w_base > 0.0 else p.new_tensor(0.0)
        positivity = F.relu(-p).mean() if self.w_pos > 0.0 else p.new_tensor(0.0)

        vis_wnrmse = p.new_tensor(0.0)
        vis_corr = p.new_tensor(0.0)
        vis_hp_wnrmse = p.new_tensor(0.0)
        vis_hp_corr = p.new_tensor(0.0)
        vis_frac_valid = p.new_tensor(0.0)
        vis_frac_tapered = p.new_tensor(0.0)
        uv_axis_max = p.new_tensor(0.0)
        uv_diag_max = p.new_tensor(0.0)
        uv_cell = p.new_tensor(0.0)
        uv_used_max_frac = p.new_tensor(0.0)

        need_vis = (
            uv is not None
            and ramp_t.item() > 0.0
            and any(x > 0.0 for x in (self.w_vis_wnrmse, self.w_vis_corr, self.w_vis_hp, self.w_vis_hp_corr))
        )
        if need_vis:
            (
                vis_wnrmse,
                vis_corr,
                vis_hp_wnrmse,
                vis_hp_corr,
                vis_info,
            ) = self._fft_visibility_terms(
                p,
                t,
                uv=uv,
                visibility_weights=visibility_weights,
                measured_vis=measured_vis,
                compute_corr=(self.w_vis_corr > 0.0 or self.w_vis_hp_corr > 0.0),
                compute_long=(self.w_vis_hp > 0.0 or self.w_vis_hp_corr > 0.0),
            )
            vis_frac_valid = vis_info["vis_frac_valid"]
            vis_frac_tapered = vis_info["vis_frac_tapered"]
            uv_axis_max = vis_info["uv_axis_max"]
            uv_diag_max = vis_info["uv_diag_max"]
            uv_cell = vis_info["uv_cell"]
            uv_used_max_frac = vis_info["uv_used_max_frac"]

        total = (
            self.w_base * base
            + self.w_bright * shell_rel
            + self.w_flux * shell_flux
            + self.w_ultracore * ultracore_rel
            + self.w_core_peak * core_peak
            + self.w_core_edge * core_edge
            + self.w_topk_rel * topk_rel
            + self.w_topk_flux * topk_flux
            + self.w_topk_context * topk_context
            + self.w_ar_shape * ar_shape
            + (self.w_vis_wnrmse * ramp_t) * vis_wnrmse
            + (self.w_vis_corr * ramp_t) * vis_corr
            + (self.w_vis_hp * ramp_t) * vis_hp_wnrmse
            + (self.w_vis_hp_corr * ramp_t) * vis_hp_corr
            + self.w_pos * positivity
        )

        losses = {
            "total": total,
            "base": base,
            "bright_rel": shell_rel,
            "bright_flux": shell_flux,
            "ultracore_rel": ultracore_rel,
            "core_peak": core_peak,
            "core_edge": core_edge,
            "topk_rel": topk_rel,
            "topk_flux": topk_flux,
            "topk_context": topk_context,
            "ar_shape": ar_shape,
            "ar_blur": ar_shape,
            "vis_wnrmse": vis_wnrmse,
            "vis_corr": vis_corr,
            "vis_hp_wnrmse": vis_hp_wnrmse,
            "vis_hp_corr": vis_hp_corr,
            "positivity": positivity,
            "vis_ramp": ramp_t,
            "vis_frac_valid": vis_frac_valid,
            "vis_frac_tapered": vis_frac_tapered,
            "uv_axis_max_lambda": uv_axis_max,
            "uv_diag_max_lambda": uv_diag_max,
            "uv_cell_lambda": uv_cell,
            "uv_used_max_frac": uv_used_max_frac,
        }
        return total, losses

    # ------------------------------------------------------------------
    # image-domain terms
    # ------------------------------------------------------------------
    def _support_mask(self, tpos: torch.Tensor) -> torch.Tensor:
        tmax = _per_sample_max(tpos, 1e-6)
        thr = self.support_eps_frac * tmax
        return (tpos >= thr).float()

    def _compute_thresholds(self, tpos: torch.Tensor, fracs: Sequence[float], support: torch.Tensor) -> List[torch.Tensor]:
        B = tpos.shape[0]
        thresholds: List[torch.Tensor] = []
        flat_all = tpos.flatten(2)[:, 0, :]
        flat_sup = support.flatten(2)[:, 0, :]

        for frac in fracs:
            q = max(0.0, min(1.0, 1.0 - float(frac)))
            thr_vals = []
            for b in range(B):
                vals = flat_all[b][flat_sup[b] > 0.5]
                if vals.numel() < 16:
                    vals = flat_all[b]
                thr_vals.append(torch.quantile(vals, q=q))
            thresholds.append(torch.stack(thr_vals, dim=0).view(B, 1, 1, 1))
        return thresholds

    def _soft_shell_mask(
        self,
        tpos: torch.Tensor,
        low_thr: torch.Tensor,
        high_thr: Optional[torch.Tensor],
        support: torch.Tensor,
    ) -> torch.Tensor:
        band = self.shell_soft_frac * _per_sample_max(tpos, 1e-6)
        low_gate = torch.sigmoid((tpos - low_thr) / band)
        if high_thr is None:
            mask = low_gate
        else:
            high_gate = torch.sigmoid((high_thr - tpos) / band)
            mask = low_gate * high_gate
        return mask * support

    def _build_shells(self, tpos: torch.Tensor, support: torch.Tensor, fracs: Sequence[float]):
        thresholds = self._compute_thresholds(tpos, fracs, support)
        shells = []
        prev_thr = None
        for thr in thresholds:
            shells.append(self._soft_shell_mask(tpos, thr, prev_thr, support))
            prev_thr = thr
        return shells, thresholds

    def _top_frac_mask(self, tpos: torch.Tensor, support: torch.Tensor, frac: float) -> torch.Tensor:
        thr = self._compute_thresholds(tpos, [frac], support)[0]
        return self._soft_shell_mask(tpos, thr, None, support)

    def _topk_mask(self, tpos: torch.Tensor, support: torch.Tensor, topk_pixels: int) -> torch.Tensor:
        B, _, H, W = tpos.shape
        flat_t = tpos[:, 0].reshape(B, -1)
        flat_support = (support[:, 0].reshape(B, -1) > 0.5)
        mask = torch.zeros_like(flat_t)
        topk_pixels = max(int(topk_pixels), 1)

        for b in range(B):
            vals = flat_t[b]
            if vals.numel() == 0 or float(vals.max().item()) <= 0.0:
                continue
            valid_idx = torch.nonzero(flat_support[b], as_tuple=False).squeeze(1)
            if valid_idx.numel() == 0:
                valid_idx = torch.arange(vals.numel(), device=vals.device)
            use_k = min(topk_pixels, int(valid_idx.numel()))
            top_local = torch.topk(vals[valid_idx], k=use_k, sorted=False).indices
            top_idx = valid_idx[top_local]
            mask[b].scatter_(0, top_idx, 1.0)

        return mask.view(B, 1, H, W) * support

    def _tapered_mask(self, hard_mask: torch.Tensor, support: torch.Tensor, sigma_px: float) -> torch.Tensor:
        if sigma_px <= 0.0:
            return hard_mask * support
        ker = self._gaussian2d_kernel(float(sigma_px)).to(device=hard_mask.device, dtype=hard_mask.dtype)
        pad = ker.shape[-1] // 2
        blurred = F.conv2d(hard_mask, ker, padding=pad)
        maxv = blurred.flatten(2).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        tapered = (blurred / maxv).clamp(0.0, 1.0)
        return torch.maximum(hard_mask, tapered) * support

    def _bright_shell_relative_loss(
        self,
        p: torch.Tensor,
        t: torch.Tensor,
        tpos: torch.Tensor,
        shells: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        eps = 1e-6
        tmax = _per_sample_max(tpos, eps)
        denom = tpos + self.tau_img * tmax + eps
        focal = ((tpos / tmax).clamp_min(eps)) ** self.focal_gamma

        total = p.new_tensor(0.0)
        norm = 0.0
        for i, (mask, alpha) in enumerate(zip(shells, self.bright_weights)):
            under_mult = self.under_weight * (1.15 if i < 2 else 1.0)
            over_mult = self.over_weight

            under = F.relu(t - p) / denom
            over = F.relu(p - t) / denom
            err = under_mult * self._charbonnier(under) + over_mult * self._charbonnier(over)

            total = total + float(alpha) * _weighted_mean(err, mask * focal)
            norm += float(alpha)

        return total / max(norm, 1e-8)

    def _ultracore_relative_loss(
        self,
        p: torch.Tensor,
        t: torch.Tensor,
        tpos: torch.Tensor,
        ultracore_mask: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        tmax = _per_sample_max(tpos, eps)
        denom = tpos + self.tau_img * tmax + eps

        under = F.relu(t - p) / denom
        over = F.relu(p - t) / denom
        err = (1.6 * self.under_weight) * self._charbonnier(under) + (0.75 * self.over_weight) * self._charbonnier(over)
        focal = ((tpos / tmax).clamp_min(eps)) ** max(self.focal_gamma, 1.0)
        return _weighted_mean(err, ultracore_mask * focal)

    def _topk_relative_loss(
        self,
        p: torch.Tensor,
        t: torch.Tensor,
        tpos: torch.Tensor,
        tapered_mask: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        tmax = _per_sample_max(tpos, eps)
        denom = tpos + 0.5 * self.tau_img * tmax + eps
        under = F.relu(t - p) / denom
        over = F.relu(p - t) / denom
        focal = ((tpos / tmax).clamp_min(eps)) ** max(self.focal_gamma + 0.5, 1.5)
        err = self.topk_under_weight * self._charbonnier(under) + self.topk_over_weight * self._charbonnier(over)
        return _weighted_mean(err, tapered_mask * focal)

    def _shell_flux_loss(self, ppos: torch.Tensor, tpos: torch.Tensor, shells: Sequence[torch.Tensor]) -> torch.Tensor:
        eps = 1e-6
        total = ppos.new_tensor(0.0)
        norm = 0.0
        for i, (mask, alpha) in enumerate(zip(shells, self.bright_weights)):
            pf = (ppos * mask).sum(dim=(-2, -1), keepdim=True) + eps
            tf = (tpos * mask).sum(dim=(-2, -1), keepdim=True) + eps

            under_mult = 1.8 if i < 2 else 1.3
            over_mult = 1.0

            under = F.relu(tf - pf) / tf
            over = F.relu(pf - tf) / tf
            total = total + float(alpha) * (under_mult * under.mean() + over_mult * over.mean())
            norm += float(alpha)

        return total / max(norm, 1e-8)

    def _topk_flux_loss(self, ppos: torch.Tensor, tpos: torch.Tensor, hard_mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        pf = (ppos * hard_mask).sum(dim=(-2, -1), keepdim=True) + eps
        tf = (tpos * hard_mask).sum(dim=(-2, -1), keepdim=True) + eps
        under = F.relu(tf - pf) / tf
        over = F.relu(pf - tf) / tf
        return ((1.15 * self.topk_under_weight) * under + (0.85 * self.topk_over_weight) * over).mean()

    def _core_peak_loss(
        self,
        ppos: torch.Tensor,
        tpos: torch.Tensor,
        support: torch.Tensor,
        thresholds: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        eps = 1e-6
        use_thresholds = thresholds[: min(2, len(thresholds))]
        if len(use_thresholds) == 0:
            use_thresholds = self._compute_thresholds(tpos, [0.01], support)

        total = ppos.new_tensor(0.0)
        for thr in use_thresholds:
            mask = self._soft_shell_mask(tpos, thr, None, support)
            p_peak = self._masked_soft_peak(ppos, mask)
            t_peak = self._masked_soft_peak(tpos, mask)
            under = F.relu(t_peak - p_peak) / t_peak.clamp_min(eps)
            over = F.relu(p_peak - t_peak) / t_peak.clamp_min(eps)
            total = total + (2.0 * under + 0.8 * over).mean()
        return total / max(len(use_thresholds), 1)

    def _core_edge_loss(self, ppos: torch.Tensor, tpos: torch.Tensor, core_mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        if len(self.blur_sigmas_px) > 0:
            k = getattr(self, "blur_kernel_0")
            pad = k.shape[-1] // 2
            p_work = F.conv2d(ppos, k, padding=pad)
            t_work = F.conv2d(tpos, k, padding=pad)
        else:
            p_work = ppos
            t_work = tpos

        pf = (p_work * core_mask).sum(dim=(-2, -1), keepdim=True) + eps
        tf = (t_work * core_mask).sum(dim=(-2, -1), keepdim=True) + eps
        pn = (p_work * core_mask) / pf
        tn = (t_work * core_mask) / tf
        return self._masked_edge_loss(pn, tn, core_mask)

    def _topk_context_loss(
        self,
        ppos: torch.Tensor,
        tpos: torch.Tensor,
        hard_mask: torch.Tensor,
        tapered_mask: torch.Tensor,
    ) -> torch.Tensor:
        halo_mask = (tapered_mask - hard_mask).clamp_min(0.0)
        if float(halo_mask.sum().item()) <= 0.0:
            return ppos.new_tensor(0.0)

        if len(self.blur_sigmas_px) > 0:
            k = getattr(self, "blur_kernel_0")
            pad = k.shape[-1] // 2
            p_work = F.conv2d(ppos, k, padding=pad)
            t_work = F.conv2d(tpos, k, padding=pad)
        else:
            p_work = ppos
            t_work = tpos

        eps = 1e-6
        denom = t_work + 0.75 * self.tau_img * _per_sample_max(t_work, eps) + eps
        halo_rel = _weighted_mean(self._charbonnier((p_work - t_work) / denom), halo_mask)
        edge = self._masked_edge_loss(p_work, t_work, tapered_mask)
        return 0.65 * halo_rel + 0.35 * edge

    def _shape_mask(self, tpos: torch.Tensor, support: torch.Tensor, shell_union: torch.Tensor) -> torch.Tensor:
        if self.shape_frac is not None:
            shape_mask = self._top_frac_mask(tpos, support, self.shape_frac)
            return torch.maximum(shape_mask, shell_union)
        return shell_union

    def _active_region_shape_loss(self, ppos: torch.Tensor, tpos: torch.Tensor, shape_mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        if len(self.blur_sigmas_px) > 0:
            k = getattr(self, "blur_kernel_0")
            pad = k.shape[-1] // 2
            p_work = F.conv2d(ppos, k, padding=pad)
            t_work = F.conv2d(tpos, k, padding=pad)
        else:
            p_work = ppos
            t_work = tpos

        pf = (p_work * shape_mask).sum(dim=(-2, -1), keepdim=True) + eps
        tf = (t_work * shape_mask).sum(dim=(-2, -1), keepdim=True) + eps
        pn = (p_work * shape_mask) / pf
        tn = (t_work * shape_mask) / tf

        corr = self._masked_pearson_loss(pn, tn, shape_mask)
        moms = self._masked_moment_loss(pn, tn, shape_mask)
        edge = self._masked_edge_loss(pn, tn, shape_mask)
        return 0.50 * corr + 0.20 * moms + 0.30 * edge

    def _masked_edge_loss(self, p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        gx_p = F.conv2d(p, self.sobel_x, padding=1)
        gy_p = F.conv2d(p, self.sobel_y, padding=1)
        gx_t = F.conv2d(t, self.sobel_x, padding=1)
        gy_t = F.conv2d(t, self.sobel_y, padding=1)
        gm_p = torch.sqrt(gx_p.square() + gy_p.square() + 1e-8)
        gm_t = torch.sqrt(gx_t.square() + gy_t.square() + 1e-8)
        return _weighted_mean(self._charbonnier(gm_p - gm_t), mask)

    def _masked_soft_peak(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        B = x.shape[0]
        vals = (x * mask).reshape(B, -1)
        logits = torch.where(mask.reshape(B, -1) > 0, vals, vals.new_full(vals.shape, -1e9))
        scale = vals.detach().abs().amax(dim=-1, keepdim=True).clamp_min(eps)
        weights = torch.softmax(self.softpeak_beta * logits / scale, dim=-1)
        return (weights * vals).sum(dim=-1)

    def _masked_pearson_loss(self, p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        B = p.shape[0]
        w = mask.reshape(B, -1)
        px = p.reshape(B, -1)
        tx = t.reshape(B, -1)

        wsum = w.sum(dim=-1, keepdim=True).clamp_min(eps)
        mu_p = (w * px).sum(dim=-1, keepdim=True) / wsum
        mu_t = (w * tx).sum(dim=-1, keepdim=True) / wsum

        dp = px - mu_p
        dt = tx - mu_t

        num = (w * dp * dt).sum(dim=-1)
        den = torch.sqrt((w * dp.square()).sum(dim=-1) * (w * dt.square()).sum(dim=-1)).clamp_min(eps)
        rho = num / den
        return (1.0 - rho).mean()

    def _masked_moment_loss(self, p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        _, _, H, W = p.shape
        yy = torch.linspace(-1.0, 1.0, H, device=p.device, dtype=p.dtype).view(1, 1, H, 1)
        xx = torch.linspace(-1.0, 1.0, W, device=p.device, dtype=p.dtype).view(1, 1, 1, W)

        def moments(xw: torch.Tensor):
            z = xw.sum(dim=(-2, -1), keepdim=True).clamp_min(eps)
            cx = (xw * xx).sum(dim=(-2, -1), keepdim=True) / z
            cy = (xw * yy).sum(dim=(-2, -1), keepdim=True) / z
            dx = xx - cx
            dy = yy - cy
            mxx = (xw * dx.square()).sum(dim=(-2, -1), keepdim=True) / z
            myy = (xw * dy.square()).sum(dim=(-2, -1), keepdim=True) / z
            mxy = (xw * dx * dy).sum(dim=(-2, -1), keepdim=True) / z
            return cx, cy, mxx, myy, mxy

        pw = (p.clamp_min(0.0) * mask)
        tw = (t.clamp_min(0.0) * mask)
        pcx, pcy, pmxx, pmyy, pmxy = moments(pw)
        tcx, tcy, tmxx, tmyy, tmxy = moments(tw)

        loss = (
            (pcx - tcx).abs()
            + (pcy - tcy).abs()
            + (pmxx - tmxx).abs()
            + (pmyy - tmyy).abs()
            + 0.5 * (pmxy - tmxy).abs()
        )
        return loss.mean()

    # ------------------------------------------------------------------
    # visibility-domain terms
    # ------------------------------------------------------------------
    def _fft_visibility_terms(
        self,
        p: torch.Tensor,
        t: torch.Tensor,
        *,
        uv: torch.Tensor,
        visibility_weights: Optional[torch.Tensor] = None,
        measured_vis: Optional[torch.Tensor] = None,
        compute_corr: bool = False,
        compute_long: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        uv_batched = _prepare_uv(uv, batch_size=p.shape[0], device=p.device, dtype=p.dtype)

        pred_vis, uv_valid, support_frac, uv_info = self._sample_fft_at_uv(p, uv_batched)
        if measured_vis is not None:
            ref_vis = _prepare_complex_vis(measured_vis, batch_size=p.shape[0], device=p.device)
        else:
            ref_vis, _, _, _ = self._sample_fft_at_uv(t, uv_batched)

        if visibility_weights is None:
            w = torch.ones(pred_vis.shape, dtype=p.real.dtype, device=p.device)
        else:
            w = _prepare_weights(
                visibility_weights,
                batch_size=p.shape[0],
                num_vis=pred_vis.shape[-1],
                device=p.device,
                dtype=p.real.dtype,
            )

        edge_taper = self._uv_edge_taper(support_frac)
        w_eff = w * edge_taper

        vis_wnrmse, vis_corr = self._weighted_vis_metrics(
            pred_vis,
            ref_vis,
            w_eff,
            uv_valid,
            compute_corr=compute_corr,
        )

        if compute_long:
            long_gain = self.vis_long_floor + support_frac.pow(self.vis_long_power)
            w_long = w_eff * long_gain
            vis_hp_wnrmse, vis_hp_corr = self._weighted_vis_metrics(
                pred_vis,
                ref_vis,
                w_long,
                uv_valid,
                compute_corr=compute_corr,
            )
        else:
            vis_hp_wnrmse = p.new_tensor(0.0)
            vis_hp_corr = p.new_tensor(0.0)

        vis_info = {
            "vis_frac_valid": uv_valid.float().mean(),
            "vis_frac_tapered": ((edge_taper < 0.999) & uv_valid).float().mean(),
            "uv_axis_max": uv_info["uv_axis_max"],
            "uv_diag_max": uv_info["uv_diag_max"],
            "uv_cell": uv_info["uv_cell"],
            "uv_used_max_frac": torch.where(uv_valid, support_frac, torch.zeros_like(support_frac)).amax(dim=-1).mean(),
        }
        return vis_wnrmse, vis_corr, vis_hp_wnrmse, vis_hp_corr, vis_info

    def _weighted_vis_metrics(
        self,
        pred_vis: torch.Tensor,
        ref_vis: torch.Tensor,
        w: torch.Tensor,
        valid_mask: torch.Tensor,
        compute_corr: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eps = 1e-18
        valid = (
            valid_mask
            & torch.isfinite(pred_vis.real)
            & torch.isfinite(pred_vis.imag)
            & torch.isfinite(ref_vis.real)
            & torch.isfinite(ref_vis.imag)
            & torch.isfinite(w)
            & (w > 0)
        )

        w = torch.where(valid, w, torch.zeros_like(w))
        w = w / w.mean(dim=-1, keepdim=True).clamp_min(eps)

        resid2 = (pred_vis.real - ref_vis.real) ** 2 + (pred_vis.imag - ref_vis.imag) ** 2
        ref_pow = ref_vis.real ** 2 + ref_vis.imag ** 2

        num = (w * resid2).sum(dim=-1)
        den = (w * ref_pow).sum(dim=-1)
        active = den > eps
        vis_wnrmse_per = torch.sqrt(num / den.clamp_min(eps))
        vis_wnrmse = vis_wnrmse_per[active].mean() if torch.any(active) else pred_vis.real.new_tensor(0.0)

        if compute_corr:
            corr_num = torch.abs((w * pred_vis * torch.conj(ref_vis)).sum(dim=-1))
            corr_den = torch.sqrt(
                (w * (pred_vis.abs() ** 2)).sum(dim=-1) * (w * (ref_vis.abs() ** 2)).sum(dim=-1)
            ).clamp_min(eps)
            corr_active = corr_den > eps
            rho_w = corr_num / corr_den
            vis_corr = (1.0 - rho_w[corr_active]).mean() if torch.any(corr_active) else pred_vis.real.new_tensor(0.0)
        else:
            vis_corr = pred_vis.real.new_tensor(0.0)

        return vis_wnrmse, vis_corr

    def _sample_fft_at_uv(
        self,
        img: torch.Tensor,
        uv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        img2 = img[:, 0]
        fft_grid = self._fft_image(img2)

        B, Hf, Wf = fft_grid.shape
        u = uv[:, 0, :]
        v = uv[:, 1, :]
        u, v, uv_input_is_rad = self._uv_to_lambda(u, v)

        u_lim = img2.new_tensor(self.uv_cap_margin * ((float(Wf) - 1.0) / (2.0 * float(Wf) * self.pixel_rad)))
        v_lim = img2.new_tensor(self.uv_cap_margin * ((float(Hf) - 1.0) / (2.0 * float(Hf) * self.pixel_rad)))
        uv_cell = img2.new_tensor(1.0 / (float(Wf) * self.pixel_rad))
        uv_diag = torch.sqrt(u_lim * u_lim + v_lim * v_lim)

        ufrac = u.abs() / u_lim.clamp_min(1e-12)
        vfrac = v.abs() / v_lim.clamp_min(1e-12)
        support_frac = torch.maximum(ufrac, vfrac)
        valid = support_frac <= 1.0

        if self.strict_radial_uv_cap:
            r = torch.sqrt(u.square() + v.square())
            r_cap = torch.minimum(u_lim, v_lim)
            rfrac = r / r_cap.clamp_min(1e-12)
            support_frac = torch.maximum(support_frac, rfrac)
            valid = valid & (rfrac <= 1.0)

        fx = u * self.pixel_rad * float(Wf)
        fy = v * self.pixel_rad * float(Hf)
        ix_f = fx + (float(Wf) / 2.0)
        iy_f = -fy + (float(Hf) / 2.0)

        grid_valid = (ix_f >= 0.0) & (ix_f <= float(Wf - 1)) & (iy_f >= 0.0) & (iy_f <= float(Hf - 1))
        valid = valid & grid_valid

        x_norm = (2.0 * ix_f / max(float(Wf - 1), 1.0)) - 1.0
        y_norm = (2.0 * iy_f / max(float(Hf - 1), 1.0)) - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1).view(B, 1, -1, 2)

        real = F.grid_sample(
            fft_grid.real.unsqueeze(1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1).squeeze(1)
        imag = F.grid_sample(
            fft_grid.imag.unsqueeze(1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1).squeeze(1)

        samples = torch.complex(real, imag)
        info = {
            "uv_axis_max": u_lim,
            "uv_diag_max": uv_diag,
            "uv_cell": uv_cell,
            "uv_input_is_rad": uv_input_is_rad,
        }
        return samples, valid, support_frac.clamp(0.0, 1.0), info

    def _uv_edge_taper(self, support_frac: torch.Tensor) -> torch.Tensor:
        if self.uv_edge_taper_start >= 1.0:
            return torch.ones_like(support_frac)
        s = ((support_frac - self.uv_edge_taper_start) / max(1.0 - self.uv_edge_taper_start, 1e-6)).clamp(0.0, 1.0)
        taper = (1.0 - s).pow(self.uv_edge_taper_power)
        return taper

    def _uv_to_lambda(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Normalize UV coordinates to wavelength units (lambda).

        Training mats produced by src/data_generation.py store uv in radians/pixel,
        while this visibility sampler computes support and FFT indexing in lambda.
        """
        uv_unit = self.uv_unit
        if uv_unit in ("lambda", "lambdas", "wavelength", "wavelengths"):
            return u, v, u.new_tensor(0.0)

        lambda_per_rad = 1.0 / (2.0 * math.pi * self.pixel_rad)

        if uv_unit in ("rad", "radian", "radians", "rad_per_pixel", "radians_per_pixel"):
            return u * lambda_per_rad, v * lambda_per_rad, u.new_tensor(1.0)

        if uv_unit != "auto":
            raise ValueError(
                f"Unsupported uv_unit={self.uv_unit!r}; "
                "expected one of {'auto','lambda','rad'}."
            )

        max_abs = torch.maximum(u.abs().amax(), v.abs().amax())
        if not torch.isfinite(max_abs):
            return u, v, u.new_tensor(0.0)

        # Heuristic:
        # - radians/pixel coords are typically O(pi) to O(10)
        # - lambda coords are typically O(1e3-1e5) for this setup
        use_rad = bool((max_abs <= self.uv_auto_rad_threshold).item())
        if use_rad:
            return u * lambda_per_rad, v * lambda_per_rad, u.new_tensor(1.0)
        return u, v, u.new_tensor(0.0)

    def _fft_image(self, img: torch.Tensor) -> torch.Tensor:
        if self.fft_oversample <= 1:
            work = img
        else:
            B, H, W = img.shape
            Hf = int(H * self.fft_oversample)
            Wf = int(W * self.fft_oversample)
            work = torch.zeros((B, Hf, Wf), dtype=img.dtype, device=img.device)
            y0 = (Hf - H) // 2
            x0 = (Wf - W) // 2
            work[:, y0:y0 + H, x0:x0 + W] = img

        return torch.fft.fftshift(
            torch.fft.fft2(torch.fft.ifftshift(work, dim=(-2, -1)), dim=(-2, -1)),
            dim=(-2, -1),
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _charbonnier(self, x: torch.Tensor) -> torch.Tensor:
        e = self.charbonnier_eps
        return torch.sqrt(x * x + e * e) - e

    @staticmethod
    def _gaussian2d_kernel(sigma: float) -> torch.Tensor:
        radius = max(1, int(round(3.0 * sigma)))
        k = 2 * radius + 1
        ax = torch.arange(k, dtype=torch.float32) - radius
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        ker = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        ker = ker / ker.sum().clamp_min(1e-8)
        return ker.view(1, 1, k, k)


# ----------------------------------------------------------------------
# utility functions
# ----------------------------------------------------------------------
def _ensure_nchw(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 3:
        return x.unsqueeze(1)
    return x


def _nanfinite(x: torch.Tensor, val: float = 0.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=val, posinf=val, neginf=val)


def _per_sample_max(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x.flatten(2).amax(dim=-1, keepdim=True).unsqueeze(-1) + eps


def _weighted_mean(x: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
    if w is None:
        return x.mean()
    while w.ndim < x.ndim:
        w = w.unsqueeze(1)
    return (x * w).sum() / w.sum().clamp_min(1e-8)


def _prepare_uv(uv: torch.Tensor, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    uv = torch.as_tensor(uv, device=device, dtype=dtype)

    if uv.ndim == 2:
        if uv.shape[0] == 2:
            uv = uv.unsqueeze(0).expand(batch_size, -1, -1)
        elif uv.shape[1] == 2:
            uv = uv.t().unsqueeze(0).expand(batch_size, -1, -1)
        else:
            raise ValueError(f"uv with ndim=2 must have shape (2,M) or (M,2), got {tuple(uv.shape)}")
    elif uv.ndim == 3:
        if uv.shape[1] == 2:
            pass
        elif uv.shape[2] == 2:
            uv = uv.transpose(1, 2)
        else:
            raise ValueError(f"uv with ndim=3 must have shape (B,2,M) or (B,M,2), got {tuple(uv.shape)}")
    else:
        raise ValueError(f"uv must have ndim 2 or 3, got {uv.ndim}")

    if uv.shape[0] == 1 and batch_size > 1:
        uv = uv.expand(batch_size, -1, -1)
    if uv.shape[0] != batch_size:
        raise ValueError(f"uv batch {uv.shape[0]} does not match image batch {batch_size}")
    return uv.contiguous()


def _prepare_weights(
    w: torch.Tensor,
    batch_size: int,
    num_vis: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    w = torch.as_tensor(w, device=device)
    if torch.is_complex(w):
        w = torch.abs(w)
    w = w.to(dtype=dtype)
    w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

    if w.ndim == 4:
        if w.shape[1] == 1 and w.shape[2] == 1:
            w = w[:, 0, 0, :]
        else:
            raise ValueError(
                "visibility_weights with ndim=4 must have shape (B,1,1,M); "
                f"got {tuple(w.shape)}"
            )
    elif w.ndim == 3:
        if w.shape[1] == 1:
            w = w[:, 0, :]
        elif w.shape[2] == 1:
            w = w[:, :, 0]
        else:
            raise ValueError(
                "visibility_weights with ndim=3 must have a singleton axis, e.g. "
                f"(B,1,M) or (B,M,1); got {tuple(w.shape)}"
            )

    if w.ndim == 1:
        w = w.unsqueeze(0).expand(batch_size, -1)
    elif w.ndim == 2:
        if w.shape[0] == 1 and batch_size > 1:
            w = w.expand(batch_size, -1)
    else:
        raise ValueError(
            "visibility_weights must be 1D/2D after normalization; "
            f"got ndim={w.ndim}, shape={tuple(w.shape)}"
        )

    if w.shape[0] != batch_size:
        raise ValueError(f"weights batch {w.shape[0]} does not match image batch {batch_size}")
    if w.shape[1] != num_vis:
        raise ValueError(f"weights num_vis {w.shape[1]} does not match sampled vis {num_vis}")
    return w.contiguous()


def _prepare_complex_vis(vis: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    vis = torch.as_tensor(vis, device=device)

    if torch.is_complex(vis):
        out = vis
    else:
        if vis.ndim == 2 and vis.shape[0] == 2:
            out = torch.complex(vis[0], vis[1]).unsqueeze(0)
        elif vis.ndim == 2 and vis.shape[1] == 2:
            out = torch.complex(vis[:, 0], vis[:, 1]).unsqueeze(0)
        elif vis.ndim == 3 and vis.shape[1] == 2:
            out = torch.complex(vis[:, 0, :], vis[:, 1, :])
        elif vis.ndim == 3 and vis.shape[2] == 2:
            out = torch.complex(vis[:, :, 0], vis[:, :, 1])
        else:
            raise ValueError(
                "measured_vis must be complex or have a real/imag axis of size 2; "
                f"got shape {tuple(vis.shape)}"
            )

    if out.ndim == 1:
        out = out.unsqueeze(0)
    if out.shape[0] == 1 and batch_size > 1:
        out = out.expand(batch_size, -1)
    if out.shape[0] != batch_size:
        raise ValueError(f"measured_vis batch {out.shape[0]} does not match image batch {batch_size}")
    return out.contiguous()
