
import math
from typing import Dict, Optional, Sequence, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class BrightActiveRegionBoosterLoss(nn.Module):
    """
    Flux-safe bright active-region booster for later R3D3 iterations.

    Main idea
    ---------
    Train N3/N4+ as a *correction specialist* on top of `reference_image`.
    The loss focuses on unresolved bright emission, peak fidelity, local source
    morphology, and a mild visibility-domain correction anchor.

    Compared with the earlier aggressive booster, the peak-flux term is
    redefined to avoid singular normalization when the selected peak region has
    almost no true unresolved positive flux (a common N4 failure mode).

    Public call signature stays compatible with the existing training code.
    """

    def __init__(
        self,
        *,
        w_delta_roi: float = 1.10,
        w_delta_peak_rel: float = 1.00,
        w_delta_peak_flux: float = 0.12,
        w_peak_rel: float = 0.50,
        w_flux_roi: float = 0.25,
        w_morph: float = 0.30,
        w_peak_context: float = 0.12,
        w_outside_delta: float = 0.14,
        w_global_anchor: float = 0.04,
        w_vis_corr: float = 0.02,
        w_vis_hp: float = 0.04,
        w_vis_hp_corr: float = 0.01,
        w_pos: float = 0.01,
        roi_bright_frac: float = 0.04,
        roi_missing_frac: float = 0.008,
        roi_corr_frac: float = 0.010,
        roi_under_frac: float = 0.008,
        roi_residual_frac: float = 0.005,
        topk_pixels: int = 12,
        roi_taper_sigma_px: float = 2.4,
        peak_taper_sigma_px: float = 1.6,
        blur_sigma_px: float = 0.80,
        soft_mask_frac: float = 0.005,
        tau_img: float = 0.006,
        tau_delta: float = 0.0035,
        delta_under_weight: float = 3.0,
        delta_over_weight: float = 0.9,
        peak_under_weight: float = 3.5,
        peak_over_weight: float = 0.75,
        flux_under_weight: float = 1.8,
        flux_over_weight: float = 0.8,
        delta_peak_flux_floor_frac: float = 0.25,
        delta_peak_flux_active_frac: float = 0.15,
        delta_peak_flux_max_rel: float = 8.0,
        support_eps_frac: float = 1e-4,
        charbonnier_eps: float = 8e-4,
        pixel_arcsec: float = 4.80132,
        fft_oversample: int = 2,
        vis_long_power: float = 2.0,
        vis_long_floor: float = 0.15,
        uv_cap_margin: float = 0.98,
        uv_edge_taper_start: float = 0.88,
        uv_edge_taper_power: float = 2.5,
        strict_radial_uv_cap: bool = False,
        uv_unit: str = "auto",
        uv_auto_rad_threshold: float = 128.0,
        **kwargs,
    ):
        super().__init__()
        if int(topk_pixels) < 1:
            raise ValueError("topk_pixels must be >= 1")
        if float(roi_taper_sigma_px) < 0 or float(peak_taper_sigma_px) < 0 or float(blur_sigma_px) < 0:
            raise ValueError("sigmas must be >= 0")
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

        self.w_delta_roi = float(w_delta_roi)
        self.w_delta_peak_rel = float(w_delta_peak_rel)
        self.w_delta_peak_flux = float(w_delta_peak_flux)
        self.w_peak_rel = float(w_peak_rel)
        self.w_flux_roi = float(w_flux_roi)
        self.w_morph = float(w_morph)
        self.w_peak_context = float(w_peak_context)
        self.w_outside_delta = float(w_outside_delta)
        self.w_global_anchor = float(w_global_anchor)
        self.w_vis_corr = float(w_vis_corr)
        self.w_vis_hp = float(w_vis_hp)
        self.w_vis_hp_corr = float(w_vis_hp_corr)
        self.w_pos = float(w_pos)

        self.roi_bright_frac = float(roi_bright_frac)
        self.roi_missing_frac = float(roi_missing_frac)
        self.roi_corr_frac = float(roi_corr_frac)
        self.roi_under_frac = float(roi_under_frac)
        self.roi_residual_frac = float(roi_residual_frac)
        self.topk_pixels = int(topk_pixels)
        self.roi_taper_sigma_px = float(roi_taper_sigma_px)
        self.peak_taper_sigma_px = float(peak_taper_sigma_px)
        self.blur_sigma_px = float(blur_sigma_px)
        self.soft_mask_frac = float(soft_mask_frac)

        self.tau_img = float(tau_img)
        self.tau_delta = float(tau_delta)
        self.delta_under_weight = float(delta_under_weight)
        self.delta_over_weight = float(delta_over_weight)
        self.peak_under_weight = float(peak_under_weight)
        self.peak_over_weight = float(peak_over_weight)
        self.flux_under_weight = float(flux_under_weight)
        self.flux_over_weight = float(flux_over_weight)
        self.delta_peak_flux_floor_frac = float(delta_peak_flux_floor_frac)
        self.delta_peak_flux_active_frac = float(delta_peak_flux_active_frac)
        self.delta_peak_flux_max_rel = float(delta_peak_flux_max_rel)
        self.support_eps_frac = float(support_eps_frac)
        self.charbonnier_eps = float(charbonnier_eps)

        self.pixel_arcsec = float(pixel_arcsec)
        self.pixel_rad = float(pixel_arcsec) * math.pi / (180.0 * 3600.0)
        self.fft_oversample = int(fft_oversample)
        self.vis_long_power = float(vis_long_power)
        self.vis_long_floor = float(vis_long_floor)
        self.uv_cap_margin = float(uv_cap_margin)
        self.uv_edge_taper_start = float(uv_edge_taper_start)
        self.uv_edge_taper_power = float(uv_edge_taper_power)
        self.strict_radial_uv_cap = bool(strict_radial_uv_cap)
        self.uv_unit = str(uv_unit).strip().lower()
        self.uv_auto_rad_threshold = float(uv_auto_rad_threshold)

        self.register_buffer(
            "sobel_x",
            torch.tensor(
                [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
                dtype=torch.float32,
            ).unsqueeze(0),
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor(
                [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
                dtype=torch.float32,
            ).unsqueeze(0),
        )
        self.register_buffer("roi_blur_kernel", self._gaussian2d_kernel(max(self.roi_taper_sigma_px, 1e-3)))
        self.register_buffer("peak_blur_kernel", self._gaussian2d_kernel(max(self.peak_taper_sigma_px, 1e-3)))
        self.register_buffer("shape_blur_kernel", self._gaussian2d_kernel(max(self.blur_sigma_px, 1e-3)))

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
            raise ValueError(f"Expected single-channel image tensors shaped (B,1,H,W), got {p.shape}")

        ref = kwargs.get("reference_image", None)
        if ref is None:
            ref = torch.zeros_like(p)
        else:
            ref = _ensure_nchw(_nanfinite(ref))
            if ref.shape != p.shape:
                raise ValueError(f"reference_image must have same shape as prediction/target, got {ref.shape} vs {p.shape}")

        residual_image = kwargs.get("residual_image", None)
        if residual_image is not None:
            residual_image = _ensure_nchw(_nanfinite(residual_image))
            if residual_image.shape != p.shape:
                raise ValueError(
                    f"residual_image must have same shape as prediction/target, got {residual_image.shape} vs {p.shape}"
                )

        ppos = p.clamp_min(0.0)
        tpos = t.clamp_min(0.0)
        refpos = ref.clamp_min(0.0)
        missing_true = (tpos - refpos).clamp_min(0.0)
        missing_pred = (ppos - refpos).clamp_min(0.0)

        support = self._support_mask(tpos)
        tmax = _per_sample_max(tpos, 1e-6)

        delta_pred = p - ref
        delta_true = t - ref
        delta_abs = delta_true.abs()
        delta_scale = delta_abs + self.tau_delta * tmax + 1e-6

        roi_hard, roi_soft, peak_hard, peak_soft, roi_seed = self._build_booster_masks(
            tpos=tpos,
            refpos=refpos,
            delta_abs=delta_abs,
            support=support,
            residual_image=residual_image,
        )

        # 1) Signed correction loss in the ROI.
        delta_err = delta_pred - delta_true
        under_needed = (delta_true * (delta_true - delta_pred)) > 0
        delta_under = torch.where(under_needed, delta_err.abs() / delta_scale, torch.zeros_like(delta_err))
        delta_over = torch.where(~under_needed, delta_err.abs() / delta_scale, torch.zeros_like(delta_err))
        delta_focus = 1.0 + 2.5 * (delta_abs / _per_sample_max(delta_abs, 1e-6)) + 1.5 * peak_soft
        delta_roi = _weighted_mean(
            self.delta_under_weight * self._charbonnier(delta_under)
            + self.delta_over_weight * self._charbonnier(delta_over),
            roi_soft * delta_focus,
        )

        # 2) Stronger correction pressure on unresolved peak pixels.
        delta_peak_rel = _weighted_mean(
            (1.15 * self.delta_under_weight) * self._charbonnier(delta_under)
            + (0.85 * self.delta_over_weight) * self._charbonnier(delta_over),
            peak_soft * (1.0 + 2.0 * (delta_abs / _per_sample_max(delta_abs, 1e-6))),
        )

        # 3) Peak missing-flux fidelity on the additive correction.
        # Use a *missing-true-biased* peak mask and a sample-adaptive floor.
        # This prevents singular ratios when N4+ selects a bright residual/edge
        # pixel whose true unresolved positive flux is ~0.
        flux_peak_hard = self._topk_mask(missing_true, torch.maximum(roi_hard, support), self.topk_pixels)
        if float(flux_peak_hard.sum().item()) <= 0.0:
            flux_peak_hard = peak_hard
        flux_peak_soft = self._tapered_mask(flux_peak_hard, self.peak_blur_kernel)
        flux_peak_soft = torch.maximum(flux_peak_soft, flux_peak_hard)

        peak_area = flux_peak_soft.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        roi_area = roi_soft.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)

        peak_true_mean = (missing_true * flux_peak_soft).sum(dim=(-2, -1), keepdim=True) / peak_area
        peak_pred_mean = (missing_pred * flux_peak_soft).sum(dim=(-2, -1), keepdim=True) / peak_area
        roi_true_mean = (missing_true * roi_soft).sum(dim=(-2, -1), keepdim=True) / roi_area

        flux_floor = self.delta_peak_flux_floor_frac * roi_true_mean + self.tau_delta * tmax
        flux_scale = peak_true_mean + flux_floor + 1e-6

        flux_under = F.relu(peak_true_mean - peak_pred_mean) / flux_scale
        flux_over = F.relu(peak_pred_mean - peak_true_mean) / flux_scale
        flux_rel = self.flux_under_weight * flux_under + 0.8 * self.flux_over_weight * flux_over

        active_flux = peak_true_mean > (self.delta_peak_flux_active_frac * flux_floor)
        flux_rel = torch.where(active_flux, flux_rel, torch.zeros_like(flux_rel))
        flux_rel = flux_rel.clamp_max(self.delta_peak_flux_max_rel)
        delta_peak_flux = self._charbonnier(flux_rel).mean()

        # 4) Final-image peak fidelity on the unresolved peaks.
        denom = tpos + self.tau_img * tmax + 1e-6
        peak_under = F.relu(t - p) / denom
        peak_over = F.relu(p - t) / denom
        peak_rel = _weighted_mean(
            self.peak_under_weight * self._charbonnier(peak_under)
            + self.peak_over_weight * self._charbonnier(peak_over),
            peak_soft,
        )

        # 5) ROI-integrated flux fidelity on the final image.
        pf = (ppos * roi_hard).sum(dim=(-2, -1), keepdim=True) + 1e-6
        tf = (tpos * roi_hard).sum(dim=(-2, -1), keepdim=True) + 1e-6
        flux_roi = (
            self.flux_under_weight * F.relu(tf - pf) / tf
            + self.flux_over_weight * F.relu(pf - tf) / tf
        ).mean()

        # 6) Morphology of the missing bright correction.
        morph_pred = missing_pred if float(missing_true.max().item()) > 0.0 else ppos
        morph_true = missing_true if float(missing_true.max().item()) > 0.0 else tpos
        morph = self._morphology_loss(morph_pred, morph_true, roi_soft)

        # 7) Local context around unresolved peaks, using the additive component.
        peak_context = self._peak_context_loss(missing_pred, missing_true, peak_hard, peak_soft)

        # 8) Keep the booster local.
        outside = (1.0 - roi_soft).clamp(0.0, 1.0)
        outside_scale = _per_sample_max(delta_abs, 1e-6) + self.tau_delta * tmax + 1e-6
        outside_delta = _weighted_mean(
            self._charbonnier(delta_pred / outside_scale),
            outside,
        )

        # 9) Small global anchor so the stage does not completely ignore the whole image.
        global_anchor = _weighted_mean(
            self._charbonnier((p - t) / denom),
            support,
        )

        # 10) Mild visibility-domain correction anchor.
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
            and any(x > 0.0 for x in (self.w_vis_corr, self.w_vis_hp, self.w_vis_hp_corr))
        )
        if need_vis:
            vis_wnrmse, vis_corr, vis_hp_wnrmse, vis_hp_corr, vis_info = self._fft_visibility_terms(
                delta_pred,
                delta_true,
                uv=uv,
                visibility_weights=visibility_weights,
                compute_corr=(self.w_vis_corr > 0.0 or self.w_vis_hp_corr > 0.0),
                compute_long=(self.w_vis_hp > 0.0 or self.w_vis_hp_corr > 0.0),
            )
            vis_frac_valid = vis_info["vis_frac_valid"]
            vis_frac_tapered = vis_info["vis_frac_tapered"]
            uv_axis_max = vis_info["uv_axis_max"]
            uv_diag_max = vis_info["uv_diag_max"]
            uv_cell = vis_info["uv_cell"]
            uv_used_max_frac = vis_info["uv_used_max_frac"]

        positivity = F.relu(-p).mean()

        total = (
            self.w_delta_roi * delta_roi
            + self.w_delta_peak_rel * delta_peak_rel
            + self.w_delta_peak_flux * delta_peak_flux
            + self.w_peak_rel * peak_rel
            + self.w_flux_roi * flux_roi
            + self.w_morph * morph
            + self.w_peak_context * peak_context
            + self.w_outside_delta * outside_delta
            + self.w_global_anchor * global_anchor
            + self.w_vis_corr * vis_corr
            + self.w_vis_hp * vis_hp_wnrmse
            + self.w_vis_hp_corr * vis_hp_corr
            + self.w_pos * positivity
        )

        booster_score = 1.0 / (1.0 + total.detach())

        losses = {
            "total": total,
            "delta_roi": delta_roi,
            "delta_peak_rel": delta_peak_rel,
            "delta_peak_flux": delta_peak_flux,
            "peak_rel": peak_rel,
            "flux_roi": flux_roi,
            "morph": morph,
            "peak_context": peak_context,
            "outside_delta": outside_delta,
            "global_anchor": global_anchor,
            "positivity": positivity,
            "roi_mean": roi_soft.mean(),
            "peak_mean": peak_soft.mean(),
            "roi_seed_mean": roi_seed.mean(),
            "booster_score": booster_score,
            "delta_peak_flux_scale": flux_scale.mean(),
            "delta_peak_flux_active_frac": active_flux.float().mean(),
            "delta_peak_flux_peak_true_mean": peak_true_mean.mean(),
            "delta_peak_flux_peak_pred_mean": peak_pred_mean.mean(),
            "vis_wnrmse": vis_wnrmse,
            "vis_corr": vis_corr,
            "vis_hp_wnrmse": vis_hp_wnrmse,
            "vis_hp_corr": vis_hp_corr,
            "vis_ramp": total.new_tensor(1.0),
            "vis_frac_valid": vis_frac_valid,
            "vis_frac_tapered": vis_frac_tapered,
            "uv_axis_max_lambda": uv_axis_max,
            "uv_diag_max_lambda": uv_diag_max,
            "uv_cell_lambda": uv_cell,
            "uv_used_max_frac": uv_used_max_frac,
        }
        return total, losses

    # ------------------------------------------------------------------
    # masks / regions
    # ------------------------------------------------------------------
    def _support_mask(self, tpos: torch.Tensor) -> torch.Tensor:
        tmax = _per_sample_max(tpos, 1e-6)
        thr = self.support_eps_frac * tmax
        return (tpos >= thr).float()

    def _compute_thresholds(self, x: torch.Tensor, fracs: Sequence[float], support: torch.Tensor) -> List[torch.Tensor]:
        B = x.shape[0]
        flat_all = x.flatten(2)[:, 0, :]
        flat_sup = support.flatten(2)[:, 0, :]
        thresholds: List[torch.Tensor] = []
        for frac in fracs:
            q = max(0.0, min(1.0, 1.0 - float(frac)))
            vals_out = []
            for b in range(B):
                vals = flat_all[b][flat_sup[b] > 0.5]
                if vals.numel() < 16:
                    vals = flat_all[b]
                vals_out.append(torch.quantile(vals, q=q))
            thresholds.append(torch.stack(vals_out, dim=0).view(B, 1, 1, 1))
        return thresholds

    def _soft_top_frac_mask(self, x: torch.Tensor, support: torch.Tensor, frac: float) -> torch.Tensor:
        if float(x.detach().abs().max().item()) <= 0.0:
            return torch.zeros_like(x)
        thr = self._compute_thresholds(x, [frac], support)[0]
        band = self.soft_mask_frac * _per_sample_max(x.abs(), 1e-6)
        mask = torch.sigmoid((x - thr) / band)
        return mask * support

    def _topk_mask(self, x: torch.Tensor, support: torch.Tensor, topk_pixels: int) -> torch.Tensor:
        B, _, H, W = x.shape
        flat_x = x[:, 0].reshape(B, -1)
        flat_support = (support[:, 0].reshape(B, -1) > 0.5)
        mask = torch.zeros_like(flat_x)
        for b in range(B):
            vals = flat_x[b]
            if vals.numel() == 0 or float(vals.max().item()) <= 0.0:
                continue
            valid_idx = torch.nonzero(flat_support[b], as_tuple=False).squeeze(1)
            if valid_idx.numel() == 0:
                valid_idx = torch.arange(vals.numel(), device=vals.device)
            use_k = min(int(topk_pixels), int(valid_idx.numel()))
            top_local = torch.topk(vals[valid_idx], k=use_k, sorted=False).indices
            top_idx = valid_idx[top_local]
            mask[b].scatter_(0, top_idx, 1.0)
        return mask.view(B, 1, H, W)

    def _tapered_mask(self, hard_mask: torch.Tensor, sigma_kernel: torch.Tensor) -> torch.Tensor:
        if float(hard_mask.sum().item()) <= 0.0:
            return hard_mask
        ker = sigma_kernel.to(device=hard_mask.device, dtype=hard_mask.dtype)
        pad = ker.shape[-1] // 2
        blurred = F.conv2d(hard_mask, ker, padding=pad)
        maxv = blurred.flatten(2).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        blurred = (blurred / maxv).clamp(0.0, 1.0)
        return torch.maximum(hard_mask, blurred)

    def _build_booster_masks(
        self,
        *,
        tpos: torch.Tensor,
        refpos: torch.Tensor,
        delta_abs: torch.Tensor,
        support: torch.Tensor,
        residual_image: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bright = self._soft_top_frac_mask(tpos, support, self.roi_bright_frac)

        missing = (tpos - refpos).clamp_min(0.0)
        missing_support = torch.maximum(
            support,
            (missing >= self.support_eps_frac * _per_sample_max(missing, 1e-6)).float(),
        )
        missing_mask = self._soft_top_frac_mask(missing, missing_support, self.roi_missing_frac)

        delta_support = torch.maximum(
            support,
            (delta_abs >= self.support_eps_frac * _per_sample_max(delta_abs, 1e-6)).float(),
        )
        corr = self._soft_top_frac_mask(delta_abs, delta_support, self.roi_corr_frac)

        under = self._soft_top_frac_mask(missing, missing_support, self.roi_under_frac)

        seed = torch.maximum(torch.maximum(missing_mask, 0.85 * corr), 0.35 * bright)

        if residual_image is not None and float(residual_image.detach().abs().max().item()) > 0.0:
            resmag = residual_image.abs()
            res_support = (resmag >= self.support_eps_frac * _per_sample_max(resmag, 1e-6)).float()
            res_mask = self._soft_top_frac_mask(resmag, res_support, self.roi_residual_frac)
            seed = torch.maximum(seed, 0.35 * res_mask)
        else:
            resmag = torch.zeros_like(tpos)

        seed = torch.maximum(seed, 0.40 * under).clamp(0.0, 1.0)
        roi_soft = self._tapered_mask((seed > 0.30).float(), self.roi_blur_kernel)
        roi_soft = torch.maximum(roi_soft, seed)
        roi_hard = (roi_soft > 0.22).float()

        peak_source = torch.maximum(missing, delta_abs)
        if residual_image is not None:
            peak_source = torch.maximum(peak_source, 0.5 * resmag)
        peak_hard = self._topk_mask(peak_source, torch.maximum(roi_hard, support), self.topk_pixels)
        peak_soft = self._tapered_mask(peak_hard, self.peak_blur_kernel)
        peak_soft = torch.maximum(peak_soft, peak_hard)

        return roi_hard, roi_soft, peak_hard, peak_soft, seed

    # ------------------------------------------------------------------
    # morphology / context
    # ------------------------------------------------------------------
    def _morphology_loss(self, ppos: torch.Tensor, tpos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ker = self.shape_blur_kernel.to(device=ppos.device, dtype=ppos.dtype)
        pad = ker.shape[-1] // 2
        p_work = F.conv2d(ppos, ker, padding=pad)
        t_work = F.conv2d(tpos, ker, padding=pad)

        pf = (p_work * mask).sum(dim=(-2, -1), keepdim=True) + eps
        tf = (t_work * mask).sum(dim=(-2, -1), keepdim=True) + eps
        pn = (p_work * mask) / pf
        tn = (t_work * mask) / tf

        corr = self._masked_pearson_loss(pn, tn, mask)
        moms = self._masked_moment_loss(pn, tn, mask)
        edge = self._masked_edge_loss(pn, tn, mask)
        return 0.50 * corr + 0.20 * moms + 0.30 * edge

    def _peak_context_loss(
        self,
        ppos: torch.Tensor,
        tpos: torch.Tensor,
        hard_mask: torch.Tensor,
        soft_mask: torch.Tensor,
    ) -> torch.Tensor:
        halo = (soft_mask - hard_mask).clamp_min(0.0)
        if float(halo.sum().item()) <= 0.0:
            return ppos.new_tensor(0.0)
        # When the true missing correction is almost zero, this term should not
        # become singular; other terms already penalize spurious additive flux.
        if float(tpos.detach().max().item()) <= 0.0:
            return ppos.new_tensor(0.0)
        scale_true = _per_sample_max(tpos, 1e-6)
        scale_pred = _per_sample_max(ppos, 1e-6)
        scale = torch.maximum(scale_true, 0.25 * scale_pred)
        denom = tpos + 0.5 * self.tau_img * scale + 1e-6
        rel = _weighted_mean(self._charbonnier((ppos - tpos) / denom), halo)
        edge = self._masked_edge_loss(ppos / (scale + 1e-6), tpos / (scale + 1e-6), soft_mask)
        return 0.75 * rel + 0.25 * edge

    def _masked_edge_loss(self, p: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        gx_p = F.conv2d(p, self.sobel_x, padding=1)
        gy_p = F.conv2d(p, self.sobel_y, padding=1)
        gx_t = F.conv2d(t, self.sobel_x, padding=1)
        gy_t = F.conv2d(t, self.sobel_y, padding=1)
        gm_p = torch.sqrt(gx_p.square() + gy_p.square() + 1e-8)
        gm_t = torch.sqrt(gx_t.square() + gy_t.square() + 1e-8)
        return _weighted_mean(self._charbonnier(gm_p - gm_t), mask)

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

        pw = p.clamp_min(0.0) * mask
        tw = t.clamp_min(0.0) * mask
        pcx, pcy, pmxx, pmyy, pmxy = moments(pw)
        tcx, tcy, tmxx, tmyy, tmxy = moments(tw)

        return (
            (pcx - tcx).abs()
            + (pcy - tcy).abs()
            + (pmxx - tmxx).abs()
            + (pmyy - tmyy).abs()
            + 0.5 * (pmxy - tmxy).abs()
        ).mean()

    # ------------------------------------------------------------------
    # visibility-domain correction anchor
    # ------------------------------------------------------------------
    def _fft_visibility_terms(
        self,
        p: torch.Tensor,
        t: torch.Tensor,
        *,
        uv: torch.Tensor,
        visibility_weights: Optional[torch.Tensor] = None,
        compute_corr: bool = False,
        compute_long: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        uv_batched = _prepare_uv(uv, batch_size=p.shape[0], device=p.device, dtype=p.dtype)

        pred_vis, uv_valid, support_frac, uv_info = self._sample_fft_at_uv(p, uv_batched)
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
        uv_unit = self.uv_unit
        if uv_unit in ("lambda", "lambdas", "wavelength", "wavelengths"):
            return u, v, u.new_tensor(0.0)

        lambda_per_rad = 1.0 / (2.0 * math.pi * self.pixel_rad)

        if uv_unit in ("rad", "radian", "radians", "rad_per_pixel", "radians_per_pixel"):
            return u * lambda_per_rad, v * lambda_per_rad, u.new_tensor(1.0)

        if uv_unit != "auto":
            raise ValueError(
                f"Unsupported uv_unit={self.uv_unit!r}; expected one of {{'auto','lambda','rad'}}."
            )

        max_abs = torch.maximum(u.abs().amax(), v.abs().amax())
        if not torch.isfinite(max_abs):
            return u, v, u.new_tensor(0.0)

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
