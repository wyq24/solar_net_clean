import numpy as np
import torch
from lib.operator import logger

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def to_log_ori(im, a=1000.0):
    """Logarithmic mapping of the image of interest according to the formula:
    rlog(x) = x_max * log(a * (x / x_max) + 1) / log(a),
    where a is the dynamic range.

    Parameters
    ----------
    im : torch.Tensor or np.ndarray
        Image of interest, of shape (B, C, H, W) for torch.Tensor or (H, W) for np.ndarray.
    a : int, optional
        _description_, by default 1000.0

    Returns
    -------
    _type_
        _description_
    """
    if 'Tensor' in str(type(im)):
        if 'tensor' not in str(type(a)):
            a_tensor = torch.tensor([a]).to(im.device)  # Convert 'a' to a tensor
        else:
            a_tensor = a.to(im.device)
        im_cur = torch.clamp(im, min=0)
        im_max = torch.amax(im_cur, dim=(-1, -2), keepdim=True)
        return im_max * torch.log10(a_tensor * (im_cur / im_max) + 1.) / torch.log10(a_tensor)
    else:
        im_cur = np.clip(im, 0, None)
        im_max = im_cur.max()
        return im_max * np.log10(a * (im_cur / im_max) + 1.) / np.log10(a)

def to_tensor(data):
    """
    Convert numpy array to PyTorch tensor. For complex arrays, the real and imaginary parts
    are stacked along the last dimension.

    Args:
        data (np.array): Input numpy array

    Returns:
        torch.Tensor: PyTorch version of data
    """
    if np.iscomplexobj(data):
        data = np.stack((data.real, data.imag), axis=-1)
    #return torch.tensor(data, dtype=torch.float32)
    return torch.from_numpy(data)

# def normalize_ori(data, mean, eps=0.):
#     if type(data) != type(mean):
#         if 'numpy' in str(type(data)) and 'torch' in str(type(mean)):
#             mean = mean.numpy(force=True)
#         # elif 'numpy' in str(type(data)) and 'cupy' in str(type(mean)):
#         #     mean = mean.get()
#         elif 'torch' in str(type(data)) and 'numpy' in str(type(mean)):
#             mean = torch.from_numpy(mean)
#         # elif 'torch' in str(type(data)) and 'cupy' in str(type(mean)):
#         #     mean = torch.from_numpy(mean.get())
#         # elif 'cupy' in str(type(data)) and 'numpy' in str(type(mean)):
#         #     import cupy as cp
#         #     mean = cp.asarray(mean)
#         # elif 'cupy' in str(type(data)) and 'torch' in str(type(mean)):
#         #     import cupy as cp
#         #     mean = cp.asnumpy(mean)
#     return data.to('cpu')  / (mean.to('cpu') + eps)
#
# def normalize(data, mean, eps=0.):
#     # 如果 data 是 Torch Tensor，就在同一设备/同一 dtype 上做
#     if torch.is_tensor(data):
#         # 把 mean 转成 Tensor（如果还不是）并搬到 data.device、匹配 dtype
#         if not torch.is_tensor(mean):
#             mean = torch.tensor(mean, device=data.device, dtype=data.dtype)
#         else:
#             mean = mean.to(device=data.device, dtype=data.dtype)
#         # 同理 eps：把它也变成 Tensor
#         eps_t = torch.tensor(eps, device=data.device, dtype=data.dtype)
#         return data / (mean + eps_t)
#
#     # 否则当作 NumPy 数组，在 CPU 上算就行
#     else:
#         # 如果 mean 还是 Tensor，就转回 NumPy
#         if torch.is_tensor(mean):
#             mean = mean.detach().cpu().numpy()
#         return data / (mean + eps)
#
# def normalize_instance(data, eps=0.):
#     if 'numpy' in str(type(data)):
#         mean = np.mean(data)
#     # elif 'cupy' in str(type(data)):
#     #     import cupy as cp
#     #     mean = cp.mean(data)
#     elif 'torch' in str(type(data)):
#         mean = data.mean(dim=(-1, -2), keepdim=True)
#         # WWW Calculate mean but don't keep dimensions to avoid extra dimensions
#         #mean = data.mean()
#         # WWW If we need to keep the mean as a tensor with a specific shape
#         # WWW for broadcasting, reshape it here
#         #mean = mean.view(1, 1, 1, 1)
#     return normalize(data, mean, eps), mean


# =========================
# Robust normalization utils
# =========================

# Default strategy tuned for your use case (dirty has ± sidelobes; target is ≥0)
_DEFAULT_NORM_METHOD = "p99.5_abs"   # robust, always positive
_DEFAULT_Q = 99.5                   # percentile for abs(x)
_DEFAULT_EPS_FLOOR_F32 = 1e-6       # realistic floor for float32
_DEFAULT_EPS_FLOOR_F64 = 1e-12      # realistic floor for float64


def _eps_floor_for(x, eps: float) -> float:
    """
    Interpret eps as a *floor* for scale, not as an ultra-tiny add-on.
    Your current eps=1e-110 is effectively no protection; this fixes that.
    """
    try:
        eps = float(eps)
    except Exception:
        eps = 0.0

    if torch.is_tensor(x):
        # torch dtype handling
        dt = x.dtype
        floor = _DEFAULT_EPS_FLOOR_F64 if dt in (torch.float64, torch.complex128) else _DEFAULT_EPS_FLOOR_F32
    else:
        # numpy dtype handling
        dt = getattr(x, "dtype", None)
        floor = _DEFAULT_EPS_FLOOR_F64 if dt == np.float64 else _DEFAULT_EPS_FLOOR_F32

    return max(eps, floor)


def _as_bool_mask(mask, like, spatial_hw):
    """
    Convert mask to boolean and reshape it to a 1D spatial mask (N = H*W),
    where spatial dims match the last two dims of `like`.
    Accepts mask shapes like (H,W), (1,H,W), (B,1,H,W), (B,C,H,W), etc.
    """
    if mask is None:
        return None

    H, W = spatial_hw

    if torch.is_tensor(like):
        m = mask if torch.is_tensor(mask) else torch.as_tensor(mask, device=like.device)
        # treat positive as True
        if m.dtype != torch.bool:
            m = m > 0
        # reduce to last 2 dims if it has extra prefix dims
        if m.dim() >= 2:
            m = m.reshape(-1)[-H * W:] if (m.shape[-2], m.shape[-1]) == (H, W) else m[..., :H, :W].reshape(-1)
        else:
            # already 1D; ensure length N
            m = m.reshape(-1)
            if m.numel() != H * W:
                return None
        # ensure non-empty
        if m.numel() != H * W:
            return None
        return m
    else:
        m = np.asarray(mask)
        m = (m > 0) if (m.dtype != np.bool_) else m
        if m.ndim >= 2:
            if m.shape[-2:] != (H, W):
                m = m[..., :H, :W]
            m = m.reshape(-1)
        else:
            m = m.reshape(-1)
            if m.size != H * W:
                return None
        if m.size != H * W:
            return None
        return m


def _robust_scale_torch(x: torch.Tensor, method: str, q: float, mask=None, eps_floor: float = 1e-6):
    """
    Compute a positive, broadcastable scale for x with shape (..., H, W).
    Returns scale with shape (..., 1, 1).
    """
    assert x.dim() >= 2, "Expected tensor with at least 2 dims (H,W) at the end."
    H, W = x.shape[-2], x.shape[-1]
    x_flat = x.reshape(*x.shape[:-2], -1)  # (..., N)

    m = _as_bool_mask(mask, like=x, spatial_hw=(H, W))
    if m is not None:
        # Apply same spatial mask for every prefix entry
        # x_flat[..., m] => (..., M)
        if m.any():
            x_use = x_flat[..., m]
        else:
            x_use = x_flat
    else:
        x_use = x_flat

    # Always base robust scale on abs for interferometric dirty maps (signed data)
    ax = x_use.abs()

    if method in ("p99.5_abs", "percentile_abs", "quantile_abs"):
        qq = (q / 100.0)
        # torch.quantile expects float
        ax = ax.to(dtype=torch.float32) if ax.dtype not in (torch.float16, torch.float32, torch.float64) else ax
        s = torch.quantile(ax, qq, dim=-1, keepdim=True)  # (..., 1)
    elif method in ("rms", "rms_abs"):
        s = torch.sqrt(torch.mean(ax * ax, dim=-1, keepdim=True))
    elif method in ("std",):
        s = torch.std(x_use, dim=-1, keepdim=True).abs()
    elif method in ("mean_abs",):
        s = torch.mean(ax, dim=-1, keepdim=True)
    else:
        # safe default
        qq = (_DEFAULT_Q / 100.0)
        s = torch.quantile(ax, qq, dim=-1, keepdim=True)

    # reshape to (...,1,1) for broadcasting
    s = s.reshape(*x.shape[:-2], 1, 1)
    s = torch.clamp(s, min=eps_floor)
    return s


def _robust_scale_numpy(x: np.ndarray, method: str, q: float, mask=None, eps_floor: float = 1e-6):
    """
    Compute positive scalar scale for numpy array. (Your pipeline mostly uses torch here,
    but this keeps the function consistent.)
    """
    x = np.asarray(x)
    H, W = x.shape[-2], x.shape[-1]
    x_flat = x.reshape(-1)

    m = _as_bool_mask(mask, like=x, spatial_hw=(H, W))
    if m is not None and m.any():
        x_use = x_flat[m]
        if x_use.size == 0:
            x_use = x_flat
    else:
        x_use = x_flat

    ax = np.abs(x_use)

    if method in ("p99.5_abs", "percentile_abs", "quantile_abs"):
        s = np.nanpercentile(ax, q)
    elif method in ("rms", "rms_abs"):
        s = np.sqrt(np.nanmean(ax * ax))
    elif method in ("std",):
        s = np.abs(np.nanstd(x_use))
    elif method in ("mean_abs",):
        s = np.nanmean(ax)
    else:
        s = np.nanpercentile(ax, _DEFAULT_Q)

    if not np.isfinite(s) or s < eps_floor:
        s = eps_floor
    return s


# =========================
# Log mapping (optional safe)
# =========================
def to_log(im, a=1000.0, signed: bool = False, eps: float = 1e-12):
    """
    Backward compatible:
      - signed=False keeps your original behavior (clip negatives to 0).
      - signed=True applies a signed log compression: sign(x)*log10(1 + a*|x|/xmax)/log10(a).
    """
    if torch.is_tensor(im):
        if signed:
            x = im
            ax = x.abs()
            xmax = torch.clamp(ax.amax(), min=torch.tensor(eps, device=x.device, dtype=x.dtype))
            y = torch.log10(1.0 + a * (ax / xmax)) / np.log10(a)
            return torch.sign(x) * (xmax * y)
        else:
            im_cur = torch.clamp(im, min=0.0)
            im_max = torch.clamp(im_cur.max(), min=torch.tensor(eps, device=im.device, dtype=im.dtype))
            return im_max * torch.log10(a * (im_cur / im_max) + 1.0) / np.log10(a)
    else:
        im = np.asarray(im)
        if signed:
            ax = np.abs(im)
            xmax = max(np.nanmax(ax), eps)
            y = np.log10(1.0 + a * (ax / xmax)) / np.log10(a)
            return np.sign(im) * (xmax * y)
        else:
            im_cur = np.clip(im, 0, None)
            im_max = max(np.nanmax(im_cur), eps)
            return im_max * np.log10(a * (im_cur / im_max) + 1.0) / np.log10(a)


# =========================
# Normalization (core)
# =========================
def normalize(data, mean, eps=0.0):
    """
    Divide data by provided scale (kept name `mean` for backward compatibility).
    Handles torch/numpy conversion and device/dtype alignment.
    """
    if torch.is_tensor(data):
        if not torch.is_tensor(mean):
            mean = torch.as_tensor(mean, device=data.device, dtype=data.dtype)
        else:
            mean = mean.to(device=data.device, dtype=data.dtype)
        # eps as tensor for dtype/device safety
        eps_t = torch.as_tensor(float(eps), device=data.device, dtype=data.dtype)
        return data / (mean + eps_t)

    # numpy path
    if torch.is_tensor(mean):
        mean = mean.detach().cpu().numpy()
    return np.asarray(data) / (np.asarray(mean) + float(eps))


def normalize_instance(data, eps=0.0, method: str = _DEFAULT_NORM_METHOD, q: float = _DEFAULT_Q, mask=None):
    """
    Compute per-instance scale (robust, positive) and return:
      (data / scale, scale)

    Backward compatible signature + output:
      - still returns (normalized, mean_like)
      - but the returned second value is a SCALE (positive), not a signed mean.

    method options:
      - "p99.5_abs" (default), "percentile_abs"/"quantile_abs"
      - "rms", "std", "mean_abs"
    mask:
      - optional spatial mask (e.g., solar disk). Values >0 treated as True.
    """
    eps_floor = _eps_floor_for(data, eps)

    if torch.is_tensor(data):
        scale = _robust_scale_torch(data, method=method, q=q, mask=mask, eps_floor=eps_floor)
        # Here eps is effectively not needed because scale is clamped,
        # but keep it for compatibility if you pass eps in normalize().
        return normalize(data, scale, eps=0.0), scale

    # numpy
    scale = _robust_scale_numpy(data, method=method, q=q, mask=mask, eps_floor=eps_floor)
    return normalize(data, scale, eps=0.0), scale


def normalize_ori(data, mean, eps=0.0):
    """
    Legacy wrapper retained for compatibility.
    Unlike the old version, this does NOT force CPU and does not use .numpy(force=True).
    """
    return normalize(data, mean, eps=eps), mean


class DataTransform_N1:
    """
    Data Transformer for training U-Net models.
    """

    def __init__(self):
        pass

    def __call__(self, target, dirty, PSF, fname, slice, a_expo, uv=None, nWimag=None, barea=None):
        dirty = to_tensor(dirty.astype(np.float32))
        target = to_tensor(target.astype(np.float32))
        dirty = dirty.squeeze()
        target = target.squeeze()

        if dirty.dim() == 2: dirty = dirty.unsqueeze(0)
        if target.dim() == 2: target = target.unsqueeze(0)

        dirty_n, mean = normalize_instance(dirty, eps=1e-110)
        target_n = normalize(target, mean, eps=1e-110)
        a_expo = torch.tensor(np.array([a_expo]).astype(np.float32))


        if type(PSF) is not float:
           PSF = to_tensor(PSF.astype(np.float32))
        #logger.debug(f"In Transformer PSF shape: {PSF.shape, type(PSF)}")
        sample = [
            dirty, dirty_n, target, target_n, PSF,
            fname, slice, mean, a_expo               # ---- 0~8 保持不变
        ]
        # if uv is not None:
        #     if not isinstance(uv, torch.Tensor):
        #         uv = torch.tensor(uv, dtype=torch.float32)
        #     else:
        #         uv = uv.clone().detach().contiguous()
        # sample.append(uv)
        #
        # if nWimag is not None:
        #     if not isinstance(nWimag, torch.Tensor):
        #         nWimag = torch.tensor(nWimag, dtype=torch.float32)
        #     else:
        #         nWimag = nWimag.clone().detach().contiguous()
        # sample.append(nWimag)
        if uv is not None:
            sample.append(uv)     # 9
        if nWimag is not None:
            sample.append(nWimag)
        if barea is not None:
            sample.append(barea)



        return sample
        #return dirty, dirty_n, target, target_n, PSF, fname, slice, mean, a_expo, uv, nWimag

class DataTransform_Ni:
    """
    Data Transformer for training U-Net models.
    """

    def __init__(self):
        pass

    def __call__(self, target, res, rec, PSF, fname, slice, a_expo, uv=None, nWimag=None, barea=None):
        rec = to_tensor(rec.astype(np.float32))
        res = to_tensor(res.astype(np.float32))
        target = to_tensor(target.astype(np.float32))
        # WWW=======================================================
        # ---------- 2. squeeze 掉多余维度 ----------
        #   → 保证形状是 (1,H,W)，否则网络与 loss 维度不一致
        for t in (rec, res, target):
            t.squeeze_()                  # 去掉所有 size==1 的维度
            if t.dim() == 2:              # 若只剩 (H,W)，补回单通道
                t.unsqueeze_(0)           # -> (1,H,W)

        # ---------- 3. 归一化 ----------
        rec_n,   mean = normalize_instance(rec, eps=1e-110)
        target_n      = normalize(target, mean, eps=1e-110)
        res_n         = normalize(res, mean, eps=1e-110)
        a_expo = torch.tensor(np.array([a_expo]).astype(np.float32))

        if type(PSF) is not float:
           PSF = to_tensor(PSF.astype(np.float32))
        # logger.debug(f"In Transformer PSF shape: {PSF.shape, type(PSF)}")
        sample = [res, res_n, target, target_n, rec, rec_n, PSF, fname, slice, mean, a_expo]
        if uv is not None:
            sample.append(uv)     # 9
        if nWimag is not None:
            sample.append(nWimag)
        if barea is not None:
            sample.append(barea)

        # logger.debug("在 DataTransform_N1.__call__ 的末尾添加")
        # for idx, item in enumerate(sample):
        #     if isinstance(item, torch.Tensor):
        #         #try:
        #             # 尝试调整大小，看是否会报错
        #         test = item.clone()
        #         test.resize_(1)
        #         #except RuntimeError as e:
        #         #logger.debug(f"Item {idx} is not resizable: {e}")
        #         logger.debug(f"{idx} Type: {type(item)}, Shape: {item.shape}")
        #         logger.debug(f"{idx} Is contiguous: {item.is_contiguous()}")
        #         logger.debug(f"{idx} Storage offset: {item.storage_offset()}")
        return sample
        #return res, res_n, target, target_n, rec, rec_n, PSF, fname, slice, mean, a_expo, uv,nWimag
