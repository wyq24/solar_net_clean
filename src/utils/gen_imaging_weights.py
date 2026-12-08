import torch
import numpy as np
import math

def gen_imaging_weights_ori(u,
                        v, 
                        nW, 
                        im_size, 
                        weight_type='robust', 
                        weight_gridsize=1.2, 
                        weight_robustness=0.0):
    """
    Parameters
    ----------
    u : torch.tensor
        u coordinate of the data point in the Fourier domain in radians.
    v : torch.tensor
        v coordinate of the data points in the Fourier domain in radians.
    nW : torch.tensor
        square root of inverse of the variance.
    im_size:  tuple
        image dimension
    weight_type : str
        Type of weight: {'uniform', 'robust', 'none'}. Default is 'robust'.
    weight_gridsize : int
        Grid size for weight calculation. Default is 1.
    weight_robustness : float
        The Briggs parameter for robust weighting. Default is 0.0.

    Returns
    -------
    nWimag : torch.tensor
        weights inferred from the density of the sampling (uniform/Briggs).
    """

    nmeas = u.numel()
    N = torch.tensor([np.floor(i * weight_gridsize).astype(int) for i in im_size])
    nW2 = (nW.view(-1).to(u.device))**2
        
    if nW2.size(-1) == 1:
        nW2 = nW2 * torch.ones(nmeas, device=u.device)
    u[v < 0] = -u[v < 0]
    v[v < 0] = -v[v < 0]
    
    # Initialize gridded weights matrix with zeros
    p = torch.floor((v + torch.pi) * N[0] / 2 / torch.pi).to(torch.int64).view(-1) - 1
    q = torch.floor((u + torch.pi) * N[1] / 2 / torch.pi).to(torch.int64).view(-1) - 1
    gridded_weights = torch.zeros(torch.prod(N), dtype=torch.float64, device=u.device)
    uvInd = p * N[1] + q
    if weight_type != 'none':
        if weight_type == 'uniform':
            values = torch.ones_like(p, dtype=torch.float64)
        elif weight_type == 'briggs':
            values = nW2

    # Use scatter_add_ to update gridded_weights
    gridded_weights.scatter_add_(0, uvInd, values.to(torch.float64))

    # Apply weighting based on weighting_type
    if weight_type != 'none':
        gridded_vals = gridded_weights[uvInd]  # Gather the values

        if weight_type == 'uniform':
            nWimag = 1 / torch.sqrt(gridded_vals)
        elif weight_type == 'briggs':
            # Compute robust scale factor
            robust_scale = (torch.sum(nW2) / torch.sum(gridded_weights ** 2)) * (5 * 10 ** (-weight_robustness)) ** 2
            nWimag = 1 / torch.sqrt(1 + robust_scale * gridded_vals)    
    return nWimag.view(1, 1, -1)
def gen_imaging_weights_before_sep(u,
                        v,
                        nW,
                        im_size,
                        weight_type='robust',
                        weight_gridsize=1.2,
                        weight_robustness=0.0):
    # 1) early-exit for none
    nmeas = u.numel()
    if weight_type == 'none':
        return torch.ones(1,1,nmeas, device=u.device, dtype=u.dtype)

    # 2) grid dims
    N0 = int(math.floor(im_size[0] * weight_gridsize))
    N1 = int(math.floor(im_size[1] * weight_gridsize))

    # 3) squared weights
    nW2 = nW.view(-1)**2
    if nW2.numel() == 1:
        nW2 = nW2.expand(nmeas)

    # 4) compute cell indices, *without* touching u,v
    # p = torch.clamp(
    #       torch.floor((v.abs() + np.pi) * N0 / (2*np.pi)).to(torch.int64),
    #       0, N0-1
    #     )
    # q = torch.clamp(
    #       torch.floor((u.abs() + np.pi) * N1 / (2*np.pi)).to(torch.int64),
    #       0, N1-1
    #     )
    p = torch.clamp(torch.floor(((v + np.pi) % (2 * np.pi)) * N0 / (2 * np.pi)).to(torch.int64), 0, N0 - 1)
    q = torch.clamp(torch.floor(((u + np.pi) % (2 * np.pi)) * N1 / (2 * np.pi)).to(torch.int64), 0, N1 - 1)

    uvInd = p * N1 + q   # linear index

    # 5) accumulate
    gridded = torch.zeros(N0*N1, device=u.device, dtype=u.dtype)
    if weight_type == 'uniform':
        vals = torch.ones(nmeas, device=u.device, dtype=u.dtype)
    else:  # briggs
        vals = nW2

    gridded.scatter_add_(0, uvInd, vals)

    # 6) build per-visibility weights
    density = gridded[uvInd]
    if weight_type == 'uniform':
        nWimag = 1.0 / density.sqrt()
    else:  # briggs
        scale = (nW2.sum()/gridded.pow(2).sum()) * (5*10**(-weight_robustness))**2
        nWimag = 1.0 / (1 + scale*density).sqrt()

    #all the calculated imweights are sqrt rooted!
    nWimag *= nWimag

    return nWimag.view(1,1,-1)

def gen_imaging_weights(u,
                        v,
                        nW,
                        im_size,
                        weight_type='robust',
                        weight_gridsize=1.2,
                        weight_robustness=0.0):
    """
    Returns FULL imaging weights W_img (NOT sqrt).
    Use sqrtW_final = nW * torch.sqrt(W_img) inside the Operator for symmetric weighting.
    """
    import math, torch
    assert weight_type in {'uniform', 'robust', 'none'}

    nmeas = u.numel()
    if weight_type == 'none':
        return torch.ones(1, 1, nmeas, device=u.device, dtype=u.dtype)

    # 1) grid dims
    N0 = int(math.floor(im_size[0] * weight_gridsize))
    N1 = int(math.floor(im_size[1] * weight_gridsize))

    # 2) squared natural weights
    nW2 = nW.view(-1)**2
    if nW2.numel() == 1:
        nW2 = nW2.expand(nmeas)

    # 3) map [-π,π] -> [0,2π) WITHOUT abs() folding
    two_pi = 2*math.pi
    u0 = ((u.view(-1) + math.pi) % two_pi) * (N1 / two_pi)
    v0 = ((v.view(-1) + math.pi) % two_pi) * (N0 / two_pi)
    q = torch.clamp(torch.floor(u0).to(torch.int64), 0, N1-1)  # x
    p = torch.clamp(torch.floor(v0).to(torch.int64), 0, N0-1)  # y
    uvInd = p * N1 + q

    # 4) accumulate density on grid
    gridded = torch.zeros(N0*N1, device=u.device, dtype=u.dtype)
    vals = torch.ones(nmeas, device=u.device, dtype=u.dtype) if weight_type=='uniform' else nW2
    gridded.scatter_add_(0, uvInd, vals)

    density = gridded[uvInd]
    eps = torch.finfo(u.dtype).eps

    # 5) FULL imaging weights
    if weight_type == 'uniform':
        W_img = 1.0 / torch.clamp(density, min=eps)
    else:  # 'robust'
        denom = torch.clamp(gridded.pow(2).sum(), min=eps)
        scale = (nW2.sum()/denom) * (5*10**(-weight_robustness))**2
        W_img = 1.0 / (1.0 + scale * density)

    return W_img.view(1,1,-1)
