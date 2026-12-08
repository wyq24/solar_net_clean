import gc
import glob
import inspect
import os
import pathlib
import platform
from types import SimpleNamespace

import torch

from model.network.unet_model import UnetModel as UNetModel
from model.network.unetWDSR_model import UnetModel as UWDSRModel

def _dotdict(d):
    """Convert a plain dict to a dot-access dict, recursively for sub-dicts."""
    for k, v in d.items():
        if isinstance(v, dict):
            d[k] = _dotdict(v)
    return SimpleNamespace(**d)

def torch_load(path, device):
    if platform.system() == "Windows":
        pathlib.PosixPath = pathlib.WindowsPath
    #return torch.load(path, map_location=device)
    return torch.load(
        path,
        map_location=device,
        weights_only=False,
        )


def get_DNNs(num_iter: int, ckpt_path: pathlib.Path, device=None):
    """Check if all DNNs are available in the specified path and return a dictionary containing the paths to all DNNs.

    Parameters
    ----------
    args : _ArgumentParser
        Arguments parsed from command line and processed.

    Returns
    -------
    dict
        Dictionary containing the paths to all DNNs.

    Raises
    ------
    ValueError
        If checkpoint for any iteration is not found or if there is a conflict in checkpoint files.
    """
    dnns_dict = {}
    for i in range(num_iter):
        dnn = glob.glob(os.path.join(ckpt_path, f"*N{i+1}.ckpt"))
        if len(dnn) == 0:
            raise ValueError(f"Checkpoint for N{i+1} not found")
        elif len(dnn) > 1:
            raise ValueError(f"Checkpoint conflict for N{i+1}")
        model_loaded = torch_load(dnn[0], torch.device("cpu"))
        dnns_dict[f"N{i+1}"] = model_loaded["state_dict"]
    print("All DNNs found.")
    return dnns_dict


def _normalize_architecture(architecture) -> str:
    if hasattr(architecture, "value"):
        architecture = architecture.value
    if architecture is None:
        return "uwdsr"
    arch = str(architecture).strip().lower()
    if arch in {"u-net", "unet"}:
        return "unet"
    if arch in {"u-wdsr", "uwdsr"}:
        return "uwdsr"
    return arch


def _get_net_cls(architecture):
    arch = _normalize_architecture(architecture)
    if arch == "unet":
        return UNetModel
    if arch == "uwdsr":
        return UWDSRModel
    raise ValueError(f"Unsupported architecture '{architecture}'")


def _get_net_kwargs(args):
    arch = _normalize_architecture(getattr(args, "architecture", "uwdsr"))
    kwargs = {}
    if arch == "uwdsr":
        layers = int(getattr(args, "layers", 1))
        image_mean = getattr(args, "uwdsr_image_mean", None)
        output_scale = getattr(args, "uwdsr_output_scale", None)
        head_init_std = getattr(args, "uwdsr_output_head_init_std", None)
        kwargs["image_mean"] = 0.0 if image_mean is None else float(image_mean)
        kwargs["output_scale"] = (1e-3 if layers > 1 else 1.0) if output_scale is None else float(output_scale)
        kwargs["output_head_init_std"] = 1e-3 if head_init_std is None else float(head_init_std)
    return kwargs


def _filter_constructor_kwargs(net_cls, kwargs):
    if not kwargs:
        return {}
    try:
        sig = inspect.signature(net_cls.__init__)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    allowed = {name for name in params.keys() if name != "self"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def _extract_prefixed_state_dict(state_dict, prefixes):
    for prefix in prefixes:
        sliced = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if sliced:
            return sliced
    if all("." in k for k in state_dict.keys()):
        return {".".join(k.split(".")[1:]): v for k, v in state_dict.items()}
    return state_dict


def load_net(net, N, args, dnn_dict):
    state_dict = dnn_dict[f"N{N}"]  # .to(args.device)
    if args.layers == 1:
        net_tmp = _extract_prefixed_state_dict(state_dict, ("unet.", "model.", "net."))
        net.load_state_dict(net_tmp)
        del state_dict, net_tmp
    elif args.layers > 1:
        for i in range(args.layers):
            net_tmp = _extract_prefixed_state_dict(
                state_dict,
                (f"unet{i+1}.", f"model{i+1}.", f"net{i+1}."),
            )
            net[i].load_state_dict(net_tmp)
            del net_tmp
        del state_dict
    gc.collect()
    return net


def create_net(args, device):
    """Create the network from the specified checkpoint file.

    Parameters
    ----------
    args : _ArgumentParser
        Arguments parsed from command line and processed.
    device : torch.device
        Device to be used for the network.

    Returns
    -------
    torch.nn.Module
        Network created from the specified checkpoint file.
    """
    load_dict = False
    if isinstance(args, dict):
        args = _dotdict(args)

    if args.resume or "test" in args.mode:
        assert args.checkpoint is not None, "Checkpoint must be provided."
        state_dict = torch_load(args.checkpoint, device)["state_dict"]
        load_dict = True
    net_cls = _get_net_cls(getattr(args, "architecture", "uwdsr"))
    net_kwargs = _filter_constructor_kwargs(net_cls, _get_net_kwargs(args))
    if args.layers == 1:
        unet = net_cls(
            in_chans=2,
            out_chans=1,
            chans=args.num_chans,
            num_pool_layers=args.num_pools,
            drop_prob=0.0,
            **net_kwargs,
        ).to(device)
        if load_dict:
            net_tmp = _extract_prefixed_state_dict(state_dict, ("unet.", "model.", "net."))
            unet.load_state_dict(net_tmp)
            del net_tmp
    elif args.layers > 1:
        unets = []
        for i in range(args.layers):
            unet = net_cls(
                in_chans=2,
                out_chans=1,
                chans=args.num_chans,
                num_pool_layers=args.num_pools,
                drop_prob=0.0,
                **net_kwargs,
            ).to(device)
            if load_dict:
                net_tmp = _extract_prefixed_state_dict(
                    state_dict,
                    (f"unet{i+1}.", f"model{i+1}.", f"net{i+1}."),
                )
                unet.load_state_dict(net_tmp)
                del net_tmp

            unets.append(unet)
        unet = unets
    if load_dict:
        del state_dict
        gc.collect()
    return unet


def create_net_inference(args, device):
    """Create the network from the specified checkpoint file.

    Parameters
    ----------
    args : _ArgumentParser
        Arguments parsed from command line and processed.
    device : torch.device
        Device to be used for the network.

    Returns
    -------
    torch.nn.Module
        Network created from the specified checkpoint file.
    """
    net_cls = _get_net_cls(getattr(args, "architecture", "uwdsr"))
    net_kwargs = _filter_constructor_kwargs(net_cls, _get_net_kwargs(args))
    if args.layers == 1:
        unet = net_cls(
            in_chans=2,
            out_chans=1,
            chans=args.num_chans,
            num_pool_layers=args.num_pools,
            drop_prob=0.0,
            **net_kwargs,
        ).to(device)
    elif args.layers > 1:
        unets = []
        for i in range(args.layers):
            unet = net_cls(
                in_chans=2,
                out_chans=1,
                chans=args.num_chans,
                num_pool_layers=args.num_pools,
                drop_prob=0.0,
                **net_kwargs,
            ).to(device)
            unets.append(unet)
        unet = unets
    return unet
