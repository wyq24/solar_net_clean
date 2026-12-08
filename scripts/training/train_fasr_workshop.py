#!/usr/bin/env python3
"""Config-driven FASR workshop training wrapper."""

from __future__ import annotations

import argparse
import csv
import glob
import os
import pathlib
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, DeviceStatsMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from scipy.io import loadmat


def find_repo_root(start: Path) -> Path:
    """Find the repository root even when this script is moved into a subfolder."""
    for candidate in (start, *start.parents):
        if (candidate / "src").is_dir() and (candidate / "config").is_dir():
            return candidate
    raise RuntimeError(f"Could not find repo root from {start}")


REPO_ROOT = find_repo_root(Path(__file__).resolve())
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from model.R2D2_model import R2D2_model as R2D2StartModel
from model.R2D2_model_residual import R2D2_model as R2D2ResidualModel
from model.R2D2_model_residual_booster_aggressive import (
    R2D2_model as R2D2BoosterAggressiveModel,
)
from utils.args import parse_args_pl
import imager_dup_reuse_ckpt as imager_run


MODEL_REGISTRY = {
    "start_vis": R2D2StartModel,
    "residual": R2D2ResidualModel,
    "booster_aggressive": R2D2BoosterAggressiveModel,
}


def _enable_torch_safe_globals_for_ckpt() -> None:
    add_safe = getattr(torch.serialization, "add_safe_globals", None)
    if add_safe is None:
        return
    safe_classes = [pathlib.Path]
    for cls_name in ("PosixPath", "WindowsPath", "PurePosixPath", "PureWindowsPath"):
        cls = getattr(pathlib, cls_name, None)
        if cls is not None:
            safe_classes.append(cls)
    add_safe(safe_classes)


_enable_torch_safe_globals_for_ckpt()


def load_recipe(path: Path) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Training config must be a mapping: {path}")
    return cfg


def _expand_path(value: Any, *, base: Path = REPO_ROOT) -> str:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not path.is_absolute():
        path = base / path
    return str(path)


def _detect_profile(paths_cfg: dict[str, Any]) -> str:
    requested = os.environ.get("SOLARCLEANNET_PROFILE") or paths_cfg.get("profile", "auto")
    if requested and requested != "auto":
        return str(requested)

    repo = str(REPO_ROOT)
    if repo.startswith("/project/binchen/"):
        return "server"
    if repo.startswith("/mnt/c/Users/china/Dropbox/cleaned_solarnetclean"):
        return "local_wsl"
    if repo.startswith("/Users/walterwei/Library/CloudStorage/Dropbox/cleaned_solarnetclean"):
        return "local_mac"
    return "local_relative"


def apply_path_profile(recipe: dict[str, Any], requested_profile: str | None = None) -> None:
    paths_cfg = recipe.setdefault("paths", {})
    if requested_profile is not None:
        paths_cfg["profile"] = requested_profile

    profile_name = _detect_profile(paths_cfg)
    if profile_name != "none":
        profiles = paths_cfg.get("profiles", {})
        profile_paths = profiles.get(profile_name, {})
        if not isinstance(profile_paths, dict):
            raise ValueError(f"Path profile must be a mapping: {profile_name}")
        for key, value in profile_paths.items():
            if key in {"description", "repo_root"}:
                continue
            paths_cfg[key] = value
    paths_cfg["active_profile"] = profile_name

    env_overrides = {
        "data_path": "SOLARCLEANNET_DATA_PATH",
        "exp_dir": "SOLARCLEANNET_EXP_DIR",
        "imaging_template": "SOLARCLEANNET_IMAGING_TEMPLATE",
    }
    for key, env_name in env_overrides.items():
        if os.environ.get(env_name):
            paths_cfg[key] = os.environ[env_name]


def resolve_recipe_paths(recipe: dict[str, Any]) -> None:
    paths_cfg = recipe.setdefault("paths", {})
    for key in ("data_path", "exp_dir", "imaging_template"):
        if paths_cfg.get(key):
            paths_cfg[key] = _expand_path(paths_cfg[key])

    train_cfg = recipe.setdefault("training", {})
    if train_cfg.get("resume_from_ckpt"):
        train_cfg["resume_from_ckpt"] = _expand_path(train_cfg["resume_from_ckpt"])


def build_args(extra: list[str]):
    old_argv = sys.argv
    try:
        sys.argv = ["train_fasr_workshop.py", *extra]
        return parse_args_pl()
    finally:
        sys.argv = old_argv


def set_namespace_attrs(ns, values: dict[str, Any]):
    for key, value in values.items():
        if isinstance(value, list):
            value = tuple(value)
        setattr(ns, key, value)
    return ns


def iter_spec(recipe: dict[str, Any], iter_idx: int) -> dict[str, Any]:
    specs = recipe.get("iterations", {})
    spec = specs.get(iter_idx) or specs.get(str(iter_idx))
    if spec is None:
        raise KeyError(f"Missing iteration config for N{iter_idx}")
    return spec


def _epoch_from_name(path: Path) -> int:
    m = re.search(r"epoch=(\d+)", path.name)
    return int(m.group(1)) if m else -1


def _metric_from_name(path: Path):
    m = re.search(r"val_SNR_epoch=([-+]?\d*\.?\d+)", path.name)
    if m:
        return float(m.group(1))
    m = re.search(r"val_logSNR_epoch=([-+]?\d*\.?\d+)", path.name)
    if m:
        return float(m.group(1))
    m = re.search(r"val_loss_epoch=([-+]?\d*\.?\d+)", path.name)
    if m:
        return -float(m.group(1))
    return None


def _best_ckpt_key(path: Path):
    metric = _metric_from_name(path)
    if metric is None:
        metric = float("-inf")
    return (metric, _epoch_from_name(path), path.stat().st_mtime)


def _parse_ckpt_meta(ckpt_path: Path):
    name = ckpt_path.name
    m_epoch = re.search(r"epoch=(\d+)", name)
    m_iter = re.search(r"_N(\d+)\.ckpt$", name)
    epoch = int(m_epoch.group(1)) if m_epoch else None
    iter_idx = int(m_iter.group(1)) if m_iter else None
    return epoch, iter_idx


def _find_best_checkpoint_for_iter(iter_idx: int, *search_dirs: Path) -> Path | None:
    candidates: list[Path] = []
    for search_dir in search_dirs:
        if search_dir.exists():
            candidates.extend(search_dir.glob(f"*_N{iter_idx}.ckpt"))
    if not candidates:
        return None
    return sorted(candidates, key=_best_ckpt_key, reverse=True)[0]


def _sync_ckpt_to_series(src_ckpt: Path, ckpt_series_dir: Path) -> Path:
    _, iter_idx = _parse_ckpt_meta(src_ckpt)
    if iter_idx is None:
        raise ValueError(f"Cannot parse iteration N from checkpoint: {src_ckpt.name}")
    ckpt_series_dir.mkdir(parents=True, exist_ok=True)
    dst = ckpt_series_dir / src_ckpt.name
    if dst.resolve() != src_ckpt.resolve() and not dst.exists():
        shutil.copy2(src_ckpt, dst)
    return dst


def _sanitize_resume_checkpoint_for_operator_buffers(
    resume_ckpt: Path, model: torch.nn.Module, cache_dir: Path
) -> Path:
    ckpt = torch.load(str(resume_ckpt), map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", {})
    model_state = model.state_dict()
    changed = False

    for key in ("operator.uv", "operator.imweight"):
        if key in state_dict and key in model_state:
            if tuple(state_dict[key].shape) != tuple(model_state[key].shape):
                print(
                    f"[Resume] Rewriting {key}: "
                    f"{tuple(state_dict[key].shape)} -> {tuple(model_state[key].shape)}"
                )
                state_dict[key] = model_state[key].detach().cpu().clone()
                changed = True

    if not changed:
        return resume_ckpt

    cache_dir.mkdir(parents=True, exist_ok=True)
    sanitized = cache_dir / f"{resume_ckpt.stem}.sanitized.ckpt"
    torch.save(ckpt, str(sanitized))
    print(f"[Resume] Using sanitized checkpoint: {sanitized}")
    return sanitized


def _select_monitor_and_filename(args):
    cur_fix = args.series if args.series in ["R2D2", "R3D3"] else ""
    layer_tag = f"_{args.layers}L" if args.series == "R3D3" else ""
    iter_tag = f"_N{args.num_iter}"

    if bool(getattr(args, "booster_mode", False)) and int(args.num_iter) >= 3:
        monitor = "val_loss_epoch"
        filename = f"{cur_fix}{layer_tag}" + "{epoch:02d}-{val_loss_epoch:.4f}" + iter_tag
        return monitor, filename, "min"

    mat_path_files = glob.glob(os.path.join(args.data_path, args.scname_val, args.mat_ext, "*.mat"))
    use_logsnr = (
        len(mat_path_files) > 0
        and ("a_expo" in loadmat(mat_path_files[0]) or "expo_factor" in loadmat(mat_path_files[0]))
    )
    if use_logsnr:
        monitor = "val_logSNR_epoch"
        filename = f"{cur_fix}{layer_tag}" + "{epoch:02d}-{val_logSNR_epoch:.2f}" + iter_tag
    else:
        monitor = "val_SNR_epoch"
        filename = f"{cur_fix}{layer_tag}" + "{epoch:02d}-{val_SNR_epoch:.2f}" + iter_tag
    return monitor, filename, "max"


class LastKEpochCheckpoint(Callback):
    def __init__(self, dirpath: Path, iter_idx: int, keep_last_k: int = 3):
        super().__init__()
        self.dirpath = Path(dirpath)
        self.iter_idx = int(iter_idx)
        self.keep_last_k = int(keep_last_k)

    def on_train_epoch_end(self, trainer, pl_module):
        self.dirpath.mkdir(parents=True, exist_ok=True)
        epoch = int(trainer.current_epoch)
        ckpt_path = self.dirpath / f"R3D3_{pl_module.hparams.layers}Lepoch={epoch:02d}-last_N{self.iter_idx}.ckpt"
        trainer.save_checkpoint(str(ckpt_path))
        files = sorted(self.dirpath.glob(f"*-last_N{self.iter_idx}.ckpt"), key=_epoch_from_name, reverse=True)
        for old in files[self.keep_last_k :]:
            old.unlink(missing_ok=True)


def create_trainer_with_retention(args):
    load_version = 0 if getattr(args, "resume", False) else None
    checkpoint_dir = args.exp_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    monitor, filename, mode = _select_monitor_and_filename(args)
    topk_callback = ModelCheckpoint(
        monitor=monitor,
        dirpath=checkpoint_dir,
        filename=filename,
        save_top_k=4,
        save_last=False,
        mode=mode,
    )
    lastk_callback = LastKEpochCheckpoint(checkpoint_dir, args.num_iter, keep_last_k=3)
    callbacks = [topk_callback, lastk_callback, DeviceStatsMonitor()]
    logger = TensorBoardLogger(save_dir=args.exp_dir, version=load_version)

    if torch.cuda.is_available():
        trainer = Trainer(
            logger=logger,
            max_epochs=args.num_epochs,
            devices=args.gpus,
            num_nodes=args.nodes,
            strategy="ddp",
            val_check_interval=1.0,
            accelerator="gpu",
            precision=getattr(args, "precision", "32"),
            callbacks=callbacks,
            enable_progress_bar=True,
            gradient_clip_val=float(getattr(args, "gradient_clip_val", 0.0) or 0.0),
        )
    else:
        print("CUDA is not available. Using CPU.")
        trainer = Trainer(
            logger=logger,
            max_epochs=args.num_epochs,
            val_check_interval=1.0,
            accelerator="cpu",
            precision=getattr(args, "precision", "32"),
            callbacks=callbacks,
            enable_progress_bar=True,
            devices=1,
            gradient_clip_val=float(getattr(args, "gradient_clip_val", 0.0) or 0.0),
        )
    return trainer, topk_callback


def build_training_args(recipe: dict[str, Any], iter_idx: int):
    paths = recipe["paths"]
    train_cfg = recipe["training"]
    spec = iter_spec(recipe, iter_idx)
    prev = iter_idx - 1

    profile = spec["model_profile"]
    batch_size = train_cfg.get("batch_size_booster" if profile == "booster_aggressive" else "batch_size")
    if iter_idx == 1:
        epochs = train_cfg["epochs_n1"]
        lr = train_cfg["lr_n1"]
    elif profile == "booster_aggressive":
        epochs = train_cfg.get("epochs_booster", train_cfg["epochs_later"])
        lr = train_cfg.get("lr_booster", train_cfg["lr_later"])
    else:
        epochs = train_cfg["epochs_later"]
        lr = train_cfg["lr_later"]

    cli = [
        "--mode",
        "train",
        "--series",
        train_cfg["series"],
        "--architecture",
        train_cfg["architecture"],
        "--layers",
        str(train_cfg["layers"]),
        "--num_iter",
        str(iter_idx),
        "--data_path",
        str(paths["data_path"]),
        "--im_dim_x",
        str(train_cfg.get("im_dim_x", 512)),
        "--im_dim_y",
        str(train_cfg.get("im_dim_y", 512)),
        "--cell_arcsec",
        str(train_cfg.get("cell_arcsec", 4.80132)),
        "--batch_size",
        str(batch_size),
        "--precision",
        str(train_cfg.get("precision", "32")),
        "--num_epochs",
        str(epochs),
        "--lr",
        str(lr),
        "--res_file_ext",
        str(spec.get("res_file_ext", "_dirty" if iter_idx == 1 else f"_resN{prev}")),
        "--rec_file_ext",
        str(spec.get("rec_file_ext", "" if iter_idx == 1 else f"_recN{prev}")),
        "--res_ext",
        str(spec.get("res_ext", f"_resN{iter_idx}")),
        "--rec_ext",
        str(spec.get("rec_ext", f"_recN{iter_idx}")),
        "--exp_dir",
        str(paths["exp_dir"]),
        "--exp",
        f"{train_cfg['series']}_{train_cfg['layers']}L_N{iter_idx}",
        "--gpus",
        str(train_cfg.get("gpus", 1)),
        "--mat_ext",
        str(train_cfg.get("mat_ext", "_mat")),
    ]
    args = build_args(cli)
    args = set_namespace_attrs(args, spec.get("args", {}))
    args.model_profile = profile
    args.loss_preset = spec.get("loss_preset", profile)
    return args


def train_one(recipe: dict[str, Any], iter_idx: int, resume_ckpt: Path | None = None) -> Path:
    train_cfg = recipe["training"]
    seed_everything(int(train_cfg.get("seed", 137)), workers=True)
    args = build_training_args(recipe, iter_idx)

    if resume_ckpt is not None:
        resume_epoch, resume_iter = _parse_ckpt_meta(resume_ckpt)
        if resume_iter is not None and resume_iter != iter_idx:
            raise ValueError(f"Resume ckpt iter mismatch: ckpt is N{resume_iter}, requested N{iter_idx}.")
        if resume_epoch is not None and resume_epoch + 1 >= args.num_epochs:
            print(f"[Skip] N{iter_idx} already reached target epochs ({args.num_epochs}).")
            return resume_ckpt
        args.resume = True
        args.checkpoint = resume_ckpt

    model_cls = MODEL_REGISTRY[args.model_profile]
    print(f"[Profile] N{iter_idx}: model={args.model_profile} loss={args.loss_preset}")
    model = model_cls(args)
    resume_for_fit = resume_ckpt
    if resume_ckpt is not None:
        resume_for_fit = _sanitize_resume_checkpoint_for_operator_buffers(
            resume_ckpt, model, Path(recipe["paths"]["exp_dir"]) / "resume_cache"
        )

    trainer, topk_callback = create_trainer_with_retention(args)
    if resume_for_fit is not None:
        trainer.fit(model, ckpt_path=str(resume_for_fit))
    else:
        trainer.fit(model)

    ckpt = Path(topk_callback.best_model_path) if topk_callback.best_model_path else None
    if ckpt is None or not ckpt.exists():
        ckpt = _find_best_checkpoint_for_iter(iter_idx, args.exp_dir / "checkpoints")
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoint produced for N{iter_idx}.")
    print(f"[Checkpoint] N{iter_idx}: {ckpt}")
    return ckpt


def build_imager_conf(
    recipe: dict[str, Any],
    ckpt_series_dir: Path,
    mat_path: Path,
    split: str,
    iter_idx: int,
) -> dict[str, Any]:
    template_yaml = REPO_ROOT / recipe["paths"]["imaging_template"]
    with open(template_yaml) as f:
        conf = yaml.safe_load(f)

    for key in ["data_file", "gdth_file", "output_path", "output_path_root"]:
        conf.pop(key, None)

    data_path = Path(recipe["paths"]["data_path"])
    train_cfg = recipe["training"]
    stem = mat_path.stem
    gdth_parent = mat_path.parent.with_name(mat_path.parent.name.replace("_mat", ""))
    gdth_file = gdth_parent / f"{stem}_gdth.fits"
    out_dir = data_path / f"{split}_recN{iter_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)

    conf.update(
        {
            "series": train_cfg["series"],
            "architecture": train_cfg["architecture"],
            "layers": train_cfg["layers"],
            "im_dim_x": int(train_cfg.get("im_dim_x", 512)),
            "im_dim_y": int(train_cfg.get("im_dim_y", 512)),
            "num_iter": iter_idx,
            "ckpt_path": str(ckpt_series_dir),
            "res_on_gpu": True,
            "data_file": str(mat_path),
            "gdth_file": str(gdth_file),
            "data_path": str(data_path),
            "dirty_file_ext": "_dirty",
            "dirty_ext": "_dirty",
            "mat_ext": train_cfg.get("mat_ext", "_mat"),
            "output_path": str(out_dir),
            "rec_ext": f"_recN{iter_idx}",
            "res_ext": f"_resN{iter_idx}",
            "save_all_outputs": False,
            "verbose": 1,
            "super_resolution": 1.0,
            "target_dynamic_range": 2000.0,
            "weight_type": "uniform",
            "natural_weight": False,
            "save_aux": False,
            "save_psf2x": False,
        }
    )
    return conf


def _delete_existing_iter_outputs(data_path: Path, iter_idx: int, split: str, stem: str) -> None:
    rec_dir = data_path / f"{split}_recN{iter_idx}"
    res_dir = data_path / f"{split}_resN{iter_idx}"
    for suffix, folder in ((f"_recN{iter_idx}.fits", rec_dir), (f"_resN{iter_idx}.fits", res_dir)):
        path = folder / f"{stem}{suffix}"
        if path.exists():
            path.unlink()


def image_dataset(recipe: dict[str, Any], ckpt_series_dir: Path, iter_idx: int, force: bool = False) -> None:
    data_path = Path(recipe["paths"]["data_path"])
    exp_dir = Path(recipe["paths"]["exp_dir"])
    timing_csv = exp_dir / f"inference_timing_N{iter_idx}.csv"
    splits = recipe.get("imaging", {}).get("splits", ["trainingset_fullnumpy", "validationset_fullnumpy", "testset_fullnumpy"])
    cache = None
    n_inferred = 0
    total_wall_sec = 0.0
    if not timing_csv.exists():
        timing_csv.parent.mkdir(parents=True, exist_ok=True)
        with timing_csv.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "iter",
                    "split",
                    "sample_id",
                    "wall_sec",
                    "rec_path",
                    "res_path",
                ],
            )
            writer.writeheader()
    for split in splits:
        mat_dir = data_path / f"{split}_mat"
        for mat_path in sorted(mat_dir.glob("*.mat")):
            if force:
                _delete_existing_iter_outputs(data_path, iter_idx, split, mat_path.stem)
            rec_dir = data_path / f"{split}_recN{iter_idx}"
            rec_path = rec_dir / f"{mat_path.stem}_recN{iter_idx}.fits"
            if rec_path.exists():
                continue

            conf = build_imager_conf(recipe, ckpt_series_dir, mat_path, split, iter_idx)
            tmp_yaml = Path(recipe["paths"]["exp_dir"]) / f"imager_{mat_path.stem}_N{iter_idx}.yaml"
            with open(tmp_yaml, "w") as f:
                yaml.safe_dump(conf, f)
            args = imager_run.parse_args_from_yaml(tmp_yaml)
            if cache is None:
                cache = imager_run.ModelCache(args)
            infer_start = time.perf_counter()
            rec_path, res_path = imager_run.run_inference(args, cache=cache)
            wall_sec = time.perf_counter() - infer_start
            n_inferred += 1
            total_wall_sec += wall_sec
            print(
                f"[InferenceTiming] N{iter_idx} split={split} sample={mat_path.stem} "
                f"wall_sec={wall_sec:.6f} rec={rec_path} res={res_path}",
                flush=True,
            )
            with timing_csv.open("a", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "iter",
                        "split",
                        "sample_id",
                        "wall_sec",
                        "rec_path",
                        "res_path",
                    ],
                )
                writer.writerow(
                    {
                        "iter": iter_idx,
                        "split": split,
                        "sample_id": mat_path.stem,
                        "wall_sec": f"{wall_sec:.6f}",
                        "rec_path": str(rec_path),
                        "res_path": str(res_path),
                    }
                )
    if n_inferred:
        print(
            f"[InferenceTimingSummary] N{iter_idx} count={n_inferred} "
            f"total_wall_sec={total_wall_sec:.6f} avg_wall_sec={total_wall_sec / n_inferred:.6f} "
            f"csv={timing_csv}",
            flush=True,
        )


def run_recipe(recipe: dict[str, Any]) -> None:
    paths = recipe["paths"]
    train_cfg = recipe["training"]
    imaging_cfg = recipe.get("imaging", {})
    exp_dir = Path(paths["exp_dir"])
    ckpt_series_dir = exp_dir / "ckpt_series"
    ckpt_series_dir.mkdir(parents=True, exist_ok=True)

    start_iter = int(train_cfg["start_iter"])
    end_iter = int(train_cfg["end_iter"])
    resume_value = train_cfg.get("resume_from_ckpt")
    resume_ckpt = Path(resume_value) if resume_value else None

    if resume_ckpt is not None:
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")
        _, resume_iter = _parse_ckpt_meta(resume_ckpt)
        if resume_iter is None:
            raise ValueError(f"Cannot parse iteration N from checkpoint: {resume_ckpt.name}")
        start_iter = resume_iter
        _sync_ckpt_to_series(resume_ckpt, ckpt_series_dir)

    for iter_idx in range(start_iter, end_iter + 1):
        print(f"=== start training iteration N{iter_idx} ===")
        current_resume = resume_ckpt if (resume_ckpt is not None and iter_idx == start_iter) else None
        ckpt = train_one(recipe, iter_idx, resume_ckpt=current_resume)
        synced_ckpt = _sync_ckpt_to_series(ckpt, ckpt_series_dir)

        should_image = bool(imaging_cfg.get("run_after_each_iter", True)) and (
            bool(imaging_cfg.get("image_after_final_iter", False)) or iter_idx < end_iter
        )
        if should_image:
            print(f"=== imaging outputs for N{iter_idx} using {synced_ckpt.name} ===")
            image_dataset(
                recipe,
                ckpt_series_dir,
                iter_idx,
                force=bool(imaging_cfg.get("force_reimage_after_each_iter", False)),
            )


def parse_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config/training/fasr_workshop_2026_04_10.yaml",
        help="Path to the FASR workshop training recipe.",
    )
    parser.add_argument(
        "--profile",
        choices=["auto", "local_wsl", "local_mac", "local_relative", "server", "none"],
        help="Path profile. Defaults to config paths.profile or SOLARCLEANNET_PROFILE.",
    )
    parser.add_argument("--data-path", type=Path, help="Override recipe paths.data_path.")
    parser.add_argument("--exp-dir", type=Path, help="Override recipe paths.exp_dir.")
    parser.add_argument("--start-iter", type=int, help="Override recipe training.start_iter.")
    parser.add_argument("--end-iter", type=int, help="Override recipe training.end_iter.")
    parser.add_argument("--resume-from-ckpt", type=Path, help="Resume a same-iteration checkpoint.")
    parser.add_argument("--no-imaging", action="store_true", help="Disable imaging after each iteration.")
    return parser.parse_args()


def main() -> None:
    cli = parse_cli()
    recipe = load_recipe(cli.config)
    apply_path_profile(recipe, cli.profile)
    if cli.data_path is not None:
        recipe["paths"]["data_path"] = str(cli.data_path)
    if cli.exp_dir is not None:
        recipe["paths"]["exp_dir"] = str(cli.exp_dir)
    if cli.start_iter is not None:
        recipe["training"]["start_iter"] = int(cli.start_iter)
    if cli.end_iter is not None:
        recipe["training"]["end_iter"] = int(cli.end_iter)
    if cli.resume_from_ckpt is not None:
        recipe["training"]["resume_from_ckpt"] = str(cli.resume_from_ckpt)
    if cli.no_imaging:
        recipe.setdefault("imaging", {})["run_after_each_iter"] = False
    resolve_recipe_paths(recipe)
    run_recipe(recipe)


if __name__ == "__main__":
    main()
