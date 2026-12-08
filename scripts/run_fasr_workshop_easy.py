#!/usr/bin/env python3
"""Editable launcher for the FASR workshop training workflow.

Edit the USER SETTINGS block below, then run:

    python scripts/run_fasr_workshop_easy.py

This script delegates to scripts/training/train_fasr_workshop.py so the
canonical training logic stays in one place.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any


# =============================================================================
# USER SETTINGS
# =============================================================================

# Use "server" on the cluster. Other valid profiles are:
# "auto", "local_wsl", "local_mac", "local_relative", and "none".
PROFILE = "local_relative"

# Usually keep this as the repo config. Relative paths are resolved from repo root.
CONFIG_FILE = Path("config/training/fasr_workshop_2026_04_10.yaml")

# Leave as None to use the selected profile from CONFIG_FILE.
DATA_PATH_OVERRIDE: str | None = None
EXP_DIR_OVERRIDE: str | None = None
IMAGING_TEMPLATE_OVERRIDE: str | None = None

# Smoke-test defaults. For a full run, set END_ITER = 4, RUN_IMAGING = True,
# and restore the production batch sizes/epoch counts below.
START_ITER = 1
END_ITER = 1
RUN_IMAGING = False
FORCE_REIMAGE_AFTER_EACH_ITER = False
IMAGE_AFTER_FINAL_ITER = False

# Use None for full data. Use 1 or another small integer for a non-invasive
# symlink-only subset under LIMITED_RUN_ROOT.
LIMIT_FILES_PER_SPLIT: int | None = 1
LIMITED_RUN_ROOT = Path("/tmp/solarcleannet_fasr_easy_smoke")

# Training scale.
BATCH_SIZE = 1
BATCH_SIZE_BOOSTER = 1
EPOCHS_N1 = 1
EPOCHS_LATER = 1
EPOCHS_BOOSTER = 1

# Production defaults from config are batch_size=5, batch_size_booster=4,
# epochs_n1=50, epochs_later=50, epochs_booster=25.
GPUS = 1
PRECISION = "32"  # Use "bf16-mixed" on a BF16-capable server GPU.

# Optional resume checkpoint. Filename must end with _N1.ckpt, _N2.ckpt, etc.
RESUME_FROM_CKPT: str | None = None

# Optional GPU selection. Example: "0" or "0,1". Leave None to keep scheduler env.
CUDA_VISIBLE_DEVICES: str | None = None

# Set True to print the resolved recipe and exit before training.
DRY_RUN = False

# =============================================================================
# END USER SETTINGS
# =============================================================================


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_SCRIPT = REPO_ROOT / "scripts" / "training" / "train_fasr_workshop.py"


def _abs_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = REPO_ROOT / value
    return value


def _load_training_runner():
    spec = importlib.util.spec_from_file_location("fasr_workshop_runner", TRAINING_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load training wrapper: {TRAINING_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _first_stems(source_data: Path, split: str, limit: int) -> list[str]:
    mat_dir = source_data / f"{split}_mat"
    if not mat_dir.is_dir():
        raise FileNotFoundError(f"Missing MAT folder: {mat_dir}")
    stems = [p.stem for p in sorted(mat_dir.glob("*.mat"))[:limit]]
    if not stems:
        raise FileNotFoundError(f"No .mat files found in {mat_dir}")
    return stems


def _link_one(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        raise FileExistsError(f"Limited dataset target already exists: {dst}")
    dst.symlink_to(src)


def _build_limited_dataset(source_data: Path, limit: int) -> tuple[Path, Path]:
    target_data = LIMITED_RUN_ROOT / "data_sun_spw42_limited"
    target_exp = LIMITED_RUN_ROOT / "experiments"
    splits = ["trainingset_fullnumpy", "validationset_fullnumpy", "testset_fullnumpy"]
    folder_suffixes = [
        "",
        "_dirty",
        "_PSF",
        "_mat",
        "_recN1",
        "_resN1",
        "_recN2",
        "_resN2",
        "_recN3",
        "_resN3",
        "_recN4",
        "_resN4",
    ]

    for split in splits:
        stems = _first_stems(source_data, split, limit)
        for stem in stems:
            for suffix in folder_suffixes:
                src_dir = source_data / f"{split}{suffix}"
                dst_dir = target_data / f"{split}{suffix}"
                if suffix == "":
                    _link_one(src_dir / f"{stem}_gdth.fits", dst_dir / f"{stem}_gdth.fits")
                elif suffix == "_mat":
                    _link_one(src_dir / f"{stem}.mat", dst_dir / f"{stem}.mat")
                elif suffix == "_dirty":
                    _link_one(src_dir / f"{stem}_dirty.fits", dst_dir / f"{stem}_dirty.fits")
                elif suffix == "_PSF":
                    _link_one(src_dir / f"{stem}_PSF.fits", dst_dir / f"{stem}_PSF.fits")
                elif suffix.startswith("_recN"):
                    _link_one(src_dir / f"{stem}{suffix}.fits", dst_dir / f"{stem}{suffix}.fits")
                elif suffix.startswith("_resN"):
                    _link_one(src_dir / f"{stem}{suffix}.fits", dst_dir / f"{stem}{suffix}.fits")

    target_exp.mkdir(parents=True, exist_ok=True)
    return target_data, target_exp


def _set_if_not_none(mapping: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        mapping[key] = value


def build_recipe(runner) -> dict[str, Any]:
    recipe = runner.load_recipe(_abs_path(CONFIG_FILE))
    runner.apply_path_profile(recipe, PROFILE)

    paths = recipe.setdefault("paths", {})
    _set_if_not_none(paths, "data_path", DATA_PATH_OVERRIDE)
    _set_if_not_none(paths, "exp_dir", EXP_DIR_OVERRIDE)
    _set_if_not_none(paths, "imaging_template", IMAGING_TEMPLATE_OVERRIDE)

    training = recipe.setdefault("training", {})
    training.update(
        {
            "start_iter": int(START_ITER),
            "end_iter": int(END_ITER),
            "batch_size": int(BATCH_SIZE),
            "batch_size_booster": int(BATCH_SIZE_BOOSTER),
            "epochs_n1": int(EPOCHS_N1),
            "epochs_later": int(EPOCHS_LATER),
            "epochs_booster": int(EPOCHS_BOOSTER),
            "gpus": int(GPUS),
            "precision": str(PRECISION),
        }
    )
    if RESUME_FROM_CKPT:
        training["resume_from_ckpt"] = RESUME_FROM_CKPT

    imaging = recipe.setdefault("imaging", {})
    imaging["run_after_each_iter"] = bool(RUN_IMAGING)
    imaging["force_reimage_after_each_iter"] = bool(FORCE_REIMAGE_AFTER_EACH_ITER)
    imaging["image_after_final_iter"] = bool(IMAGE_AFTER_FINAL_ITER)

    runner.resolve_recipe_paths(recipe)

    if LIMIT_FILES_PER_SPLIT is not None:
        limited_data, limited_exp = _build_limited_dataset(
            Path(recipe["paths"]["data_path"]),
            int(LIMIT_FILES_PER_SPLIT),
        )
        recipe["paths"]["data_path"] = str(limited_data)
        recipe["paths"]["exp_dir"] = str(limited_exp)

    return recipe


def print_summary(recipe: dict[str, Any]) -> None:
    paths = recipe["paths"]
    training = recipe["training"]
    imaging = recipe.get("imaging", {})
    print("=== FASR easy launcher ===")
    print(f"profile: {paths.get('active_profile')}")
    print(f"data_path: {paths['data_path']}")
    print(f"exp_dir: {paths['exp_dir']}")
    print(f"iters: N{training['start_iter']}..N{training['end_iter']}")
    print(f"batch_size: {training['batch_size']}")
    print(f"batch_size_booster: {training['batch_size_booster']}")
    print(f"epochs_n1/later/booster: {training['epochs_n1']}/{training['epochs_later']}/{training['epochs_booster']}")
    print(f"gpus: {training['gpus']}")
    print(f"precision: {training['precision']}")
    print(f"run_imaging: {imaging.get('run_after_each_iter')}")
    print(f"resume_from_ckpt: {training.get('resume_from_ckpt') or ''}")
    print(f"limited_files_per_split: {LIMIT_FILES_PER_SPLIT}")


def main() -> None:
    if CUDA_VISIBLE_DEVICES is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

    runner = _load_training_runner()
    recipe = build_recipe(runner)
    print_summary(recipe)

    if DRY_RUN:
        print("DRY_RUN=True, exiting before training.")
        return

    runner.run_recipe(recipe)


if __name__ == "__main__":
    main()
