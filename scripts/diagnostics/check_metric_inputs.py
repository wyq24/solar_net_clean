#!/usr/bin/env python3
"""
Inspect dataset samples to find inputs that can make metrics (SNR/logSNR/PSNR/SSIM)
produce NaN/Inf. It uses the same DataTransforms as training and checks for:
  - non-finite values
  - zero/negative maxima that would break to_log
  - zero variance tensors
  - to_log results containing NaN/Inf

Examples:
  python data_inspection/check_metric_inputs.py \
      --data-path /path/to/data/sun_spw21_30 \
      --num-iter 1 --res-file-ext _dirty --mat-ext _mat \
      --partitions trainingset_fullnumpy validationset_fullnumpy --limit 200
"""

from __future__ import annotations
import os

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import List, Sequence

def find_repo_root(start: Path) -> Path:
    """Find the repository root after scripts are organized into subfolders."""
    for candidate in (start, *start.parents):
        if (candidate / "src").is_dir() and (candidate / "config").is_dir():
            return candidate
    raise RuntimeError(f"Could not find repo root from {start}")


REPO_ROOT = find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from src.data.transforms import DataTransform_N1, DataTransform_Ni, to_log  # noqa: E402
from src.utils.io_model import Data_N1, Data_Ni  # noqa: E402


@dataclass
class Issue:
    partition: str
    fname: str
    slice_idx: int
    what: str


def tensor_stats(t: torch.Tensor) -> dict:
    t = t.detach()
    return {
        "finite": torch.isfinite(t).all().item(),
        "min": torch.min(t).item(),
        "max": torch.max(t).item(),
        "mean": torch.mean(t).item(),
        "std": torch.std(t).item(),
        "zero_frac": (t == 0).float().mean().item(),
        "neg_frac": (t < 0).float().mean().item(),
    }


def check_to_log_safe(name: str, t: torch.Tensor, a_expo: torch.Tensor) -> str | None:
    # NaNs typically arise when max <= 0 after clamping
    if torch.max(t) <= 0:
        return f"{name}: max<=0 -> to_log will NaN"
    logged = to_log(t, a_expo)
    nonfinite = (~torch.isfinite(logged)).sum().item()
    if nonfinite > 0:
        return f"{name}: to_log nonfinite={nonfinite}"
    return None


def make_dataset(args: argparse.Namespace, partition: str):
    hp = SimpleNamespace(
        data_path=args.data_path,
        res_file_ext=args.res_file_ext,
        rec_file_ext=args.rec_file_ext,
        mat_ext=args.mat_ext,
        PSF_file_ext=args.psf_file_ext,
        layers=args.layers,
    )
    if args.num_iter == 1:
        return Data_N1(hp, partition, DataTransform_N1())
    return Data_Ni(hp, partition, DataTransform_Ni())


def inspect_partition(args: argparse.Namespace, partition: str) -> list[Issue]:
    ds = make_dataset(args, partition)
    issues: list[Issue] = []
    limit = len(ds) if args.limit <= 0 else min(args.limit, len(ds))

    for idx in range(limit):
        sample = ds[idx]
        if args.num_iter == 1:
            dirty, dirty_n, target, target_n, PSF, fname, slice_idx, mean, a_expo = sample[
                :9
            ]
        else:
            res, res_n, target, target_n, rec, rec_n, PSF, fname, slice_idx, mean, a_expo = (
                sample[:11]
            )

        # Finite checks
        tensors: Sequence[tuple[str, torch.Tensor]] = (
            [("dirty", dirty), ("dirty_n", dirty_n)]
            if args.num_iter == 1
            else [("res", res), ("res_n", res_n), ("rec_n", rec_n)]
        )
        tensors += [("target", target), ("target_n", target_n)]

        for name, t in tensors:
            st = tensor_stats(t)
            if not st["finite"]:
                issues.append(
                    Issue(partition, fname, slice_idx, f"{name}: non-finite values")
                )
            if st["std"] == 0:
                issues.append(
                    Issue(partition, fname, slice_idx, f"{name}: zero variance")
                )

        # to_log safety (main NaN source)
        for name, t in [("target_n", target_n)] + (
            [("dirty_n", dirty_n)] if args.num_iter == 1 else [("res_n", res_n)]
        ):
            msg = check_to_log_safe(name, t, a_expo)
            if msg:
                issues.append(Issue(partition, fname, slice_idx, msg))

    return issues


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Find inputs likely to break metrics.")
    p.add_argument("--data-path", type=Path, default=os.environ.get("SOLARCLEANNET_DATA_PATH", "data/sun_spw42"))
    p.add_argument(
        "--partitions",
        nargs="+",
        default=[
            "trainingset_fullnumpy",
            "validationset_fullnumpy",
            "testset_fullnumpy",
        ],
    )
    p.add_argument("--num-iter", type=int, default=1)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--res-file-ext", default="_dirty")
    p.add_argument("--rec-file-ext", default="_recN1")
    p.add_argument("--mat-ext", default="_mat")
    p.add_argument("--psf-file-ext", default="_PSF")
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max samples per partition (0 = all).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    all_issues: list[Issue] = []
    for part in args.partitions:
        print(f"\n[Inspect] {part}")
        issues = inspect_partition(args, part)
        print(f"  scanned {len(issues) + 0} issues found: {len(issues)}")
        all_issues.extend(issues)
        for i, iss in enumerate(issues[:10]):
            print(f"    - {iss.fname} slice {iss.slice_idx}: {iss.what}")

    if not all_issues:
        print("\nNo obvious metric-breaking inputs found (to_log safe, finite, non-zero variance).")
    else:
        print(
            f"\nTotal issues: {len(all_issues)}. First 10 shown above; consider fixing those files."
        )


if __name__ == "__main__":
    main()
