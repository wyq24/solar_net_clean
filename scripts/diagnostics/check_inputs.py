#!/usr/bin/env python3
"""
Quick integrity checks for the training inputs to catch NaN/Inf/degenerate data.

Typical usage:
    python data_inspection/check_inputs.py \\
        --data-path /path/to/data/sun_spw21_30 \\
        --partitions trainingset_fullnumpy validationset_fullnumpy \\
        --res-ext _dirty --mat-ext _mat

What it does:
  - Scans dirty/residual FITS, ground‑truth FITS, optional PSF FITS, and .mat
    metadata (uv/nWimag/a_expo).
  - Flags NaN/Inf, all‑zero maxima (breaks to_log), near‑zero means (blows up
    normalization with tiny eps), and extreme magnitudes.
  - Prints a short summary plus the first few offending files per partition.
"""

from __future__ import annotations
import os

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from astropy.io import fits
from scipy.io import loadmat


def _nan_safe_extrema(arr: np.ndarray) -> tuple[float, float]:
    return float(np.nanmin(arr)), float(np.nanmax(arr))


@dataclass
class Stat:
    path: Path
    kind: str
    nonfinite: int
    total: int
    min_val: float
    max_val: float
    mean: float
    std: float
    all_zero: bool
    near_zero_mean: bool
    notes: List[str] = field(default_factory=list)

    @property
    def is_bad(self) -> bool:
        return self.nonfinite > 0 or self.all_zero or self.near_zero_mean


def summarize_array(path: Path, kind: str, arr: np.ndarray) -> Stat:
    flat = np.asarray(arr).astype(np.float64).ravel()
    total = flat.size
    if total == 0:
        return Stat(
            path=path,
            kind=kind,
            nonfinite=0,
            total=0,
            min_val=math.nan,
            max_val=math.nan,
            mean=math.nan,
            std=math.nan,
            all_zero=True,
            near_zero_mean=True,
            notes=["empty array"],
        )

    finite_mask = np.isfinite(flat)
    nonfinite = int(total - finite_mask.sum())

    # Use NaN-safe reducers in case the array already has NaNs.
    min_val, max_val = _nan_safe_extrema(flat)
    mean = float(np.nanmean(flat))
    std = float(np.nanstd(flat))

    all_zero = np.nanmax(np.abs(flat)) == 0.0
    near_zero_mean = abs(mean) < 1e-7

    notes = []
    if nonfinite:
        notes.append(f"{nonfinite} non-finite")
    if all_zero:
        notes.append("all-zero (breaks log transform)")
    if near_zero_mean:
        notes.append("mean~0 (normalization can explode with tiny eps)")
    if max_val > 1e6:
        notes.append("very large values (>1e6)")
    if std == 0:
        notes.append("zero variance")

    return Stat(
        path=path,
        kind=kind,
        nonfinite=nonfinite,
        total=total,
        min_val=min_val,
        max_val=max_val,
        mean=mean,
        std=std,
        all_zero=all_zero,
        near_zero_mean=near_zero_mean,
        notes=notes,
    )


def inspect_fits(path: Path, kind: str) -> Stat:
    data = fits.getdata(path)
    return summarize_array(path, kind, data)


def inspect_mat(path: Path) -> List[Stat]:
    stats: List[Stat] = []
    md = loadmat(path)
    for key in ("uv", "nWimag", "nW", "a_expo"):
        if key not in md:
            continue
        try:
            arr = md[key].squeeze()
            stats.append(summarize_array(path, f"{key} (mat)", arr))
        except Exception as exc:  # pragma: no cover - defensive
            stats.append(
                Stat(
                    path=path,
                    kind=f"{key} (mat)",
                    nonfinite=1,
                    total=0,
                    min_val=math.nan,
                    max_val=math.nan,
                    mean=math.nan,
                    std=math.nan,
                    all_zero=False,
                    near_zero_mean=False,
                    notes=[f"failed to read: {exc}"],
                )
            )
    return stats


def iter_fits(folder: Path) -> Iterable[Path]:
    return sorted(p for p in folder.glob("*.fits") if p.is_file())


def inspect_partition(
    data_path: Path,
    partition: str,
    res_ext: str,
    mat_ext: str,
    psf_ext: str | None,
    limit: int,
) -> List[Stat]:
    stats: List[Stat] = []

    dirty_dir = data_path / f"{partition}{res_ext}"
    gt_dir = data_path / partition
    mat_dir = data_path / f"{partition}{mat_ext}"
    psf_dir = data_path / f"{partition}{psf_ext}" if psf_ext else None

    for folder, kind in (
        (dirty_dir, "dirty/residual"),
        (gt_dir, "ground-truth"),
    ):
        if not folder.exists():
            continue
        for path in iter_fits(folder)[:limit]:
            stats.append(inspect_fits(path, kind))

    if psf_dir and psf_dir.exists():
        for path in iter_fits(psf_dir)[:limit]:
            stats.append(inspect_fits(path, "PSF"))

    if mat_dir.exists():
        for path in sorted(mat_dir.glob("*.mat"))[:limit]:
            stats.extend(inspect_mat(path))

    return stats


def summarize_partition(partition: str, stats: Sequence[Stat]) -> None:
    total = len(stats)
    bad = [s for s in stats if s.is_bad]
    print(f"\n[{partition}] checked {total} artifacts; bad: {len(bad)}")
    if not bad:
        return
    for s in bad[:8]:  # show first few offenders
        notes = "; ".join(s.notes) if s.notes else ""
        print(
            f"  - {s.kind}: {s.path.name} | "
            f"min {s.min_val:.3e}, max {s.max_val:.3e}, mean {s.mean:.3e}, "
            f"std {s.std:.3e} | {notes}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect training inputs for NaNs.")
    p.add_argument("--data-path", default=os.environ.get("SOLARCLEANNET_DATA_PATH", "data/sun_spw42"), type=Path,
                   help="Root data path (same as --data_path used for training).")
    p.add_argument("--partitions", nargs="+", default=[
        "trainingset_fullnumpy",
        "validationset_fullnumpy",
        "testset_fullnumpy",
    ], help="Partitions to scan.")
    p.add_argument("--res-ext", default="_dirty",
                   help="Residual/dirty suffix (e.g., _dirty, _resN1).")
    p.add_argument("--mat-ext", default="_mat",
                   help="MAT suffix folder (e.g., _mat).")
    p.add_argument("--psf-ext", default="_PSF",
                   help="PSF suffix folder; blank to skip.")
    p.add_argument("--limit", type=int, default=100,
                   help="Max files per folder to scan (keeps runtime manageable).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_path: Path = args.data_path
    psf_ext = args.psf_ext if args.psf_ext.strip() else None

    print(f"Scanning data at {data_path.resolve()}")
    print(f"Partitions: {', '.join(args.partitions)}")
    print(f"res_ext={args.res_ext}, mat_ext={args.mat_ext}, psf_ext={psf_ext}")
    print(f"Per-folder file limit: {args.limit}")

    for partition in args.partitions:
        stats = inspect_partition(
            data_path=data_path,
            partition=partition,
            res_ext=args.res_ext,
            mat_ext=args.mat_ext,
            psf_ext=psf_ext,
            limit=args.limit,
        )
        summarize_partition(partition, stats)

    print("\nTips: any all-zero or near-zero-mean entries can make to_log/normalize "
          "produce NaN or blow up in bf16; non-finite uv/nWimag/PSF will propagate "
          "into loss and metrics.")


if __name__ == "__main__":
    main()
