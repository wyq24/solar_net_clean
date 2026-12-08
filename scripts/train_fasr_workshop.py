#!/usr/bin/env python3
"""Compatibility launcher for the organized FASR workshop training wrapper."""

from __future__ import annotations

from pathlib import Path
import runpy

SCRIPT = Path(__file__).resolve().parent / "training" / "train_fasr_workshop.py"
runpy.run_path(str(SCRIPT), run_name="__main__")
