"""Deterministic seeding, git state capture, and run manifest builders."""

from __future__ import annotations

import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_info(repo_dir: Path | str | None = None) -> dict[str, Any]:
    """Return current git commit, branch, and dirty flag if inside a git repo."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"commit": commit, "branch": branch, "dirty": bool(status)}
    except Exception:
        return {"commit": None, "branch": None, "dirty": None}


def build_run_manifest(
    config: dict[str, Any],
    seed: int,
    repo_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Capture reproducible metadata for a training or evaluation run."""
    gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        gpu_info["device_name"] = torch.cuda.get_device_name(0)
        gpu_info["device_count"] = torch.cuda.device_count()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_local": datetime.now().astimezone().isoformat(),
        "seed": seed,
        "git": get_git_info(repo_dir),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hardware": gpu_info,
        "config": config,
    }
