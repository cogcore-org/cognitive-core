"""Atomic resumable checkpointing with strict rolling disk-hygiene pruning."""

from __future__ import annotations

import gc
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].detach().cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [s.detach().cpu().to(torch.uint8) for s in state["torch_cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def _safe_step_num(path: Path, prefix: str) -> int:
    try:
        return int(path.name.removeprefix(prefix))
    except ValueError:
        return -1


class AtomicCheckpointer:
    """Saves atomic step checkpoints and prunes old artifacts beyond retention limits."""

    def __init__(self, root_dir: Path | str, keep_last: int = 2, keep_best: int = 2) -> None:
        self.root_dir = Path(root_dir)
        self.keep_last = max(1, keep_last)
        self.keep_best = max(0, keep_best)
        self.best_dir = self.root_dir / "best"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        if self.keep_best > 0:
            self.best_dir.mkdir(parents=True, exist_ok=True)

    def _state_dict_cpu(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: Any,
        data_cursor: int,
        metrics: dict[str, Any],
        manifest: dict[str, Any],
        metric_key: str | None = None,
        higher_is_better: bool = True,
    ) -> Path:
        """Write an atomic resumable checkpoint and enforce rolling retention."""
        step_name = f"step_{step:06d}"
        final_dir = self.root_dir / step_name
        tmp_dir = self.root_dir / f"{step_name}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        tensors = self._state_dict_cpu(model)
        save_file(tensors, str(tmp_dir / "model.safetensors"))
        if metric_key is not None and metric_key in metrics and self.keep_best > 0:
            self._maybe_save_best(step, tensors, metrics, manifest, metric_key, higher_is_better)
        del tensors
        gc.collect()

        training_state = {
            "step": step,
            "data_cursor": data_cursor,
            "metrics": metrics,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": _capture_rng_state(),
        }
        torch.save(training_state, tmp_dir / "training_state.pt")
        del training_state
        gc.collect()
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if final_dir.exists():
            shutil.rmtree(final_dir)
        tmp_dir.rename(final_dir)

        self._prune_step_dirs()
        return final_dir

    def _prune_step_dirs(self) -> None:
        step_dirs = sorted(
            [p for p in self.root_dir.iterdir() if p.is_dir() and p.name.startswith("step_")],
            key=lambda p: _safe_step_num(p, "step_"),
        )
        for stale in step_dirs[: -self.keep_last]:
            shutil.rmtree(stale)

    def _maybe_save_best(
        self,
        step: int,
        tensors: dict[str, torch.Tensor],
        metrics: dict[str, Any],
        manifest: dict[str, Any],
        metric_key: str,
        higher_is_better: bool,
    ) -> None:
        score = float(metrics[metric_key])
        existing: list[tuple[float, Path]] = []
        for p in self.best_dir.iterdir():
            if p.is_dir() and p.name.startswith("best_step_") and (p / "metrics.json").exists():
                m = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
                if metric_key in m:
                    existing.append((float(m[metric_key]), p))

        should_write = len(existing) < self.keep_best
        if not should_write:
            worst = min(existing, key=lambda item: item[0])[0] if higher_is_better else max(existing, key=lambda item: item[0])[0]
            should_write = score > worst if higher_is_better else score < worst

        if not should_write:
            return

        dest = self.best_dir / f"best_step_{step:06d}"
        tmp = self.best_dir / f"best_step_{step:06d}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(tmp / "model.safetensors"))
        (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if dest.exists():
            shutil.rmtree(dest)
        tmp.rename(dest)

        refreshed: list[tuple[float, Path]] = []
        for p in self.best_dir.iterdir():
            if p.is_dir() and p.name.startswith("best_step_") and (p / "metrics.json").exists():
                m = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
                if metric_key in m:
                    refreshed.append((float(m[metric_key]), p))
        refreshed.sort(key=lambda item: item[0], reverse=higher_is_better)
        for _, stale in refreshed[self.keep_best :]:
            shutil.rmtree(stale)

    def latest_checkpoint(self) -> Path | None:
        """Return the highest-step complete checkpoint directory, or None."""
        step_dirs = sorted(
            [
                p
                for p in self.root_dir.iterdir()
                if p.is_dir()
                and p.name.startswith("step_")
                and (p / "model.safetensors").exists()
                and (p / "training_state.pt").exists()
            ],
            key=lambda p: _safe_step_num(p, "step_"),
        )
        return step_dirs[-1] if step_dirs else None

    def load(
        self,
        ckpt_dir: Path | str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Restore model weights, optimizer/scheduler state, and RNG state."""
        ckpt = Path(ckpt_dir)
        weights = load_file(str(ckpt / "model.safetensors"), device=str(map_location))
        model.load_state_dict(weights, strict=True)
        del weights

        state = torch.load(ckpt / "training_state.pt", map_location=map_location, weights_only=False)
        if optimizer is not None and state.get("optimizer") is not None:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        if "rng_state" in state:
            _restore_rng_state(state["rng_state"])

        out = {
            "step": int(state["step"]),
            "data_cursor": int(state["data_cursor"]),
            "metrics": state.get("metrics", {}),
        }
        del state
        gc.collect()
        return out
