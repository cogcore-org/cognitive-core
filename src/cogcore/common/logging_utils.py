"""Structured JSONL and TensorBoard metric logging."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class MetricLogger:
    """Logs scalar metrics to JSONL and optionally TensorBoard."""

    def __init__(self, log_dir: Path | str, use_tensorboard: bool = True) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self._tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(self.log_dir / "tb"))
            except Exception:
                self._tb_writer = None

    def log(self, step: int, metrics: dict[str, Any], prefix: str = "") -> None:
        record: dict[str, Any] = {"step": step, "wall_time": time.time()}
        for key, val in metrics.items():
            full_key = f"{prefix}/{key}" if prefix else key
            record[full_key] = val
            if self._tb_writer is not None and isinstance(val, (int, float)):
                self._tb_writer.add_scalar(full_key, float(val), global_step=step)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
