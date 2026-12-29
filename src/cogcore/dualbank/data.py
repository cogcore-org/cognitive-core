"""Memory-mapped uint16 streaming token dataset for low-RAM pretraining and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class MemmapTokenDataset:
    """Serves deterministic shuffled [batch_size, seq_len] + 1-shifted label blocks from a uint16 .bin file."""

    def __init__(self, bin_path: Path | str, seq_len: int = 1024, seed: int = 42) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = int(seq_len)
        self.chunk_len = self.seq_len + 1
        self.tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.total_tokens = int(len(self.tokens))
        self.num_chunks = self.total_tokens // self.chunk_len
        if self.num_chunks < 1:
            raise ValueError(
                f"Shard {self.bin_path} has {self.total_tokens} tokens, smaller than chunk_len={self.chunk_len}."
            )
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(self.num_chunks).astype(np.int64, copy=False)

    def get_batch(
        self, cursor: int, batch_size: int, device: str | torch.device = "cpu"
    ) -> tuple[torch.LongTensor, torch.LongTensor, int]:
        """Return (input_ids, labels, next_cursor) of shape [batch_size, seq_len]."""
        rows: list[np.ndarray] = []
        for i in range(batch_size):
            chunk_idx = int(self.order[(cursor + i) % self.num_chunks])
            off = chunk_idx * self.chunk_len
            rows.append(np.asarray(self.tokens[off : off + self.chunk_len], dtype=np.int64))
        arr = np.stack(rows, axis=0)
        x = torch.from_numpy(arr[:, :-1].copy()).to(device=device, dtype=torch.long)
        y = torch.from_numpy(arr[:, 1:].copy()).to(device=device, dtype=torch.long)
        return x, y, cursor + batch_size

    def sequential_batches(self, max_batches: int, batch_size: int, device: str | torch.device = "cpu"):
        """Yield deterministic unshuffled validation batches (never wraps beyond num_chunks)."""
        n_batches = min(max_batches, self.num_chunks // batch_size)
        for b in range(n_batches):
            rows = []
            for i in range(batch_size):
                off = (b * batch_size + i) * self.chunk_len
                rows.append(np.asarray(self.tokens[off : off + self.chunk_len], dtype=np.int64))
            arr = np.stack(rows, axis=0)
            x = torch.from_numpy(arr[:, :-1].copy()).to(device=device, dtype=torch.long)
            y = torch.from_numpy(arr[:, 1:].copy()).to(device=device, dtype=torch.long)
            yield x, y
