"""CogCore-2: Cartridges at Scale (CAS, arXiv:2606.04557) disk-paged modular KV cartridge runtime & helpers.

Implements:
  - Modular per-document KV cartridge serialization (.kvcart + JSON sidecar metadata).
  - DiskPagedBudgetManager: strict LRU memory cap paging modular KV shards between NVMe disk and RAM/VRAM.
  - concatenate_kv_prefixes: multi-cartridge prefix KV concatenation along sequence dimension (dim=-2).
  - MixedVisibilityBatchSampler: dynamic distractor + absent-domain negative sampling for CAS training.
  - ThreeWayCASRouter: deterministic Mode 3D router (BYPASS_REASONING | MOUNT_KV_SHARDS | STRICT_ABSTAIN).
"""

from __future__ import annotations

import json
import random
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch

_BYPASS_RE = re.compile(
    r"(?i)(?:"
    r"^\s*(?:calculate|compute|solve|evaluate|simplify|factor|derive|prove|differentiate|integrate)\b"
    r"|^\s*what\s+is\s+[-+0-9().\s*/^%+x×÷]+\??\s*$"
    r"|^\s*write\s+(?:a\s+|an\s+)?(?:python|bash|sql|javascript|typescript|rust|go|c\+\+|java|regex|function|script|code)\b"
    r"|```"
    r")"
)
_TOK_RE = re.compile(r"[0-9A-Za-z_]+")
_STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "what", "who", "where",
    "when", "why", "how", "which", "that", "this", "it", "its", "and", "or",
})


@dataclass(slots=True)
class ModularKVCartridgeMeta:
    cartridge_id: str
    domain: str
    title: str
    n_tokens: int
    n_layers: int
    n_kv_heads: int
    head_dim: int
    dtype: str
    size_bytes: int = 0
    keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModularKVCartridgeMeta":
        return cls(
            cartridge_id=str(data["cartridge_id"]),
            domain=str(data["domain"]),
            title=str(data["title"]),
            n_tokens=int(data["n_tokens"]),
            n_layers=int(data["n_layers"]),
            n_kv_heads=int(data["n_kv_heads"]),
            head_dim=int(data["head_dim"]),
            dtype=str(data["dtype"]),
            size_bytes=int(data.get("size_bytes", 0)),
            keywords=list(data.get("keywords") or []),
        )


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def save_kv_cartridge(
    path: Path | str,
    kv_layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    meta: ModularKVCartridgeMeta,
) -> Path:
    """Persist per-layer (K, V) tensors and sidecar JSON metadata."""
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [(k.detach().cpu().contiguous(), v.detach().cpu().contiguous()) for k, v in kv_layers]
    torch.save(payload, out)
    size_bytes = out.stat().st_size
    updated = ModularKVCartridgeMeta(
        cartridge_id=meta.cartridge_id,
        domain=meta.domain,
        title=meta.title,
        n_tokens=meta.n_tokens,
        n_layers=len(payload),
        n_kv_heads=meta.n_kv_heads,
        head_dim=meta.head_dim,
        dtype=meta.dtype,
        size_bytes=size_bytes,
        keywords=list(meta.keywords),
    )
    _sidecar_path(out).write_text(json.dumps(updated.to_dict(), indent=2), encoding="utf-8")
    return out


def load_kv_cartridge_meta(path: Path | str) -> ModularKVCartridgeMeta:
    p = Path(path).expanduser()
    sc = _sidecar_path(p)
    if not sc.is_file():
        raise FileNotFoundError(f"Missing cartridge metadata sidecar: {sc}")
    return ModularKVCartridgeMeta.from_dict(json.loads(sc.read_text(encoding="utf-8")))


def load_kv_cartridge(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], ModularKVCartridgeMeta]:
    """Load per-layer (K, V) tensors onto target device alongside metadata."""
    p = Path(path).expanduser()
    meta = load_kv_cartridge_meta(p)
    raw = torch.load(p, map_location=device, weights_only=True)
    kv = [(k.to(device), v.to(device)) for k, v in raw]
    return kv, meta


def _kv_nbytes(kv_layers: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> int:
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv_layers)


class DiskPagedBudgetManager:
    """LRU budget manager rotating modular KV cartridges between disk and resident RAM/VRAM."""

    def __init__(self, max_resident_mb: float, *, device: str | torch.device = "cpu") -> None:
        if max_resident_mb <= 0:
            raise ValueError("max_resident_mb must be positive")
        self.max_resident_bytes = int(float(max_resident_mb) * 1024 * 1024)
        self.device = device
        self._catalog: dict[str, tuple[Path, ModularKVCartridgeMeta]] = {}
        self._resident: OrderedDict[str, tuple[list[tuple[torch.Tensor, torch.Tensor]], int]] = OrderedDict()
        self._resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def register(self, path: Path | str) -> ModularKVCartridgeMeta:
        p = Path(path).expanduser().resolve()
        meta = load_kv_cartridge_meta(p)
        self._catalog[meta.cartridge_id] = (p, meta)
        return meta

    @property
    def catalog(self) -> dict[str, ModularKVCartridgeMeta]:
        return {cid: meta for cid, (_p, meta) in self._catalog.items()}

    def _evict_for(self, needed_bytes: int, protected: set[str]) -> None:
        while self._resident_bytes + needed_bytes > self.max_resident_bytes and self._resident:
            evict_id = None
            for cid in self._resident.keys():
                if cid not in protected:
                    evict_id = cid
                    break
            if evict_id is None:
                break
            _kv, nbytes = self._resident.pop(evict_id)
            self._resident_bytes -= nbytes
            self.evictions += 1

    def fetch(self, cartridge_ids: Sequence[str]) -> list[tuple[str, list[tuple[torch.Tensor, torch.Tensor]]]]:
        """Fetch ordered modular KV caches, paging from disk and LRU-evicting under budget."""
        protected = set(cartridge_ids)
        out: list[tuple[str, list[tuple[torch.Tensor, torch.Tensor]]]] = []
        for cid in cartridge_ids:
            if cid not in self._catalog:
                raise KeyError(f"Unregistered cartridge_id: {cid}")
            if cid in self._resident:
                self._resident.move_to_end(cid)
                kv, _nb = self._resident[cid]
                self.hits += 1
                out.append((cid, kv))
            else:
                path, _meta = self._catalog[cid]
                kv, _ = load_kv_cartridge(path, device=self.device)
                nbytes = _kv_nbytes(kv)
                self._evict_for(nbytes, protected=protected)
                self._resident[cid] = (kv, nbytes)
                self._resident.move_to_end(cid)
                self._resident_bytes += nbytes
                self.misses += 1
                out.append((cid, kv))
        return out

    def evict_all(self) -> int:
        """Clear all resident KV payloads (e.g., atomic world swap / unplug)."""
        n = len(self._resident)
        self._resident.clear()
        self._resident_bytes = 0
        self.evictions += n
        return n

    def stats(self) -> dict[str, Any]:
        return {
            "registered": len(self._catalog),
            "resident_count": len(self._resident),
            "resident_ids": list(self._resident.keys()),
            "resident_mb": round(self._resident_bytes / (1024 * 1024), 4),
            "max_resident_mb": round(self.max_resident_bytes / (1024 * 1024), 4),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


def concatenate_kv_prefixes(
    kv_list: Sequence[Sequence[tuple[torch.Tensor, torch.Tensor]]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Concatenate modular per-document KV caches along sequence dimension (dim=-2)."""
    if not kv_list:
        raise ValueError("kv_list must be non-empty")
    n_layers = len(kv_list[0])
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(n_layers):
        ks = [kv[layer_idx][0] for kv in kv_list]
        vs = [kv[layer_idx][1] for kv in kv_list]
        out.append((torch.cat(ks, dim=-2), torch.cat(vs, dim=-2)))
    return out


class MixedVisibilityBatchSampler:
    """CAS Mixed-Visibility sampler generating target+distractor and absent-domain negative episodes."""

    def __init__(
        self,
        cartridge_ids: Sequence[str],
        *,
        n_distractors: int = 2,
        absent_prob: float = 0.2,
        seed: int = 42,
    ) -> None:
        if not cartridge_ids:
            raise ValueError("cartridge_ids must be non-empty")
        self.cartridge_ids = list(cartridge_ids)
        self.n_distractors = max(0, int(n_distractors))
        self.absent_prob = float(absent_prob)
        self._rng = random.Random(seed)

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        for _ in range(batch_size):
            target = self._rng.choice(self.cartridge_ids)
            pool = [cid for cid in self.cartridge_ids if cid != target]
            k = min(self.n_distractors, len(pool))
            distractors = self._rng.sample(pool, k=k) if k > 0 else []
            is_absent = self._rng.random() < self.absent_prob
            if is_absent:
                visible = list(distractors)
                self._rng.shuffle(visible)
                batch.append({
                    "target_id": target,
                    "visible_ids": visible,
                    "distractor_ids": distractors,
                    "label": "STRICT_ABSTAIN",
                })
            else:
                visible = [target, *distractors]
                self._rng.shuffle(visible)
                batch.append({
                    "target_id": target,
                    "visible_ids": visible,
                    "distractor_ids": distractors,
                    "label": "ANSWER_FROM_TARGET",
                })
        return batch


class ThreeWayCASRouter:
    """Deterministic Mode 3D router for modular KV cartridges: BYPASS_REASONING | MOUNT_KV_SHARDS | STRICT_ABSTAIN."""

    def __init__(self, catalog: dict[str, ModularKVCartridgeMeta], *, min_overlap: int = 1) -> None:
        self._catalog = dict(catalog)
        self.min_overlap = max(1, int(min_overlap))
        self._token_index: dict[str, set[str]] = {}
        for cid, meta in self._catalog.items():
            toks = set()
            for src in [meta.title, meta.domain, *meta.keywords]:
                for t in _TOK_RE.findall(str(src or "")):
                    lw = t.lower()
                    if lw not in _STOPWORDS and (len(lw) >= 2 or lw.isdigit()):
                        toks.add(lw)
            self._token_index[cid] = toks

    def route(self, query: str, *, top_m: int = 2) -> dict[str, Any]:
        text = (query or "").strip()
        if not text:
            return {"route": "STRICT_ABSTAIN", "cartridge_ids": [], "scores": {}}
        if _BYPASS_RE.search(text):
            return {"route": "BYPASS_REASONING", "cartridge_ids": [], "scores": {}}

        q_toks = {
            t.lower()
            for t in _TOK_RE.findall(text)
            if t.lower() not in _STOPWORDS and (len(t) >= 2 or t.isdigit())
        }
        if not q_toks:
            return {"route": "STRICT_ABSTAIN", "cartridge_ids": [], "scores": {}}

        scored: list[tuple[int, str]] = []
        for cid, c_toks in self._token_index.items():
            ov = len(q_toks & c_toks)
            if ov >= self.min_overlap:
                scored.append((ov, cid))
        if not scored:
            return {"route": "STRICT_ABSTAIN", "cartridge_ids": [], "scores": {}}

        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen = scored[: max(1, int(top_m))]
        return {
            "route": "MOUNT_KV_SHARDS",
            "cartridge_ids": [cid for _ov, cid in chosen],
            "scores": {cid: ov for ov, cid in chosen},
        }
