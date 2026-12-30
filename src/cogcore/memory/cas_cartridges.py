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
    quant_mode: str = "none"
    pack_mode: str = "self_study"
    source_text: str = ""
    source_text_truncated: bool = False
    prefill_truncated: bool = False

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
            quant_mode=str(data.get("quant_mode", "none")),
            pack_mode=str(data.get("pack_mode", "self_study")),
            source_text=str(data.get("source_text", "")),
            source_text_truncated=bool(data.get("source_text_truncated", False)),
            prefill_truncated=bool(data.get("prefill_truncated", False)),
        )


_KV_INT4_FORMAT = "cogcore_kv_int4_v1"


def is_packed_int4_kv(payload: Any) -> bool:
    """Return True if payload is a nibble-packed INT4 KV cartridge dict."""
    return isinstance(payload, dict) and payload.get("format") == _KV_INT4_FORMAT


def _pack_tensor_int4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"INT4 nibble packing requires even head_dim, got {x.shape[-1]}.")
    xf = x.detach().cpu().float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.round(xf / scale).clamp(-7.0, 7.0).to(torch.int8) + 7
    packed = (q[..., 0::2].to(torch.uint8) << 4) | q[..., 1::2].to(torch.uint8)
    return packed.contiguous(), scale.to(torch.float16).contiguous()


def _unpack_tensor_int4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: str | torch.device,
) -> torch.Tensor:
    dev = torch.device(device)
    pk = packed if packed.device == dev else packed.to(device=dev, non_blocking=True)
    sc = scale.to(device=dev, dtype=dtype, non_blocking=True)
    out = torch.empty((*pk.shape[:-1], pk.shape[-1] * 2), dtype=dtype, device=dev)
    out[..., 0::2] = (pk >> 4).to(dtype=dtype)
    out[..., 1::2] = (pk & 0x0F).to(dtype=dtype)
    out.sub_(7.0).mul_(sc)
    return out


def quantize_kv_int4(
    kv_layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    """Symmetric per-head-token nibble-packed INT4 quantization for KV caches."""
    packed_layers = []
    for k, v in kv_layers:
        kp, ks = _pack_tensor_int4(k)
        vp, vs = _pack_tensor_int4(v)
        packed_layers.append((kp, ks, vp, vs))
    return {"format": _KV_INT4_FORMAT, "layers": packed_layers}


def dequantize_kv_int4(
    payload: dict[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Dequantize a nibble-packed INT4 KV dict back to per-layer (K, V) tensors."""
    if not is_packed_int4_kv(payload):
        raise ValueError("Payload is not a valid cogcore_kv_int4_v1 dict.")
    return [
        (
            _unpack_tensor_int4(kp, ks, dtype=dtype, device=device),
            _unpack_tensor_int4(vp, vs, dtype=dtype, device=device),
        )
        for kp, ks, vp, vs in payload["layers"]
    ]


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def save_kv_cartridge(
    path: Path | str,
    kv_layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    meta: ModularKVCartridgeMeta,
    *,
    quant_mode: str | None = None,
) -> Path:
    """Persist per-layer (K, V) tensors (raw or nibble-packed INT4) and sidecar JSON metadata."""
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    effective_quant = (quant_mode if quant_mode is not None else meta.quant_mode) or "none"
    if effective_quant not in ("none", "int4"):
        raise ValueError(f"Unsupported quant_mode: {effective_quant}")
    if effective_quant == "int4":
        payload: Any = quantize_kv_int4(kv_layers)
    else:
        payload = [(k.detach().cpu().contiguous(), v.detach().cpu().contiguous()) for k, v in kv_layers]
    torch.save(payload, out)
    size_bytes = out.stat().st_size
    updated = ModularKVCartridgeMeta(
        cartridge_id=meta.cartridge_id,
        domain=meta.domain,
        title=meta.title,
        n_tokens=meta.n_tokens,
        n_layers=len(kv_layers),
        n_kv_heads=meta.n_kv_heads,
        head_dim=meta.head_dim,
        dtype=meta.dtype,
        size_bytes=size_bytes,
        keywords=list(meta.keywords),
        quant_mode=effective_quant,
        pack_mode=meta.pack_mode,
        source_text=meta.source_text,
        source_text_truncated=meta.source_text_truncated,
        prefill_truncated=meta.prefill_truncated,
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
    dequantize: bool = True,
    dtype: torch.dtype | None = None,
) -> tuple[Any, ModularKVCartridgeMeta]:
    """Load per-layer (K, V) tensors (optionally keeping INT4 packed) alongside metadata."""
    p = Path(path).expanduser()
    meta = load_kv_cartridge_meta(p)
    raw = torch.load(p, map_location="cpu" if (not dequantize) else device, weights_only=True)
    if is_packed_int4_kv(raw):
        if not dequantize:
            if str(device) != "cpu":
                return {
                    "format": _KV_INT4_FORMAT,
                    "layers": [
                        (kp.to(device), ks.to(device), vp.to(device), vs.to(device))
                        for kp, ks, vp, vs in raw["layers"]
                    ],
                }, meta
            return raw, meta
        target_dtype = dtype
        if target_dtype is None:
            dt_name = str(meta.dtype).replace("torch.", "")
            target_dtype = getattr(torch, dt_name, torch.bfloat16)
        return dequantize_kv_int4(raw, dtype=target_dtype, device=device), meta
    kv = [(k.to(device), v.to(device)) for k, v in raw]
    return kv, meta


def _kv_nbytes(kv_payload: Any) -> int:
    if is_packed_int4_kv(kv_payload):
        return sum(
            kp.numel() * kp.element_size()
            + ks.numel() * ks.element_size()
            + vp.numel() * vp.element_size()
            + vs.numel() * vs.element_size()
            for kp, ks, vp, vs in kv_payload["layers"]
        )
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv_payload)


class DiskPagedBudgetManager:
    """LRU budget manager rotating modular KV cartridges between disk and resident RAM/VRAM."""

    def __init__(
        self,
        max_resident_mb: float,
        *,
        device: str | torch.device = "cpu",
        strict_budget: bool = True,
    ) -> None:
        if max_resident_mb <= 0:
            raise ValueError("max_resident_mb must be positive")
        self.max_resident_bytes = int(float(max_resident_mb) * 1024 * 1024)
        self.device = device
        self.strict_budget = bool(strict_budget)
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
                kv, _ = load_kv_cartridge(path, device=self.device, dequantize=False)
                nbytes = _kv_nbytes(kv)
                if self.strict_budget and nbytes > self.max_resident_bytes:
                    raise MemoryError(
                        f"Cartridge {cid!r} ({nbytes / (1024 * 1024):.2f} MiB) exceeds "
                        f"max_resident_mb={self.max_resident_bytes / (1024 * 1024):.2f} MiB."
                    )
                self._evict_for(nbytes, protected=protected)
                if self.strict_budget and self._resident_bytes + nbytes > self.max_resident_bytes:
                    raise MemoryError(
                        f"Protected working set ({(self._resident_bytes + nbytes) / (1024 * 1024):.2f} MiB) "
                        f"exceeds max_resident_mb={self.max_resident_bytes / (1024 * 1024):.2f} MiB."
                    )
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


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def rope_shift_keys(
    k_list: Sequence[torch.Tensor],
    delta: int,
    rotary_emb: Any,
    *,
    no_rope_layers: Sequence[int] | None = None,
) -> list[torch.Tensor]:
    """Rotate RoPE-encoded key tensors by an exact relative position shift delta."""
    if delta == 0 or not k_list:
        return list(k_list)
    skip = set(no_rope_layers or ())
    seq_len = int(k_list[0].shape[-2])
    dev = k_list[0].device
    pos = torch.full((1, seq_len), int(delta), dtype=torch.long, device=dev)
    cos, sin = rotary_emb(k_list[0][:, :1, :, :].float(), position_ids=pos)
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    cos_f, sin_f = cos.float(), sin.float()
    out: list[torch.Tensor] = []
    for li, k in enumerate(k_list):
        if li in skip:
            out.append(k)
        else:
            kf = k.float()
            out.append(((kf * cos_f) + (_rotate_half(kf) * sin_f)).to(dtype=k.dtype))
    return out


def stitch_kv_prefixes(
    kv_list: Sequence[Sequence[tuple[torch.Tensor, torch.Tensor]]],
    *,
    rotary_emb: Any | None = None,
    no_rope_layers: Sequence[int] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Stitch independent shard KV caches with exact RoPE-delta shift on shards >= 1."""
    if not kv_list:
        raise ValueError("kv_list must be non-empty")
    if rotary_emb is None or len(kv_list) == 1:
        return concatenate_kv_prefixes(kv_list)
    shifted_shards: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    offset = 0
    for si, shard in enumerate(kv_list):
        ks = [k for k, _v in shard]
        vs = [v for _k, v in shard]
        if si > 0:
            ks = rope_shift_keys(ks, offset, rotary_emb, no_rope_layers=no_rope_layers)
        shifted_shards.append(list(zip(ks, vs)))
        offset += int(ks[0].shape[-2])
    return concatenate_kv_prefixes(shifted_shards)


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
