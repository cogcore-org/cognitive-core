"""From-scratch Dual-Bank (Bookless Reasoning Trunk + Detachable Fact Bank) CausalLM."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class DualBankConfig:
    vocab_size: int = 49152
    hidden_size: int = 768
    num_hidden_layers: int = 22
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    intermediate_size: int = 2560
    fact_intermediate_size: int = 2560
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    isolate_trunk_on_facts: bool = True
    engram_layers: tuple[int, ...] = ()
    engram_vocab_size: int = 0
    engram_dim: int = 256
    engram_num_heads: int = 4
    engram_isolate_trunk: bool = False

    def __post_init__(self) -> None:
        self.engram_layers = tuple(int(i) for i in self.engram_layers)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DualBankConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def save_json(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path | str) -> "DualBankConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(-1, keepdim=True)
        out = x_f * torch.rsqrt(var + self.eps)
        return self.weight * out.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_position_embeddings: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_seq_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_position_embeddings, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._max_seq_cached = seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._max_seq_cached or self.cos_cached.device != device:
            self._build_cache(max(seq_len, self._max_seq_cached or seq_len), device=device)
        return self.cos_cached[:seq_len].to(dtype=dtype), self.sin_cached[:seq_len].to(dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # cos/sin: [S, D] -> [1, 1, S, D]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


class SwiGLUMLP(nn.Module):
    """Bias-free SwiGLU MLP supporting weight-frozen forward passes for trunk isolation."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def forward_frozen_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Compute exact MLP output with detached weights so dL/dW == 0 while dL/dx flows intact."""
        w_gate = self.gate_proj.weight.detach()
        w_up = self.up_proj.weight.detach()
        w_down = self.down_proj.weight.detach()
        return F.linear(F.silu(F.linear(x, w_gate)) * F.linear(x, w_up), w_down)


class DualBankAttention(nn.Module):
    """Grouped-Query Causal Self-Attention using PyTorch SDPA."""

    def __init__(self, cfg: DualBankConfig) -> None:
        super().__init__()
        if cfg.hidden_size % cfg.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if cfg.num_attention_heads % cfg.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.n_rep = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rotary_pos_emb(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(bsz, self.num_kv_heads, self.n_rep, seq_len, self.head_dim).reshape(
                bsz, self.num_heads, seq_len, self.head_dim
            )
            v = v.unsqueeze(2).expand(bsz, self.num_kv_heads, self.n_rep, seq_len, self.head_dim).reshape(
                bsz, self.num_heads, seq_len, self.head_dim
            )

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        return self.o_proj(attn_out)


_ENGRAM_PRIMES: tuple[tuple[int, int, int], ...] = (
    (1315423911, 2654435761, 0),
    (2246822519, 3266489917, 0),
    (668265263, 374761393, 2971215073),
    (19349663, 83492791, 2147483647),
    (1640531513, 279470273, 1000000007),
    (362436069, 521288629, 88675123),
)


def compute_engram_hashes(input_ids: torch.Tensor, num_heads: int, vocab_size: int) -> torch.Tensor:
    """Compute causal multi-head N-gram prime hashes [B, S, num_heads] in [0, vocab_size)."""
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive for compute_engram_hashes")
    x0 = input_ids.to(dtype=torch.int64)
    x1 = F.pad(x0[:, :-1], (1, 0), value=0)
    x2 = F.pad(x0[:, :-2], (2, 0), value=0)
    mod_v = int(vocab_size)
    heads: list[torch.Tensor] = []
    for h in range(num_heads):
        p0, p1, p2 = _ENGRAM_PRIMES[h % len(_ENGRAM_PRIMES)]
        acc = (x0 * p0) ^ (x1 * p1)
        if p2 != 0:
            acc = acc ^ (x2 * p2)
        idx = torch.remainder(acc.abs(), mod_v)
        heads.append(idx)
    return torch.stack(heads, dim=-1)


class EngramMemory(nn.Module):
    """DeepSeek-style O(1) detachable N-gram lookup memory with RMSNorm context gating."""

    def __init__(self, cfg: DualBankConfig) -> None:
        super().__init__()
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.engram_num_heads)
        self.vocab_size = int(cfg.engram_vocab_size)
        self.engram_dim = int(cfg.engram_dim)
        self.embedding = nn.Embedding(self.num_heads * self.vocab_size, self.engram_dim)
        offsets = torch.arange(self.num_heads, dtype=torch.long) * self.vocab_size
        self.register_buffer("offsets", offsets.view(1, 1, self.num_heads), persistent=False)
        self.key_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.val_proj = nn.Linear(self.engram_dim, self.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.hidden_size, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.hidden_size, eps=cfg.rms_norm_eps)
        self._scale = 1.0 / math.sqrt(float(self.hidden_size))

    def forward(self, h_norm: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        e = self.embedding(hash_ids + self.offsets).mean(dim=2)
        q = self.q_norm(h_norm)
        k = self.k_norm(self.key_proj(e))
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * self._scale)
        return gate * self.val_proj(e)


class DualBankBlock(nn.Module):
    """Pre-RMSNorm Transformer block with permanent Trunk MLP and detachable Fact Bank / Engram."""

    def __init__(self, cfg: DualBankConfig, layer_idx: int = -1) -> None:
        super().__init__()
        self.isolate_trunk_on_facts = bool(cfg.isolate_trunk_on_facts)
        self.engram_isolate_trunk = bool(cfg.engram_isolate_trunk)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = DualBankAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.trunk_mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)
        self.fact_mlp = (
            SwiGLUMLP(cfg.hidden_size, cfg.fact_intermediate_size)
            if int(cfg.fact_intermediate_size) > 0
            else None
        )
        self.engram = (
            EngramMemory(cfg)
            if (int(cfg.engram_vocab_size) > 0 and layer_idx in cfg.engram_layers)
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        use_fact_bank: bool = False,
        fact_mask: torch.Tensor | None = None,
        engram_hash_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        h_norm = self.post_attention_layernorm(x)

        engram_out: torch.Tensor | None = None
        if self.engram is not None and use_fact_bank and engram_hash_ids is not None:
            engram_out = self.engram(h_norm, engram_hash_ids)
            if self.engram_isolate_trunk and fact_mask is not None:
                engram_out = engram_out * fact_mask.to(dtype=engram_out.dtype)

        if fact_mask is not None and (self.fact_mlp is not None or self.engram_isolate_trunk):
            m = fact_mask.to(dtype=h_norm.dtype)
            if self.isolate_trunk_on_facts:
                trunk_out = self.trunk_mlp(h_norm * (1.0 - m)) + self.trunk_mlp.forward_frozen_weights(h_norm * m)
            else:
                trunk_out = self.trunk_mlp(h_norm)
            out = x + trunk_out
            if self.fact_mlp is not None:
                out = out + self.fact_mlp(h_norm * m) * m
            if engram_out is not None:
                out = out + engram_out
            return out

        if not use_fact_bank or (self.fact_mlp is None and engram_out is None):
            return x + self.trunk_mlp(h_norm)

        if self.fact_mlp is not None:
            trunk_out = (
                self.trunk_mlp.forward_frozen_weights(h_norm)
                if self.isolate_trunk_on_facts
                else self.trunk_mlp(h_norm)
            )
            out = x + trunk_out + self.fact_mlp(h_norm)
            if engram_out is not None:
                out = out + engram_out
            return out

        return x + self.trunk_mlp(h_norm) + engram_out


class DualBankCausalLM(nn.Module):
    """Dual-Bank Causal Language Model with hard trunk/fact-bank separation."""

    def __init__(self, cfg: DualBankConfig) -> None:
        super().__init__()
        self.cfg = cfg
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = RotaryEmbedding(
            head_dim=head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            base=cfg.rope_theta,
        )
        self.layers = nn.ModuleList([DualBankBlock(cfg, layer_idx=i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * max(1, self.cfg.num_hidden_layers))
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
        if not self.cfg.tie_word_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)
        for layer in self.layers:
            for proj in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.trunk_mlp.gate_proj,
                layer.trunk_mlp.up_proj,
            ):
                nn.init.normal_(proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.trunk_mlp.down_proj.weight, mean=0.0, std=resid_std)
            if layer.fact_mlp is not None:
                nn.init.normal_(layer.fact_mlp.gate_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.fact_mlp.up_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.fact_mlp.down_proj.weight, mean=0.0, std=resid_std)
            if layer.engram is not None:
                nn.init.normal_(layer.engram.embedding.weight, mean=0.0, std=std)
                nn.init.normal_(layer.engram.key_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.engram.val_proj.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        *,
        use_fact_bank: bool = False,
        fact_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        _, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(seq_len, device=x.device, dtype=x.dtype)
        engram_hash_ids: torch.Tensor | None = None
        if use_fact_bank and len(self.cfg.engram_layers) > 0 and int(self.cfg.engram_vocab_size) > 0:
            engram_hash_ids = compute_engram_hashes(
                input_ids, num_heads=int(self.cfg.engram_num_heads), vocab_size=int(self.cfg.engram_vocab_size)
            )
        for layer in self.layers:
            x = layer(
                x,
                cos,
                sin,
                use_fact_bank=use_fact_bank,
                fact_mask=fact_mask,
                engram_hash_ids=engram_hash_ids,
            )
        x = self.norm(x)
        logits = self.lm_head(x)

        out: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
            )
            out["loss"] = loss
        return out

    def count_parameters(self) -> dict[str, int]:
        """Count deduplicated total, permanent trunk, detachable fact bank, and embedding params."""
        fact_p = 0
        trunk_p = 0
        embed_p = self.embed_tokens.weight.numel()
        for name, p in self.named_parameters():
            if ".fact_mlp." in name or ".engram." in name:
                fact_p += p.numel()
            else:
                trunk_p += p.numel()
        return {
            "total": trunk_p + fact_p,
            "trunk_active": trunk_p,
            "fact_bank": fact_p,
            "embed": embed_p,
        }

    def export_unplugged_state_dict(self) -> dict[str, torch.Tensor]:
        """Return a CPU cloned state_dict with all detachable fact_mlp & engram weights removed."""
        return {
            k: v.detach().cpu().clone().contiguous()
            for k, v in self.state_dict().items()
            if ".fact_mlp." not in k and ".engram." not in k
        }

    def save_pretrained(self, out_dir: Path | str, *, unplug_fact_bank: bool = False) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cfg_to_save = DualBankConfig(**self.cfg.to_dict())
        if unplug_fact_bank:
            cfg_to_save.fact_intermediate_size = 0
            cfg_to_save.engram_layers = ()
            cfg_to_save.engram_vocab_size = 0
            cfg_to_save.engram_isolate_trunk = False
            tensors = self.export_unplugged_state_dict()
        else:
            tensors = {k: v.detach().cpu().clone().contiguous() for k, v in self.state_dict().items()}
        cfg_to_save.save_json(out_path / "dualbank_config.json")
        save_file(tensors, str(out_path / "model.safetensors"))

    @classmethod
    def load_pretrained(
        cls,
        model_dir: Path | str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        unplug_fact_bank: bool = False,
    ) -> "DualBankCausalLM":
        m_path = Path(model_dir)
        cfg = DualBankConfig.load_json(m_path / "dualbank_config.json")
        if unplug_fact_bank:
            cfg.fact_intermediate_size = 0
            cfg.engram_layers = ()
            cfg.engram_vocab_size = 0
            cfg.engram_isolate_trunk = False
        model = cls(cfg)
        weights = load_file(str(m_path / "model.safetensors"), device="cpu")
        if unplug_fact_bank:
            weights = {k: v for k, v in weights.items() if ".fact_mlp." not in k and ".engram." not in k}
        model.load_state_dict(weights, strict=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        if dtype is not None:
            model = model.to(dtype=dtype)
        return model.to(device)
