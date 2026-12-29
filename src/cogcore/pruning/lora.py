"""Pure-PyTorch high-rank LoRA injection and lossless merge for pruned CausalLMs."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from cogcore.pruning.scoring import get_decoder_layers

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "gate_proj",
    "up_proj",
    "down_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


class LoRALinear(nn.Module):
    """Low-rank residual adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)

        dev = base.weight.device
        dt = base.weight.dtype
        self.enabled: bool = True
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        lora_out = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        return out + (lora_out * self.scaling).to(out.dtype)

    def merge_into_base(self) -> nn.Linear:
        with torch.no_grad():
            delta = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            self.base.weight.data.add_(delta.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


def _set_submodule(root: nn.Module, qual_name: str, new_mod: nn.Module) -> None:
    parts = qual_name.split(".")
    parent = root
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, parts[-1], new_mod)


def inject_lora_layers(
    model: nn.Module,
    rank: int = 128,
    alpha: float | None = None,
    target_names: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> int:
    """Freeze base model and inject LoRALinear adapters across decoder layers. Returns trainable params."""
    eff_alpha = float(alpha) if alpha is not None and alpha > 0 else float(2 * rank)
    targets = set(target_names)
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_decoder_layers(model)
    for layer in layers:
        to_wrap: list[tuple[str, nn.Linear]] = []
        for name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear) and not name.endswith(".base"):
                leaf = name.rsplit(".", 1)[-1]
                if leaf in targets:
                    to_wrap.append((name, mod))
        for name, mod in to_wrap:
            _set_submodule(layer, name, LoRALinear(mod, rank=rank, alpha=eff_alpha))

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Enable or disable all LoRALinear adapters without modifying base weights."""
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.enabled = bool(enabled)


def merge_lora_layers(model: nn.Module) -> int:
    """Merge all LoRALinear adapters into base weights and restore dense nn.Linear modules."""
    merged = 0
    layers = get_decoder_layers(model)
    for layer in layers:
        to_merge: list[tuple[str, LoRALinear]] = [
            (name, mod) for name, mod in layer.named_modules() if isinstance(mod, LoRALinear)
        ]
        for name, mod in to_merge:
            _set_submodule(layer, name, mod.merge_into_base())
            merged += 1
    for p in model.parameters():
        p.requires_grad_(True)
    return merged
