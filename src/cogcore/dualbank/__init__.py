"""Dual-Bank / Bookless from-scratch Cognitive Core architecture, token routing, and streaming data utilities."""

from cogcore.dualbank.data import MemmapTokenDataset
from cogcore.dualbank.model import DualBankBlock, DualBankCausalLM, DualBankConfig, SwiGLUMLP
from cogcore.dualbank.routing import EntityTokenRouter, compute_surprise_mask

__all__ = [
    "DualBankBlock",
    "DualBankCausalLM",
    "DualBankConfig",
    "EntityTokenRouter",
    "MemmapTokenDataset",
    "SwiGLUMLP",
    "compute_surprise_mask",
]
