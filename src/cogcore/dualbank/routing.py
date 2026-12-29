"""Token-level fact/syntax routing utilities for Dual-Bank Cognitive Core pretraining."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


class EntityTokenRouter:
    """Fast vectorized lookup router separating entity/number/rare tokens from general syntax."""

    def __init__(
        self,
        tokenizer_id: str,
        *,
        rare_id_threshold: int = 12000,
        cont_id_threshold: int = 2000,
        device: str | torch.device = "cpu",
    ) -> None:
        tok = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
        vocab_size = len(tok)
        self.vocab_size = vocab_size
        self.device = torch.device(device)

        is_cap_mid = torch.zeros(vocab_size, dtype=torch.bool)
        is_digit = torch.zeros(vocab_size, dtype=torch.bool)
        is_sent_end = torch.zeros(vocab_size, dtype=torch.bool)

        for tid in range(vocab_size):
            piece = tok.decode([tid])
            if any(ch.isdigit() for ch in piece):
                is_digit[tid] = True
            stripped_l = piece.lstrip(" \t")
            if piece.startswith(" ") and stripped_l and stripped_l[0].isupper():
                is_cap_mid[tid] = True
            if tid == 0 or piece.strip() in {".", "!", "?", ".\n", "\n", "\n\n"}:
                is_sent_end[tid] = True

        ids = torch.arange(vocab_size, dtype=torch.long)
        self.is_cap_mid = is_cap_mid.to(self.device)
        self.is_digit = is_digit.to(self.device)
        self.is_rare = (ids >= int(rare_id_threshold)).to(self.device)
        self.is_sent_end = is_sent_end.to(self.device)
        self.is_content = (ids >= int(cont_id_threshold)).to(self.device)

    @torch.no_grad()
    def compute_mask(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return [B, S, 1] float32 binary mask (1.0 -> Fact Bank, 0.0 -> Reasoning Trunk)."""
        dev = input_ids.device
        if dev != self.is_cap_mid.device:
            self.to(dev)
        safe_inp = input_ids.clamp(min=0, max=self.vocab_size - 1)
        safe_lbl = labels.clamp(min=0, max=self.vocab_size - 1)
        valid = labels >= 0

        primary = (
            (self.is_cap_mid[safe_lbl] & ~self.is_sent_end[safe_inp])
            | self.is_digit[safe_lbl]
            | self.is_rare[safe_lbl]
        ) & valid
        prev_primary = F.pad(primary[:, :-1], (1, 0), value=False)
        mask = (primary | (prev_primary & self.is_content[safe_lbl])) & valid
        return mask.to(torch.float32).unsqueeze(-1)

    def to(self, device: str | torch.device) -> "EntityTokenRouter":
        dev = torch.device(device)
        self.is_cap_mid = self.is_cap_mid.to(dev)
        self.is_digit = self.is_digit.to(dev)
        self.is_rare = self.is_rare.to(dev)
        self.is_sent_end = self.is_sent_end.to(dev)
        self.is_content = self.is_content.to(dev)
        self.device = dev
        return self


@torch.no_grad()
def compute_surprise_mask(
    model_fn,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    frac: float = 0.30,
    use_amp: bool = True,
) -> torch.Tensor:
    """Route the top-frac highest trunk-CE tokens in each sequence exclusively to Fact Bank."""
    bsz, seq_len = input_ids.shape
    amp_enabled = bool(use_amp and input_ids.device.type == "cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        logits = model_fn(input_ids, use_fact_bank=False)["logits"]
    tok_loss = F.cross_entropy(
        logits.view(-1, logits.shape[-1]),
        labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_len)

    k = max(1, min(seq_len, int(round(float(frac) * float(seq_len)))))
    topk_idx = torch.topk(tok_loss, k=k, dim=-1).indices
    mask = torch.zeros((bsz, seq_len), dtype=torch.float32, device=input_ids.device)
    mask.scatter_(1, topk_idx, 1.0)
    mask = mask * (labels != -100).to(torch.float32)
    return mask.unsqueeze(-1)
