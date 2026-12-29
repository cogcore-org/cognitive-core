"""PoC 3 (Idea 1): Dual Epistemic-vs-Compute Routing head atop RecurrentDepthCausalLM."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cogcore.recurrent.model import RecurrentDepthCausalLM

EPISTEMIC_LABELS = ("grounded_answer", "need_search", "abstain")


class DualRoutingRecurrentLM(nn.Module):
    """Wraps RecurrentDepthCausalLM with a loop-1 Epistemic Classifier over {answer, search, abstain}."""

    def __init__(self, rec_model: RecurrentDepthCausalLM, epistemic_weight: float = 0.25) -> None:
        super().__init__()
        self.rec = rec_model
        self.epistemic_weight = float(epistemic_weight)

        hidden_size = int(rec_model.config.hidden_size)
        ref_param = next(rec_model.parameters())
        dev, dt = ref_param.device, ref_param.dtype
        inner = rec_model._inner
        norm_cls = type(inner.norm)
        eps = float(getattr(rec_model.config, "rms_norm_eps", 1e-6))

        self.epistemic_norm = norm_cls(hidden_size, eps=eps).to(device=dev, dtype=dt)
        self.epistemic_proj = nn.Linear(hidden_size, len(EPISTEMIC_LABELS)).to(device=dev, dtype=dt)
        nn.init.normal_(self.epistemic_proj.weight, std=0.02)
        nn.init.zeros_(self.epistemic_proj.bias)

    @property
    def rcfg(self):
        return self.rec.rcfg

    @property
    def config(self):
        return self.rec.config

    @property
    def base_model(self):
        return self.rec.base_model

    def _compute_h1(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        """Compute loop-1 hidden states through Prelude + 1 Core pass."""
        prelude, core, _ = self.rec._layer_slices()
        p_len = self.rec.rcfg.prelude_layers
        embeds = self.rec._inner.embed_tokens(input_ids)
        masks, pos_ids, pos_emb = self.rec._build_masks_and_pos(embeds, attention_mask, None)
        h0 = self.rec._run_layers(
            prelude, 0, embeds, masks, pos_emb, pos_ids, use_checkpoint=self.rec.rcfg.gradient_checkpointing
        )
        return self.rec._run_layers(
            core, p_len, h0, masks, pos_emb, pos_ids, use_checkpoint=self.rec.rcfg.gradient_checkpointing
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        loop_labels: torch.LongTensor | None = None,
        num_loops: int | None = None,
        epistemic_labels: torch.LongTensor | None = None,
        action_positions: torch.LongTensor | None = None,
    ) -> dict[str, Any]:
        out = self.rec(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            loop_labels=loop_labels,
            num_loops=num_loops,
            return_hidden_states=False,
        )
        if epistemic_labels is None or labels is None:
            return out

        h1 = self._compute_h1(input_ids, attention_mask)

        if action_positions is None:
            # Use position right before first valid label token per row
            valid = labels != -100
            pos_list = []
            for r in range(labels.shape[0]):
                nz = valid[r].nonzero(as_tuple=False).flatten()
                pos = max(0, int(nz[0].item()) - 1) if nz.numel() > 0 else labels.shape[1] - 1
                pos_list.append(pos)
            action_positions = torch.tensor(pos_list, device=h1.device, dtype=torch.long)

        b_idx = torch.arange(h1.shape[0], device=h1.device)
        feat = h1[b_idx, action_positions.clamp(0, h1.shape[1] - 1), :]
        epi_logits = self.epistemic_proj(self.epistemic_norm(feat)).float()
        mask = epistemic_labels >= 0
        if mask.any():
            epi_loss = F.cross_entropy(epi_logits[mask], epistemic_labels[mask])
            out["loss"] = out["loss"] + self.epistemic_weight * epi_loss
            out["epistemic_loss"] = float(epi_loss.detach().cpu().item())
            preds = epi_logits[mask].argmax(dim=-1)
            out["epistemic_acc"] = float((preds == epistemic_labels[mask]).float().mean().detach().cpu().item())
        return out

    @torch.no_grad()
    def predict_epistemic(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[int, list[float]]:
        """Predict {0: grounded_answer, 1: need_search, 2: abstain} from loop-1 Action state."""
        h1 = self._compute_h1(input_ids, attention_mask)
        feat = h1[:, -1, :]
        logits = self.epistemic_proj(self.epistemic_norm(feat)).float().squeeze(0)
        probs = F.softmax(logits, dim=-1)
        return int(probs.argmax().item()), [round(float(x), 4) for x in probs.tolist()]

    @torch.no_grad()
    def generate_adaptive(self, *args, **kwargs) -> dict[str, Any]:
        return self.rec.generate_adaptive(*args, **kwargs)
