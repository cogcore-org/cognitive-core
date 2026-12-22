"""WP2: Post-training upcycling of a dense/WP1 CausalLM to Adaptive Latent Depth."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import create_recurrent_attention_mask
except ImportError:
    create_recurrent_attention_mask = None


class _SliceDynamicCache(DynamicCache):
    """DynamicCache anchored to a specific layer slice's attention index for mask length lookup."""

    def __init__(self, config, anchor_attn_idx: int | None = 0) -> None:
        super().__init__(config=config)
        self._anchor_attn_idx = anchor_attn_idx
        self._fallback_seen_tokens = 0

    def record_tokens(self, n_tokens: int) -> None:
        self._fallback_seen_tokens += int(n_tokens)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx == 0:
            if self._anchor_attn_idx is not None:
                return super().get_seq_length(self._anchor_attn_idx)
            return self._fallback_seen_tokens
        return super().get_seq_length(layer_idx)


@dataclass
class RecurrentDepthConfig:
    prelude_layers: int = 6
    core_layers: int = 16
    coda_layers: int = 6
    max_loops: int = 4
    target_mean_depth: float = 2.2
    kl_weight: float = 0.1
    ponder_weight: float = 0.02
    deep_supervision_weight: float = 0.25
    loop_gate_init: float = 0.5
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _geometric_prior(max_loops: int, target_mean_depth: float, device: torch.device) -> torch.Tensor:
    """Return a normalized truncated geometric prior over depths 1..max_loops."""
    if max_loops == 1:
        return torch.ones(1, device=device, dtype=torch.float32)
    # Solve roughly for exit rate p so E[T] ~= target_mean_depth
    p_exit = min(0.9, max(0.1, 1.0 / max(1.0, target_mean_depth)))
    raw = torch.tensor(
        [p_exit * ((1.0 - p_exit) ** t) for t in range(max_loops)],
        device=device,
        dtype=torch.float32,
    )
    return raw / raw.sum().clamp(min=1e-8)


class RecurrentDepthCausalLM(nn.Module):
    """Wraps a Qwen3ForCausalLM into Prelude -> Shared Recurrent Core -> Coda with halting."""

    def __init__(self, base_model: nn.Module, rcfg: RecurrentDepthConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.rcfg = rcfg

        inner = getattr(base_model, "model", base_model)
        layers = getattr(inner, "layers", None)
        if layers is None:
            raise ValueError(f"Unsupported base_model type: {type(base_model).__name__}")

        total = len(layers)
        expected = rcfg.prelude_layers + rcfg.core_layers + rcfg.coda_layers
        if total != expected:
            raise ValueError(
                f"Layer split {rcfg.prelude_layers}+{rcfg.core_layers}+{rcfg.coda_layers}={expected} "
                f"does not match model layers ({total})."
            )

        hidden_size = int(base_model.config.hidden_size)
        eps = float(getattr(base_model.config, "rms_norm_eps", 1e-6))
        ref_param = next(base_model.parameters())
        dev, dt = ref_param.device, ref_param.dtype

        # Identity-preserving at T=1 (step_idx==0 never reads loop_gates);
        # non-zero loop_gate_init enables gradient flow through loops t >= 2 at step 0.
        num_extra = max(0, rcfg.max_loops - 1)
        self.loop_gates = nn.Parameter(torch.full((num_extra,), rcfg.loop_gate_init, device=dev, dtype=dt))
        self.input_inject = nn.Linear(hidden_size, hidden_size, bias=False).to(device=dev, dtype=dt)
        nn.init.zeros_(self.input_inject.weight)

        norm_cls = type(inner.norm)
        self.loop_norm = norm_cls(hidden_size, eps=eps).to(device=dev, dtype=dt)
        self.loop_step_embed = nn.Embedding(rcfg.max_loops, hidden_size).to(device=dev, dtype=dt)
        nn.init.zeros_(self.loop_step_embed.weight)

        self.halt_norm = norm_cls(hidden_size, eps=eps).to(device=dev, dtype=dt)
        self.halt_proj = nn.Linear(hidden_size, 1).to(device=dev, dtype=dt)
        # Initialize bias mildly negative (~ -1.0) so initial exit probs are non-degenerate (~0.27/step).
        nn.init.normal_(self.halt_proj.weight, std=0.02)
        nn.init.constant_(self.halt_proj.bias, -1.0)

    @property
    def config(self):
        return self.base_model.config

    @property
    def _inner(self):
        return self.base_model.model

    @property
    def _is_qwen3_5(self) -> bool:
        mtype = str(getattr(self._inner.config, "model_type", "")).lower()
        return "qwen3_5" in mtype

    def _make_slice_cache(self, layer_offset: int, layer_count: int) -> _SliceDynamicCache:
        layer_types = getattr(self._inner.config, "layer_types", None) or [
            "full_attention"
        ] * len(self._inner.layers)
        attn_indices = [
            layer_offset + i
            for i in range(layer_count)
            if (layer_offset + i) < len(layer_types) and layer_types[layer_offset + i] != "linear_attention"
        ]
        anchor = attn_indices[0] if attn_indices else None
        return _SliceDynamicCache(self._inner.config, anchor_attn_idx=anchor)

    def _layer_slices(self):
        p = self.rcfg.prelude_layers
        c = self.rcfg.core_layers
        layers = self._inner.layers
        return layers[:p], layers[p : p + c], layers[p + c :]

    def _build_masks_and_pos(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        past_key_values=None,
    ):
        inner = self._inner
        if position_ids is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            if attention_mask is not None and attention_mask.ndim == 2 and past_seen == 0:
                # Handle left-padded batches cleanly so position_ids start at 0 for first real token.
                pos = attention_mask.long().cumsum(-1) - 1
                pos.masked_fill_(attention_mask == 0, 0)
                position_ids = pos
            else:
                position_ids = (
                    torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
                ).unsqueeze(0)

        text_pos = position_ids[0] if position_ids.ndim == 3 else position_ids
        mask_kwargs = {
            "config": inner.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": text_pos,
        }
        causal_mask_mapping: dict[str, torch.Tensor | None] = {
            "full_attention": create_causal_mask(**mask_kwargs)
        }
        if getattr(inner, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        if self._is_qwen3_5:
            if create_recurrent_attention_mask is not None:
                causal_mask_mapping["linear_attention"] = create_recurrent_attention_mask(**mask_kwargs)
            else:
                causal_mask_mapping["linear_attention"] = None
            if text_pos.ndim == 2:
                rope_pos = text_pos[None, ...].expand(3, -1, -1)
            elif position_ids.shape[0] == 4:
                rope_pos = position_ids[1:]
            else:
                rope_pos = position_ids
            position_embeddings = inner.rotary_emb(inputs_embeds, rope_pos)
            return causal_mask_mapping, text_pos, position_embeddings

        position_embeddings = inner.rotary_emb(inputs_embeds, text_pos)
        return causal_mask_mapping, text_pos, position_embeddings

    def _run_layers(
        self,
        layer_slice,
        layer_offset: int,
        hidden_states: torch.Tensor,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.LongTensor,
        past_key_values=None,
        use_cache: bool = False,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        layer_types = getattr(self._inner.config, "layer_types", None) or [
            "full_attention"
        ] * len(self._inner.layers)
        h = hidden_states
        for rel_idx, layer in enumerate(layer_slice):
            mask = causal_mask_mapping[layer_types[layer_offset + rel_idx]]
            if use_checkpoint and self.training and torch.is_grad_enabled():
                h = checkpoint(
                    lambda hs, lyr=layer, m=mask: lyr(
                        hs,
                        attention_mask=m,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        past_key_values=None,
                        use_cache=False,
                    ),
                    h,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    h,
                    attention_mask=mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                )
        return h

    def _apply_core_step(
        self,
        h_prev: torch.Tensor,
        h0: torch.Tensor,
        step_idx: int,
        core_layers,
        core_offset: int,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """Execute one shared Core pass (step_idx in 0..max_loops-1)."""
        use_ckpt = self.rcfg.gradient_checkpointing
        if step_idx == 0:
            return self._run_layers(
                core_layers,
                core_offset,
                h0,
                causal_mask_mapping,
                position_embeddings,
                position_ids,
                use_checkpoint=use_ckpt,
            )

        step_idx_c = min(step_idx, self.loop_step_embed.weight.shape[0] - 1)
        gate_idx_c = min(step_idx - 1, self.loop_gates.shape[0] - 1)
        step_vec = self.loop_step_embed.weight[step_idx_c].view(1, 1, -1)
        core_in = h_prev + self.input_inject(self.loop_norm(h0)) + step_vec
        h_cand = self._run_layers(
            core_layers,
            core_offset,
            core_in,
            causal_mask_mapping,
            position_embeddings,
            position_ids,
            use_checkpoint=use_ckpt,
        )
        gamma = torch.tanh(self.loop_gates[gate_idx_c])
        return h_prev + gamma * (h_cand - h_prev)

    def _compute_exit_probs(self, h_states: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-loop exit probabilities p_t [B, S, T] and expected depth [B, S]."""
        t_max = len(h_states)
        lambdas: list[torch.Tensor] = []
        for t_idx, h_t in enumerate(h_states):
            if t_idx < t_max - 1:
                lam_t = torch.sigmoid(self.halt_proj(self.halt_norm(h_t)).float()).squeeze(-1)
            else:
                lam_t = torch.ones(h_t.shape[:2], device=h_t.device, dtype=torch.float32)
            lambdas.append(lam_t)

        exit_probs: list[torch.Tensor] = []
        surv = torch.ones_like(lambdas[0])
        for t_idx, lam_t in enumerate(lambdas):
            if t_idx == t_max - 1:
                p_t = surv
            else:
                p_t = surv * lam_t
                surv = surv * (1.0 - lam_t)
            exit_probs.append(p_t)

        probs = torch.stack(exit_probs, dim=-1)  # [B, S, T]
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        depths = torch.arange(1, t_max + 1, device=probs.device, dtype=torch.float32).view(1, 1, t_max)
        expected_depth = (probs * depths).sum(dim=-1)
        return probs, expected_depth

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        loop_labels: torch.LongTensor | None = None,
        num_loops: int | None = None,
        return_hidden_states: bool = False,
        allow_extrapolate: bool = False,
    ) -> dict[str, Any]:
        prelude, core, coda = self._layer_slices()
        p_len = self.rcfg.prelude_layers
        c_len = self.rcfg.core_layers

        inputs_embeds = self._inner.embed_tokens(input_ids)
        causal_mask_mapping, position_ids, position_embeddings = self._build_masks_and_pos(
            inputs_embeds, attention_mask, position_ids
        )

        h0 = self._run_layers(
            prelude,
            0,
            inputs_embeds,
            causal_mask_mapping,
            position_embeddings,
            position_ids,
            use_checkpoint=self.rcfg.gradient_checkpointing,
        )

        if num_loops is None:
            t_run = self.rcfg.max_loops
        elif allow_extrapolate:
            t_run = max(1, int(num_loops))
        else:
            t_run = max(1, min(int(num_loops), self.rcfg.max_loops))
        h_states: list[torch.Tensor] = []
        h_cur = h0
        for step_idx in range(t_run):
            h_cur = self._apply_core_step(
                h_cur,
                h0,
                step_idx,
                core,
                p_len,
                causal_mask_mapping,
                position_embeddings,
                position_ids,
            )
            h_states.append(h_cur)

        if num_loops is not None and labels is None:
            coda_out = self._run_layers(
                coda,
                p_len + c_len,
                h_states[-1],
                causal_mask_mapping,
                position_embeddings,
                position_ids,
                use_checkpoint=False,
            )
            logits = self.base_model.lm_head(self._inner.norm(coda_out))
            return {"logits": logits, "executed_loops": t_run}

        probs, expected_depth = self._compute_exit_probs(h_states)
        logits_per_loop: list[torch.Tensor] = []
        for h_t in h_states:
            coda_out = self._run_layers(
                coda,
                p_len + c_len,
                h_t,
                causal_mask_mapping,
                position_embeddings,
                position_ids,
                use_checkpoint=self.rcfg.gradient_checkpointing,
            )
            logits_per_loop.append(self.base_model.lm_head(self._inner.norm(coda_out)))

        if labels is None:
            out_no_lbl: dict[str, Any] = {
                "logits": logits_per_loop[-1],
                "logits_per_loop": logits_per_loop,
                "exit_probs": probs,
                "expected_depth": expected_depth,
            }
            if return_hidden_states:
                out_no_lbl["hidden_states_per_loop"] = [h.detach() for h in h_states]
            return out_no_lbl

        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels != -100
        valid_count = valid_mask.sum().clamp(min=1)

        ce_per_token_loops: list[torch.Tensor] = []
        ce_means: list[float] = []
        for logits_t in logits_per_loop:
            shift_logits = logits_t[:, :-1, :].contiguous()
            tok_ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.shape)
            ce_per_token_loops.append(tok_ce)
            ce_means.append(float((tok_ce.sum() / valid_count).detach().cpu().item()))

        ce_final_stack = torch.stack(ce_per_token_loops, dim=-1)  # [B, S-1, T]
        shift_probs = probs[:, :-1, :]
        expected_tok_ce = (shift_probs * ce_final_stack).sum(dim=-1)
        expected_ce = expected_tok_ce.sum() / valid_count
        final_ce = ce_final_stack[..., -1].sum() / valid_count

        # Regularization over all non-padding tokens (and track prompt vs answer depth separately).
        if attention_mask is not None:
            nonpad_mask = attention_mask[:, :-1].bool()
        else:
            nonpad_mask = torch.ones_like(valid_mask)

        shift_depth = expected_depth[:, :-1]
        active_probs = shift_probs[valid_mask] if valid_mask.any() else shift_probs.reshape(-1, t_run)
        prior = _geometric_prior(t_run, self.rcfg.target_mean_depth, active_probs.device).unsqueeze(0)
        mean_probs = active_probs.mean(dim=0, keepdim=True).clamp(min=1e-8)
        kl_loss = (mean_probs * (mean_probs.log() - prior.log())).sum()

        ponder_loss = shift_depth[nonpad_mask].mean() if nonpad_mask.any() else shift_depth.mean()

        pls_ce_val: float | None = None
        if loop_labels is not None and loop_labels.shape[1] >= t_run:
            pls_losses: list[torch.Tensor] = []
            for t_idx in range(t_run):
                shift_loop_t = loop_labels[:, t_idx, 1:].contiguous()
                loop_logits_t = logits_per_loop[t_idx][:, :-1, :].contiguous()
                tok_pls = F.cross_entropy(
                    loop_logits_t.view(-1, loop_logits_t.shape[-1]),
                    shift_loop_t.view(-1),
                    ignore_index=-100,
                    reduction="none",
                )
                l_count = (shift_loop_t != -100).sum().clamp(min=1)
                pls_losses.append(tok_pls.sum() / l_count)
            pls_ce = torch.stack(pls_losses).mean()
            pls_ce_val = float(pls_ce.detach().cpu().item())
            expected_ce_halt = (shift_probs * ce_final_stack.detach()).sum(dim=-1).sum() / valid_count
            total_loss = (
                pls_ce
                + self.rcfg.deep_supervision_weight * final_ce
                + expected_ce_halt
                + self.rcfg.kl_weight * kl_loss
                + self.rcfg.ponder_weight * ponder_loss
            )
        else:
            total_loss = (
                expected_ce
                + self.rcfg.deep_supervision_weight * final_ce
                + self.rcfg.kl_weight * kl_loss
                + self.rcfg.ponder_weight * ponder_loss
            )

        halt_entropy = float(
            (-(active_probs.clamp(min=1e-8) * active_probs.clamp(min=1e-8).log()).sum(dim=-1).mean())
            .detach()
            .cpu()
            .item()
        )
        ans_depth = float(shift_depth[valid_mask].mean().detach().cpu().item()) if valid_mask.any() else 1.0
        prompt_only = nonpad_mask & (~valid_mask)
        prompt_depth = float(shift_depth[prompt_only].mean().detach().cpu().item()) if prompt_only.any() else ans_depth

        out_dict: dict[str, Any] = {
            "loss": total_loss,
            "expected_ce": float(expected_ce.detach().cpu().item()),
            "ce_per_loop": ce_means,
            "mean_depth": float(ponder_loss.detach().cpu().item()),
            "answer_mean_depth": ans_depth,
            "prompt_mean_depth": prompt_depth,
            "halt_entropy": halt_entropy,
            "exit_probs_mean": [round(float(x), 4) for x in active_probs.mean(dim=0).detach().cpu().tolist()],
        }
        if pls_ce_val is not None:
            out_dict["pls_ce"] = pls_ce_val
        return out_dict

    @torch.no_grad()
    def generate_adaptive(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 24,
        halt_threshold: float = 0.8,
        fixed_loops: int | None = None,
        eos_token_id: int | None = None,
        stop_substrings: tuple[str, ...] | None = None,
        tokenizer=None,
        allow_extrapolate: bool = False,
    ) -> dict[str, Any]:
        """Greedy decoding with real per-token early halting of the shared Recurrent Core."""
        if input_ids.shape[0] != 1:
            raise ValueError("generate_adaptive currently expects batch_size=1 for exact per-token early stopping.")

        was_training = self.training
        self.eval()
        prelude, core, coda = self._layer_slices()
        p_len = self.rcfg.prelude_layers
        c_len = self.rcfg.core_layers
        t_max = self.rcfg.max_loops

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        # Prefill through Prelude (cached for fast incremental decode).
        prelude_cache = self._make_slice_cache(0, p_len)
        coda_cache = self._make_slice_cache(p_len + c_len, len(coda))

        embeds = self._inner.embed_tokens(input_ids)
        masks, pos_ids, pos_emb = self._build_masks_and_pos(embeds, attention_mask, None, past_key_values=None)
        h0_hist = self._run_layers(
            prelude, 0, embeds, masks, pos_emb, pos_ids, past_key_values=prelude_cache, use_cache=True
        )
        prelude_cache.record_tokens(input_ids.shape[1])

        # Prefill Core with per-loop KV/recurrent caches so decode runs O(1) per token per loop.
        if fixed_loops is None:
            t_prefill = t_max
        elif allow_extrapolate:
            t_prefill = max(1, int(fixed_loops))
        else:
            t_prefill = max(1, min(int(fixed_loops), t_max))
        core_caches = [self._make_slice_cache(p_len, c_len) for _ in range(t_prefill)]
        core_cache_lens = [0] * t_prefill
        h_loop_hist: list[torch.Tensor] = []
        h_cur = h0_hist
        for s_idx in range(t_prefill):
            if s_idx == 0:
                core_in_p = h0_hist
                h_cur = self._run_layers(
                    core, p_len, core_in_p, masks, pos_emb, pos_ids, past_key_values=core_caches[0], use_cache=True
                )
            else:
                s_emb_idx = min(s_idx, self.loop_step_embed.weight.shape[0] - 1)
                g_idx = min(s_idx - 1, self.loop_gates.shape[0] - 1)
                step_vec = self.loop_step_embed.weight[s_emb_idx].view(1, 1, -1)
                core_in_p = h_cur + self.input_inject(self.loop_norm(h0_hist)) + step_vec
                h_cand = self._run_layers(
                    core, p_len, core_in_p, masks, pos_emb, pos_ids, past_key_values=core_caches[s_idx], use_cache=True
                )
                gamma = torch.tanh(self.loop_gates[g_idx])
                h_cur = h_cur + gamma * (h_cand - h_cur)
            core_caches[s_idx].record_tokens(input_ids.shape[1])
            core_cache_lens[s_idx] = input_ids.shape[1]
            h_loop_hist.append(h_cur)

        # Pick exit depth per prompt token cleanly.
        if fixed_loops is not None:
            h_prefill_final = h_loop_hist[t_prefill - 1]
            prompt_depths = [t_prefill] * input_ids.shape[1]
        else:
            probs_p, _ = self._compute_exit_probs(h_loop_hist)
            cum_p = probs_p.cumsum(dim=-1)
            halted = cum_p >= halt_threshold
            first_halt = halted.float().argmax(dim=-1)  # 0-based
            no_halt = ~halted.any(dim=-1)
            first_halt = torch.where(no_halt, torch.full_like(first_halt, t_max - 1), first_halt)
            stacked = torch.stack(h_loop_hist, dim=2)  # [1, S, T, H]
            gather_idx = first_halt.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, stacked.shape[-1])
            h_prefill_final = stacked.gather(2, gather_idx).squeeze(2)
            prompt_depths = [int(x) + 1 for x in first_halt[0].tolist()]

        coda_out = self._run_layers(
            coda,
            p_len + c_len,
            h_prefill_final,
            masks,
            pos_emb,
            pos_ids,
            past_key_values=coda_cache,
            use_cache=True,
        )
        coda_cache.record_tokens(input_ids.shape[1])
        next_logits = self.base_model.lm_head(self._inner.norm(coda_out[:, -1:, :]))
        next_tok = next_logits[:, -1, :].argmax(dim=-1, keepdim=True)

        generated_ids: list[int] = [int(next_tok.item())]
        gen_depths: list[int] = [prompt_depths[-1]]

        # Decode loop: Prelude, Coda, AND each active Core loop advance by ONLY 1 token (with lazy cache catch-up)!
        for _ in range(max(0, max_new_tokens - 1)):
            if eos_token_id is not None and generated_ids[-1] == eos_token_id:
                break
            if tokenizer is not None and stop_substrings:
                dec = tokenizer.decode(generated_ids, skip_special_tokens=True)
                if any(tag in dec for tag in stop_substrings):
                    break

            tok_emb = self._inner.embed_tokens(next_tok)
            past_len = prelude_cache.get_seq_length()
            step_pos = torch.tensor([[past_len]], device=tok_emb.device, dtype=torch.long)
            step_attn = torch.ones((1, past_len + 1), device=tok_emb.device, dtype=attention_mask.dtype)
            step_masks, step_pos_ids, step_pos_emb = self._build_masks_and_pos(
                tok_emb, step_attn, step_pos, past_key_values=prelude_cache
            )
            h0_step = self._run_layers(
                prelude,
                0,
                tok_emb,
                step_masks,
                step_pos_emb,
                step_pos_ids,
                past_key_values=prelude_cache,
                use_cache=True,
            )
            prelude_cache.record_tokens(1)
            h0_hist = torch.cat([h0_hist, h0_step], dim=1)

            if fixed_loops is None:
                t_limit = t_max
            elif allow_extrapolate:
                t_limit = max(1, int(fixed_loops))
            else:
                t_limit = max(1, min(int(fixed_loops), t_max))

            while len(core_caches) < t_limit:
                core_caches.append(self._make_slice_cache(p_len, c_len))
                core_cache_lens.append(0)
            while len(h_loop_hist) < t_limit:
                h_loop_hist.append(h_loop_hist[-1].clone())

            surv = 1.0
            cum_prob = 0.0
            chosen_h_step: torch.Tensor | None = None
            executed_t = 0
            inj_h0_step = self.input_inject(self.loop_norm(h0_step))
            h_prev_step = h0_step

            for s_idx in range(t_limit):
                executed_t = s_idx + 1
                c_cache = core_caches[s_idx]
                if s_idx == 0:
                    # Catch-up should never happen for s_idx==0, kept safe
                    step_out = self._run_layers(
                        core,
                        p_len,
                        h0_step,
                        step_masks,
                        step_pos_emb,
                        step_pos_ids,
                        past_key_values=c_cache,
                        use_cache=True,
                    )
                    c_cache.record_tokens(1)
                    core_cache_lens[0] += 1
                else:
                    s_emb_idx = min(s_idx, self.loop_step_embed.weight.shape[0] - 1)
                    g_idx = min(s_idx - 1, self.loop_gates.shape[0] - 1)
                    step_vec = self.loop_step_embed.weight[s_emb_idx].view(1, 1, -1)

                    # Lazily advance c_cache for any earlier tokens that halted before loop s_idx
                    cached_len = core_cache_lens[s_idx]
                    if cached_len < past_len:
                        miss_prev = h_loop_hist[s_idx - 1][:, cached_len:past_len, :]
                        miss_h0 = h0_hist[:, cached_len:past_len, :]
                        miss_in = miss_prev + self.input_inject(self.loop_norm(miss_h0)) + step_vec
                        miss_pos = torch.arange(cached_len, past_len, device=tok_emb.device, dtype=torch.long).unsqueeze(0)
                        miss_attn = torch.ones((1, past_len), device=tok_emb.device, dtype=attention_mask.dtype)
                        miss_masks, miss_pos_ids, miss_pos_emb = self._build_masks_and_pos(
                            miss_in, miss_attn, miss_pos, past_key_values=c_cache
                        )
                        _ = self._run_layers(
                            core,
                            p_len,
                            miss_in,
                            miss_masks,
                            miss_pos_emb,
                            miss_pos_ids,
                            past_key_values=c_cache,
                            use_cache=True,
                        )
                        c_cache.record_tokens(past_len - cached_len)
                        core_cache_lens[s_idx] = past_len

                    core_in_step = h_prev_step + inj_h0_step + step_vec
                    c_masks, c_pos_ids, c_pos_emb = self._build_masks_and_pos(
                        core_in_step, step_attn, step_pos, past_key_values=c_cache
                    )
                    h_cand_step = self._run_layers(
                        core,
                        p_len,
                        core_in_step,
                        c_masks,
                        c_pos_emb,
                        c_pos_ids,
                        past_key_values=c_cache,
                        use_cache=True,
                    )
                    c_cache.record_tokens(1)
                    core_cache_lens[s_idx] += 1
                    gamma = torch.tanh(self.loop_gates[g_idx])
                    step_out = h_prev_step + gamma * (h_cand_step - h_prev_step)

                h_prev_step = step_out
                if h_loop_hist[s_idx].shape[1] <= past_len:
                    h_loop_hist[s_idx] = torch.cat([h_loop_hist[s_idx], step_out], dim=1)
                else:
                    h_loop_hist[s_idx][:, -1:, :] = step_out

                chosen_h_step = step_out
                if fixed_loops is None:
                    if s_idx < t_max - 1:
                        lam = float(torch.sigmoid(self.halt_proj(self.halt_norm(chosen_h_step)).float()).item())
                    else:
                        lam = 1.0
                    cum_prob += surv * lam
                    surv *= 1.0 - lam
                    if cum_prob >= halt_threshold or executed_t == t_limit:
                        for rem in range(s_idx + 1, t_max):
                            if len(h_loop_hist) <= rem:
                                h_loop_hist.append(torch.cat([h_loop_hist[rem - 1][:, :-1, :], chosen_h_step], dim=1))
                            elif h_loop_hist[rem].shape[1] <= past_len:
                                h_loop_hist[rem] = torch.cat([h_loop_hist[rem], chosen_h_step], dim=1)
                            else:
                                h_loop_hist[rem][:, -1:, :] = chosen_h_step
                        break

            coda_step_masks, coda_pos_ids, coda_pos_emb = self._build_masks_and_pos(
                chosen_h_step, step_attn, step_pos, past_key_values=coda_cache
            )
            coda_step = self._run_layers(
                coda,
                p_len + c_len,
                chosen_h_step,
                coda_step_masks,
                coda_pos_emb,
                coda_pos_ids,
                past_key_values=coda_cache,
                use_cache=True,
            )
            coda_cache.record_tokens(1)
            next_logits = self.base_model.lm_head(self._inner.norm(coda_step))
            next_tok = next_logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated_ids.append(int(next_tok.item()))
            gen_depths.append(executed_t)

        if was_training:
            self.train()

        return {
            "generated_ids": generated_ids,
            "token_depths": gen_depths,
            "prompt_depths": prompt_depths,
            "mean_gen_depth": sum(gen_depths) / float(max(1, len(gen_depths))),
        }

    @torch.no_grad()
    def sample_adaptive_rollout(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        eos_token_id: int | None = None,
        stop_substrings: tuple[str, ...] = ("</answer>", "</search>", "<abstain/>"),
        tokenizer=None,
    ) -> dict[str, Any]:
        """Stochastic policy rollout (tokens + Bernoulli exit decisions) for GRPO replay."""
        if input_ids.shape[0] != 1:
            raise ValueError("sample_adaptive_rollout expects batch_size=1.")
        was_training = self.training
        self.eval()

        prelude, core, coda = self._layer_slices()
        p_len = self.rcfg.prelude_layers
        c_len = self.rcfg.core_layers
        t_max = self.rcfg.max_loops
        temp = max(1e-3, float(temperature))

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        prelude_cache = self._make_slice_cache(0, p_len)
        coda_cache = self._make_slice_cache(p_len + c_len, len(coda))
        core_caches = [self._make_slice_cache(p_len, c_len) for _ in range(t_max)]
        core_cache_lens = [0] * t_max

        embeds = self._inner.embed_tokens(input_ids)
        masks, pos_ids, pos_emb = self._build_masks_and_pos(embeds, attention_mask, None, past_key_values=None)
        h0_hist = self._run_layers(
            prelude, 0, embeds, masks, pos_emb, pos_ids, past_key_values=prelude_cache, use_cache=True
        )
        prelude_cache.record_tokens(input_ids.shape[1])

        # Prompt positions 0..P-2 stay at depth 1 (frozen) so trajectory replay is bit-identical.
        seq0 = self._run_layers(
            core, p_len, h0_hist, masks, pos_emb, pos_ids, past_key_values=core_caches[0], use_cache=True
        )
        core_caches[0].record_tokens(input_ids.shape[1])
        core_cache_lens[0] = input_ids.shape[1]
        h_loop_hist: list[torch.Tensor] = [seq0]
        frozen_prefix = seq0[:, :-1, :]
        h_cur_seq = seq0
        for s_idx in range(1, t_max):
            h_prev_full = torch.cat([frozen_prefix, h_cur_seq[:, -1:, :]], dim=1)
            step_vec = self.loop_step_embed.weight[s_idx].view(1, 1, -1)
            core_in = h_prev_full + self.input_inject(self.loop_norm(h0_hist)) + step_vec
            h_cand = self._run_layers(core, p_len, core_in, masks, pos_emb, pos_ids)
            gamma = torch.tanh(self.loop_gates[s_idx - 1])
            h_next_last = h_cur_seq[:, -1:, :] + gamma * (h_cand[:, -1:, :] - h_cur_seq[:, -1:, :])
            h_cur_seq = torch.cat([frozen_prefix, h_next_last], dim=1)
            h_loop_hist.append(h_cur_seq)

        # Sample stochastic exit depth d_0 for prompt position P-1 (generating token 0).
        halt_lp_0 = 0.0
        d_0 = t_max
        chosen_0 = h_loop_hist[-1][:, -1:, :]
        for s_idx in range(t_max):
            step_h = h_loop_hist[s_idx][:, -1:, :]
            if s_idx < t_max - 1:
                lam = torch.sigmoid(self.halt_proj(self.halt_norm(step_h)).float()).clamp(1e-5, 1.0 - 1e-5)
                stop = bool(torch.bernoulli(lam).item() >= 0.5)
                halt_lp_0 += float(torch.log(lam if stop else 1.0 - lam).item())
                if stop:
                    d_0 = s_idx + 1
                    chosen_0 = step_h
                    for rem in range(s_idx + 1, t_max):
                        h_loop_hist[rem] = torch.cat([h_loop_hist[rem][:, :-1, :], chosen_0], dim=1)
                    break
            else:
                d_0 = t_max
                chosen_0 = step_h

        h_prefill_final = torch.cat([frozen_prefix, chosen_0], dim=1)
        coda_out = self._run_layers(
            coda, p_len + c_len, h_prefill_final, masks, pos_emb, pos_ids, past_key_values=coda_cache, use_cache=True
        )
        coda_cache.record_tokens(input_ids.shape[1])
        logits_0 = self.base_model.lm_head(self._inner.norm(coda_out[:, -1:, :])).float().squeeze(0).squeeze(0)
        logp_0 = F.log_softmax(logits_0 / temp, dim=-1)
        next_tok = int(torch.multinomial(logp_0.exp(), num_samples=1).item())

        generated_ids: list[int] = [next_tok]
        gen_depths: list[int] = [d_0]
        old_tok_lps: list[float] = [float(logp_0[next_tok].item())]
        old_halt_lps: list[float] = [halt_lp_0]

        for _ in range(max(0, max_new_tokens - 1)):
            if eos_token_id is not None and generated_ids[-1] == eos_token_id:
                break
            if tokenizer is not None and stop_substrings:
                dec = tokenizer.decode(generated_ids, skip_special_tokens=True)
                if any(tag in dec for tag in stop_substrings):
                    break

            tok_tensor = torch.tensor([[generated_ids[-1]]], device=input_ids.device, dtype=torch.long)
            tok_emb = self._inner.embed_tokens(tok_tensor)
            past_len = prelude_cache.get_seq_length()
            step_pos = torch.tensor([[past_len]], device=tok_emb.device, dtype=torch.long)
            step_attn = torch.ones((1, past_len + 1), device=tok_emb.device, dtype=attention_mask.dtype)
            step_masks, step_pos_ids, step_pos_emb = self._build_masks_and_pos(
                tok_emb, step_attn, step_pos, past_key_values=prelude_cache
            )
            h0_step = self._run_layers(
                prelude, 0, tok_emb, step_masks, step_pos_emb, step_pos_ids, past_key_values=prelude_cache, use_cache=True
            )
            prelude_cache.record_tokens(1)
            h0_hist = torch.cat([h0_hist, h0_step], dim=1)

            halt_lp = 0.0
            executed_t = t_max
            chosen_h_step = h0_step
            inj_h0_step = self.input_inject(self.loop_norm(h0_step))
            h_prev_step = h0_step
            for s_idx in range(t_max):
                executed_t = s_idx + 1
                c_cache = core_caches[s_idx]
                if s_idx == 0:
                    seq_out = self._run_layers(
                        core,
                        p_len,
                        h0_step,
                        step_masks,
                        step_pos_emb,
                        step_pos_ids,
                        past_key_values=c_cache,
                        use_cache=True,
                    )
                    c_cache.record_tokens(1)
                    core_cache_lens[0] += 1
                else:
                    s_emb_idx = min(s_idx, self.loop_step_embed.weight.shape[0] - 1)
                    g_idx = min(s_idx - 1, self.loop_gates.shape[0] - 1)
                    step_vec = self.loop_step_embed.weight[s_emb_idx].view(1, 1, -1)

                    cached_len = core_cache_lens[s_idx]
                    if cached_len < past_len:
                        miss_prev = h_loop_hist[s_idx - 1][:, cached_len:past_len, :]
                        miss_h0 = h0_hist[:, cached_len:past_len, :]
                        miss_in = miss_prev + self.input_inject(self.loop_norm(miss_h0)) + step_vec
                        miss_pos = torch.arange(cached_len, past_len, device=tok_emb.device, dtype=torch.long).unsqueeze(0)
                        miss_attn = torch.ones((1, past_len), device=tok_emb.device, dtype=attention_mask.dtype)
                        miss_masks, miss_pos_ids, miss_pos_emb = self._build_masks_and_pos(
                            miss_in, miss_attn, miss_pos, past_key_values=c_cache
                        )
                        _ = self._run_layers(
                            core,
                            p_len,
                            miss_in,
                            miss_masks,
                            miss_pos_emb,
                            miss_pos_ids,
                            past_key_values=c_cache,
                            use_cache=True,
                        )
                        c_cache.record_tokens(past_len - cached_len)
                        core_cache_lens[s_idx] = past_len

                    core_in_step = h_prev_step + inj_h0_step + step_vec
                    c_masks, c_pos_ids, c_pos_emb = self._build_masks_and_pos(
                        core_in_step, step_attn, step_pos, past_key_values=c_cache
                    )
                    h_cand_step = self._run_layers(
                        core,
                        p_len,
                        core_in_step,
                        c_masks,
                        c_pos_emb,
                        c_pos_ids,
                        past_key_values=c_cache,
                        use_cache=True,
                    )
                    c_cache.record_tokens(1)
                    core_cache_lens[s_idx] += 1
                    gamma = torch.tanh(self.loop_gates[g_idx])
                    seq_out = h_prev_step + gamma * (h_cand_step - h_prev_step)

                h_prev_step = seq_out
                chosen_h_step = seq_out
                if h_loop_hist[s_idx].shape[1] <= past_len:
                    h_loop_hist[s_idx] = torch.cat([h_loop_hist[s_idx], chosen_h_step], dim=1)
                else:
                    h_loop_hist[s_idx][:, -1:, :] = chosen_h_step

                if s_idx < t_max - 1:
                    lam = torch.sigmoid(self.halt_proj(self.halt_norm(chosen_h_step)).float()).clamp(1e-5, 1.0 - 1e-5)
                    stop = bool(torch.bernoulli(lam).item() >= 0.5)
                    halt_lp += float(torch.log(lam if stop else 1.0 - lam).item())
                    if stop:
                        for rem in range(s_idx + 1, t_max):
                            if h_loop_hist[rem].shape[1] <= past_len:
                                h_loop_hist[rem] = torch.cat([h_loop_hist[rem], chosen_h_step], dim=1)
                            else:
                                h_loop_hist[rem][:, -1:, :] = chosen_h_step
                        break

            coda_step_masks, coda_pos_ids, coda_pos_emb = self._build_masks_and_pos(
                chosen_h_step, step_attn, step_pos, past_key_values=coda_cache
            )
            coda_step = self._run_layers(
                coda,
                p_len + c_len,
                chosen_h_step,
                coda_step_masks,
                coda_pos_emb,
                coda_pos_ids,
                past_key_values=coda_cache,
                use_cache=True,
            )
            coda_cache.record_tokens(1)
            step_logits = self.base_model.lm_head(self._inner.norm(coda_step)).float().squeeze(0).squeeze(0)
            step_logp = F.log_softmax(step_logits / temp, dim=-1)
            sampled_tok = int(torch.multinomial(step_logp.exp(), num_samples=1).item())

            generated_ids.append(sampled_tok)
            gen_depths.append(executed_t)
            old_tok_lps.append(float(step_logp[sampled_tok].item()))
            old_halt_lps.append(halt_lp)

        if was_training:
            self.train()

        return {
            "generated_ids": generated_ids,
            "token_depths": gen_depths,
            "old_token_logprobs": old_tok_lps,
            "old_halt_logprobs": old_halt_lps,
            "mean_gen_depth": sum(gen_depths) / float(max(1, len(gen_depths))),
            "peak_gen_depth": max(gen_depths) if gen_depths else 1,
        }

    def score_rollout_trajectory(
        self,
        prompt_ids: torch.LongTensor,
        generated_ids: list[int] | torch.LongTensor,
        token_depths: list[int],
        temperature: float = 0.8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single vectorized pass replaying exact per-token halted depths for GRPO ratios."""
        if prompt_ids.shape[0] != 1:
            raise ValueError("score_rollout_trajectory expects batch_size=1.")
        p_len_seq = int(prompt_ids.shape[1])
        k_len = len(generated_ids) if isinstance(generated_ids, list) else int(generated_ids.numel())
        if k_len == 0 or len(token_depths) != k_len:
            raise ValueError("generated_ids and token_depths must be non-empty and match in length.")

        gen_tensor = (
            torch.tensor(generated_ids, device=prompt_ids.device, dtype=torch.long).unsqueeze(0)
            if isinstance(generated_ids, list)
            else generated_ids.to(prompt_ids.device).view(1, k_len)
        )
        full_ids = torch.cat([prompt_ids, gen_tensor], dim=1)
        attn_mask = torch.ones_like(full_ids)
        pos_depths = torch.tensor(
            [1] * max(0, p_len_seq - 1) + [int(d) for d in token_depths] + [1],
            device=prompt_ids.device,
            dtype=torch.long,
        ).view(1, -1, 1)

        prelude, core, coda = self._layer_slices()
        p_len = self.rcfg.prelude_layers
        c_len = self.rcfg.core_layers
        t_max = self.rcfg.max_loops
        temp = max(1e-3, float(temperature))

        embeds = self._inner.embed_tokens(full_ids)
        masks, pos_ids, pos_emb = self._build_masks_and_pos(embeds, attn_mask, None)
        h0 = self._run_layers(
            prelude, 0, embeds, masks, pos_emb, pos_ids, use_checkpoint=self.rcfg.gradient_checkpointing
        )

        h_cur = self._run_layers(
            core, p_len, h0, masks, pos_emb, pos_ids, use_checkpoint=self.rcfg.gradient_checkpointing
        )
        gen_start = p_len_seq - 1
        gen_end = gen_start + k_len
        lam_list: list[torch.Tensor] = []
        if t_max > 1:
            lam_list.append(
                torch.sigmoid(self.halt_proj(self.halt_norm(h_cur[:, gen_start:gen_end, :])).float()).clamp(
                    1e-5, 1.0 - 1e-5
                ).squeeze(-1).squeeze(0)
            )

        for s_idx in range(1, t_max):
            step_vec = self.loop_step_embed.weight[s_idx].view(1, 1, -1)
            core_in = h_cur + self.input_inject(self.loop_norm(h0)) + step_vec
            h_cand = self._run_layers(
                core, p_len, core_in, masks, pos_emb, pos_ids, use_checkpoint=self.rcfg.gradient_checkpointing
            )
            gamma = torch.tanh(self.loop_gates[s_idx - 1])
            h_next = h_cur + gamma * (h_cand - h_cur)
            active = pos_depths > s_idx
            h_cur = torch.where(active, h_next, h_cur)
            if s_idx < t_max - 1:
                lam_list.append(
                    torch.sigmoid(self.halt_proj(self.halt_norm(h_cur[:, gen_start:gen_end, :])).float()).clamp(
                        1e-5, 1.0 - 1e-5
                    ).squeeze(-1).squeeze(0)
                )

        coda_out = self._run_layers(
            coda, p_len + c_len, h_cur, masks, pos_emb, pos_ids, use_checkpoint=self.rcfg.gradient_checkpointing
        )
        coda_gen = self._inner.norm(coda_out[:, gen_start:gen_end, :]).squeeze(0)  # [K, H]
        chunk_size = 64
        tok_lp_chunks: list[torch.Tensor] = []
        ent_chunks: list[torch.Tensor] = []
        use_ckpt = self.training and torch.is_grad_enabled()

        def _score_chunk(h_slice: torch.Tensor, ids_slice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits_c = self.base_model.lm_head(h_slice).float()
            lps_c = F.log_softmax(logits_c / temp, dim=-1)
            ent_c = -(lps_c.exp() * lps_c).sum(dim=-1)
            tok_c = lps_c.gather(-1, ids_slice.view(-1, 1)).squeeze(-1)
            return tok_c, ent_c

        for cs in range(0, k_len, chunk_size):
            ce = min(k_len, cs + chunk_size)
            h_sl = coda_gen[cs:ce]
            ids_sl = gen_tensor[0, cs:ce]
            if use_ckpt:
                tok_c, ent_c = checkpoint(_score_chunk, h_sl, ids_sl, use_reentrant=False)
            else:
                tok_c, ent_c = _score_chunk(h_sl, ids_sl)
            tok_lp_chunks.append(tok_c)
            ent_chunks.append(ent_c)

        new_tok_lps = torch.cat(tok_lp_chunks, dim=0)
        tok_entropy = torch.cat(ent_chunks, dim=0)

        if lam_list:
            lam_mat = torch.stack(lam_list, dim=-1)  # [K, T-1]
            depths_t = torch.tensor(token_depths, device=lam_mat.device, dtype=torch.long)
            new_halt_parts = []
            for k_idx in range(k_len):
                d_k = int(depths_t[k_idx].item())
                lp = torch.zeros((), device=lam_mat.device, dtype=torch.float32)
                for s_idx in range(min(d_k - 1, t_max - 1)):
                    lp = lp + torch.log(1.0 - lam_mat[k_idx, s_idx])
                if d_k < t_max:
                    lp = lp + torch.log(lam_mat[k_idx, d_k - 1])
                new_halt_parts.append(lp)
            new_halt_lps = torch.stack(new_halt_parts, dim=0)
        else:
            new_halt_lps = torch.zeros(k_len, device=new_tok_lps.device, dtype=torch.float32)

        return new_tok_lps, new_halt_lps, tok_entropy

    def estimate_forward_flops_per_token(self, executed_loops: float) -> float:
        """Estimate forward MACs*2 FLOPs per token for Prelude + T*Core + Coda (ignoring quadratic attn)."""
        prelude, core, coda = self._layer_slices()

        def _layer_flops(layer) -> float:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "q_proj"):
                attn_f = 2.0 * (
                    attn.q_proj.in_features * attn.q_proj.out_features
                    + attn.k_proj.in_features * attn.k_proj.out_features
                    + attn.v_proj.in_features * attn.v_proj.out_features
                    + attn.o_proj.in_features * attn.o_proj.out_features
                )
            else:
                # Approximate linear-attention / mixer cost cleanly when self_attn is absent
                attn_f = sum(2.0 * p.numel() for n, p in layer.named_parameters() if "mlp." not in n)
            mlp = layer.mlp
            m_f = 2.0 * (
                mlp.gate_proj.in_features * mlp.gate_proj.out_features
                + mlp.up_proj.in_features * mlp.up_proj.out_features
                + mlp.down_proj.in_features * mlp.down_proj.out_features
            )
            return attn_f + m_f

        pre_f = sum(_layer_flops(l) for l in prelude)
        core_f = sum(_layer_flops(l) for l in core)
        coda_f = sum(_layer_flops(l) for l in coda)
        return pre_f + float(executed_loops) * core_f + coda_f
