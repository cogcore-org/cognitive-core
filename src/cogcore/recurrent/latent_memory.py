"""PoC 5 (Ideas 2 vs. 4): Latent External-Memory Injection Modules for RecurrentDepthCausalLM."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cogcore.recurrent.model import RecurrentDepthCausalLM


class PreludeMemoryEncoder(nn.Module):
    """Compress retrieved text passages via the shared Prelude layers into M latent vectors (no RoPE on mem slots)."""

    def __init__(self, rec: RecurrentDepthCausalLM, num_slots: int = 16, num_heads: int = 8) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.num_heads = int(num_heads)
        hidden_size = int(rec.config.hidden_size)
        ref = next(rec.parameters())
        dev, dt = ref.device, ref.dtype

        self.slot_queries = nn.Parameter(torch.randn(1, self.num_slots, hidden_size, device=dev, dtype=dt) * 0.02)
        norm_cls = type(rec._inner.norm)
        eps = float(getattr(rec.config, "rms_norm_eps", 1e-6))
        self.mem_norm = norm_cls(hidden_size, eps=eps).to(device=dev, dtype=dt)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=dev, dtype=dt)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=dev, dtype=dt)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=dev, dtype=dt)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=dev, dtype=dt)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02)

    def encode(
        self,
        rec: RecurrentDepthCausalLM,
        mem_input_ids: torch.LongTensor,
        mem_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode tokenized evidence passages [B, L_mem] -> [B, M, H] using shared Prelude."""
        prelude, _, _ = rec._layer_slices()
        embeds = rec._inner.embed_tokens(mem_input_ids)
        masks, pos_ids, pos_emb = rec._build_masks_and_pos(embeds, mem_attention_mask, None)
        h_ev = rec._run_layers(
            prelude, 0, embeds, masks, pos_emb, pos_ids, use_checkpoint=rec.rcfg.gradient_checkpointing
        )
        bsz, seq_len, hidden = h_ev.shape
        head_dim = hidden // self.num_heads
        h_ev_n = self.mem_norm(h_ev)
        q = self.q_proj(self.slot_queries.expand(bsz, -1, -1)).view(bsz, self.num_slots, self.num_heads, head_dim).transpose(1, 2)
        k = self.k_proj(h_ev_n).view(bsz, seq_len, self.num_heads, head_dim).transpose(1, 2)
        v = self.v_proj(h_ev_n).view(bsz, seq_len, self.num_heads, head_dim).transpose(1, 2)
        attn_mask = None
        if mem_attention_mask is not None:
            attn_mask = mem_attention_mask[:, None, None, :].to(dtype=torch.bool)
        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        pooled = pooled.transpose(1, 2).contiguous().view(bsz, self.num_slots, hidden)
        return self.o_proj(pooled)


class _LatentCrossBlock(nn.Module):
    """Zero-W_o initialized cross-attention block (preserves exact T=1 identity while keeping grad on W_o)."""

    def __init__(self, hidden_size: int, norm_cls, eps: float, num_heads: int, device, dtype, max_norm_frac: float | None = None) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = hidden_size // self.num_heads
        self.max_norm_frac = max_norm_frac
        self.norm = norm_cls(hidden_size, eps=eps).to(device=device, dtype=dtype)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=device, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=device, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=device, dtype=dtype)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=device, dtype=dtype)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.normal_(self.v_proj.weight, std=0.02)
        # Per DeepSeek critique: zero-init o_proj ONLY so delta=0 at step 0 while dL/dW_o != 0!
        nn.init.zeros_(self.o_proj.weight)
        self.gate = nn.Parameter(torch.full((1,), 2.0, device=device, dtype=dtype))  # tanh(2.0) ~= 0.964

    def forward(self, h: torch.Tensor, mem_vecs: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = h.shape
        m_len = mem_vecs.shape[1]
        hn = self.norm(h)
        mn = self.norm(mem_vecs)
        q = self.q_proj(hn).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(mn).view(bsz, m_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(mn).view(bsz, m_len, self.num_heads, self.head_dim).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        delta = torch.tanh(self.gate) * self.o_proj(ctx)
        if self.max_norm_frac is not None:
            h_norm = h.detach().float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_norm = delta.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            scale = torch.clamp((self.max_norm_frac * h_norm) / d_norm, max=1.0).to(dtype=delta.dtype)
            delta = delta * scale
        return delta


class _BaseLatentMemoryRecurrentLM(nn.Module):
    """Shared training/decode scaffold injecting latent memory vectors across Core loops."""

    mode_name: str = "latent"

    def __init__(self, rec: RecurrentDepthCausalLM, num_slots: int = 16, num_heads: int = 8) -> None:
        super().__init__()
        self.rec = rec
        self.encoder = PreludeMemoryEncoder(rec, num_slots=num_slots, num_heads=num_heads)
        self.num_slots = int(num_slots)

    @property
    def rcfg(self):
        return self.rec.rcfg

    @property
    def config(self):
        return self.rec.config

    @property
    def base_model(self):
        return self.rec.base_model

    def encode_memory(self, mem_input_ids: torch.LongTensor | None, mem_attention_mask: torch.Tensor | None = None) -> torch.Tensor | None:
        if mem_input_ids is None or mem_input_ids.numel() == 0:
            return None
        return self.encoder.encode(self.rec, mem_input_ids, mem_attention_mask)

    def _run_core_step_with_mem(
        self,
        h_prev: torch.Tensor,
        h0: torch.Tensor,
        step_idx: int,
        core_layers,
        core_offset: int,
        masks,
        pos_emb,
        pos_ids,
        mem_vecs: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        mem_input_ids: torch.LongTensor | None = None,
        mem_attention_mask: torch.Tensor | None = None,
        mem_vecs: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> dict[str, Any]:
        prelude, core, coda = self.rec._layer_slices()
        p_len = self.rec.rcfg.prelude_layers
        c_len = self.rec.rcfg.core_layers

        if mem_vecs is None and mem_input_ids is not None:
            mem_vecs = self.encode_memory(mem_input_ids, mem_attention_mask)

        embeds = self.rec._inner.embed_tokens(input_ids)
        masks, pos_ids, pos_emb = self.rec._build_masks_and_pos(embeds, attention_mask, None)
        h0 = self.rec._run_layers(
            prelude, 0, embeds, masks, pos_emb, pos_ids, use_checkpoint=self.rec.rcfg.gradient_checkpointing
        )

        t_run = self.rec.rcfg.max_loops if num_loops is None else max(1, min(int(num_loops), self.rec.rcfg.max_loops))
        h_states: list[torch.Tensor] = []
        h_cur = h0
        for s_idx in range(t_run):
            h_cur = self._run_core_step_with_mem(h_cur, h0, s_idx, core, p_len, masks, pos_emb, pos_ids, mem_vecs)
            h_states.append(h_cur)

        probs, expected_depth = self.rec._compute_exit_probs(h_states)
        logits_per_loop: list[torch.Tensor] = []
        for h_t in h_states:
            coda_out = self.rec._run_layers(
                coda, p_len + c_len, h_t, masks, pos_emb, pos_ids, use_checkpoint=self.rec.rcfg.gradient_checkpointing
            )
            logits_per_loop.append(self.rec.base_model.lm_head(self.rec._inner.norm(coda_out)))

        if labels is None:
            return {
                "logits": logits_per_loop[-1],
                "logits_per_loop": logits_per_loop,
                "exit_probs": probs,
                "expected_depth": expected_depth,
            }

        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels != -100
        valid_count = valid_mask.sum().clamp(min=1)
        ce_per_loop_t: list[torch.Tensor] = []
        ce_means: list[float] = []
        for l_t in logits_per_loop:
            sh_l = l_t[:, :-1, :].contiguous()
            t_ce = F.cross_entropy(
                sh_l.view(-1, sh_l.shape[-1]), shift_labels.view(-1), ignore_index=-100, reduction="none"
            ).view(shift_labels.shape)
            ce_per_loop_t.append(t_ce)
            ce_means.append(float((t_ce.sum() / valid_count).detach().cpu().item()))

        ce_stack = torch.stack(ce_per_loop_t, dim=-1)
        shift_probs = probs[:, :-1, :]
        expected_ce = (shift_probs * ce_stack).sum(dim=-1).sum() / valid_count
        final_ce = ce_stack[..., -1].sum() / valid_count
        total_loss = expected_ce + self.rec.rcfg.deep_supervision_weight * final_ce
        return {
            "loss": total_loss,
            "expected_ce": float(expected_ce.detach().cpu().item()),
            "ce_per_loop": ce_means,
            "mean_depth": float(expected_depth.mean().detach().cpu().item()),
        }

    @torch.no_grad()
    def generate_with_memory(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        mem_input_ids: torch.LongTensor | None = None,
        mem_attention_mask: torch.Tensor | None = None,
        mem_vecs: torch.Tensor | None = None,
        max_new_tokens: int = 24,
        eos_token_id: int | None = None,
        stop_substrings: tuple[str, ...] = ("</answer>",),
        tokenizer=None,
    ) -> dict[str, Any]:
        """Greedy decoding at full max_loops with cached or fresh latent memory vectors."""
        was_training = self.training
        self.eval()
        if mem_vecs is None and mem_input_ids is not None:
            mem_vecs = self.encode_memory(mem_input_ids, mem_attention_mask)

        cur_ids = input_ids.clone()
        cur_mask = attention_mask.clone() if attention_mask is not None else torch.ones_like(cur_ids)
        gen_ids: list[int] = []
        for _ in range(max_new_tokens):
            out = self.forward(cur_ids, attention_mask=cur_mask, mem_vecs=mem_vecs, labels=None)
            next_tok = out["logits"][:, -1:, :].argmax(dim=-1)
            tok_id = int(next_tok.item())
            gen_ids.append(tok_id)
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones_like(next_tok)], dim=1)
            if eos_token_id is not None and tok_id == eos_token_id:
                break
            if tokenizer is not None and stop_substrings:
                dec = tokenizer.decode(gen_ids, skip_special_tokens=True)
                if any(s in dec for s in stop_substrings):
                    break
        if was_training:
            self.train()
        return {"generated_ids": gen_ids, "mean_gen_depth": float(self.rec.rcfg.max_loops)}


class MidLoopCrossAttnRecurrentLM(_BaseLatentMemoryRecurrentLM):
    """Model B (Idea 2): Injects Prelude-encoded latent memory vectors via per-loop gated cross-attention."""

    mode_name = "mid_loop_cross_attn"

    def __init__(self, rec: RecurrentDepthCausalLM, num_slots: int = 16, num_heads: int = 8) -> None:
        super().__init__(rec, num_slots=num_slots, num_heads=num_heads)
        hidden_size = int(rec.config.hidden_size)
        ref = next(rec.parameters())
        norm_cls = type(rec._inner.norm)
        eps = float(getattr(rec.config, "rms_norm_eps", 1e-6))
        self.loop_xattns = nn.ModuleList(
            [_LatentCrossBlock(hidden_size, norm_cls, eps, num_heads, ref.device, ref.dtype) for _ in range(rec.rcfg.max_loops)]
        )

    def _run_core_step_with_mem(self, h_prev, h0, step_idx, core_layers, core_offset, masks, pos_emb, pos_ids, mem_vecs):
        h_out = self.rec._apply_core_step(h_prev, h0, step_idx, core_layers, core_offset, masks, pos_emb, pos_ids)
        if mem_vecs is not None:
            blk = self.loop_xattns[min(step_idx, len(self.loop_xattns) - 1)]
            h_out = h_out + blk(h_out, mem_vecs)
        return h_out


class PrunedMLPKVSlotRecurrentLM(_BaseLatentMemoryRecurrentLM):
    """Model C (Idea 4): Injects swappable memory KV-slots in parallel after sparse MLP layers (clamped delta)."""

    mode_name = "pruned_mlp_kv_slots"

    def __init__(
        self,
        rec: RecurrentDepthCausalLM,
        num_slots: int = 16,
        num_heads: int = 8,
        inject_stride: int = 4,
    ) -> None:
        super().__init__(rec, num_slots=num_slots, num_heads=num_heads)
        hidden_size = int(rec.config.hidden_size)
        ref = next(rec.parameters())
        norm_cls = type(rec._inner.norm)
        eps = float(getattr(rec.config, "rms_norm_eps", 1e-6))
        self.inject_stride = max(1, int(inject_stride))
        core_len = int(rec.rcfg.core_layers)
        self.hook_indices = [i for i in range(core_len) if (i + 1) % self.inject_stride == 0 or i == core_len - 1]
        self.mlp_slots = nn.ModuleDict(
            {
                str(idx): _LatentCrossBlock(
                    hidden_size, norm_cls, eps, num_heads, ref.device, ref.dtype, max_norm_frac=0.10
                )
                for idx in self.hook_indices
            }
        )

    def _run_core_layers_with_kv_slots(
        self,
        core_layers,
        core_offset: int,
        hidden_states: torch.Tensor,
        masks,
        pos_emb,
        pos_ids,
        mem_vecs: torch.Tensor | None,
    ) -> torch.Tensor:
        layer_types = getattr(self.rec._inner.config, "layer_types", None) or [
            "full_attention"
        ] * len(self.rec._inner.layers)
        h = hidden_states
        use_ckpt = self.rec.rcfg.gradient_checkpointing
        for rel_idx, layer in enumerate(core_layers):
            mask = masks[layer_types[core_offset + rel_idx]]
            if use_ckpt and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                h = checkpoint(
                    lambda hs, lyr=layer, m=mask: lyr(
                        hs, attention_mask=m, position_embeddings=pos_emb, position_ids=pos_ids, past_key_values=None, use_cache=False
                    ),
                    h,
                    use_reentrant=False,
                )
            else:
                h = layer(h, attention_mask=mask, position_embeddings=pos_emb, position_ids=pos_ids, past_key_values=None, use_cache=False)
            key = str(rel_idx)
            if mem_vecs is not None and key in self.mlp_slots:
                h = h + self.mlp_slots[key](h, mem_vecs)
        return h

    def _run_core_step_with_mem(self, h_prev, h0, step_idx, core_layers, core_offset, masks, pos_emb, pos_ids, mem_vecs):
        if step_idx == 0:
            return self._run_core_layers_with_kv_slots(core_layers, core_offset, h0, masks, pos_emb, pos_ids, mem_vecs)
        step_vec = self.rec.loop_step_embed.weight[min(step_idx, self.rec.loop_step_embed.weight.shape[0] - 1)].view(1, 1, -1)
        core_in = h_prev + self.rec.input_inject(self.rec.loop_norm(h0)) + step_vec
        h_cand = self._run_core_layers_with_kv_slots(core_layers, core_offset, core_in, masks, pos_emb, pos_ids, mem_vecs)
        gamma = torch.tanh(self.rec.loop_gates[min(step_idx - 1, self.rec.loop_gates.shape[0] - 1)])
        return h_prev + gamma * (h_cand - h_prev)
