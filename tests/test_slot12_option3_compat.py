"""Unit tests for Slot 12 Option 3: SmolLM3 + RecurrentDepthCausalLM compatibility and tied-weight checkpointing."""

from __future__ import annotations

import torch
from transformers import SmolLM3Config, SmolLM3ForCausalLM

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _build_tiny_smollm3_rec() -> RecurrentDepthCausalLM:
    cfg = SmolLM3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        no_rope_layer_interval=4,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
    )
    base = SmolLM3ForCausalLM(cfg).to(torch.float32)
    rcfg = RecurrentDepthConfig(
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        max_loops=4,
        target_mean_depth=2.2,
        loop_gate_init=0.5,
        gradient_checkpointing=True,
    )
    return RecurrentDepthCausalLM(base, rcfg)


def test_smollm3_recurrent_forward_backward_frozen_embeddings() -> None:
    torch.manual_seed(0)
    rec = _build_tiny_smollm3_rec()
    for nm, pm in rec.named_parameters():
        if "embed_tokens" in nm or "lm_head" in nm:
            pm.requires_grad_(False)

    rec.train()
    input_ids = torch.randint(3, 120, (2, 16), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :6] = -100
    loop_labels = torch.stack([labels] * 4, dim=1)

    out = rec(input_ids=input_ids, attention_mask=attention_mask, labels=labels, loop_labels=loop_labels)
    loss = out["loss"]
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    assert rec.loop_gates.grad is not None and torch.isfinite(rec.loop_gates.grad).all()
    assert rec.halt_proj.weight.grad is not None and torch.isfinite(rec.halt_proj.weight.grad).all()


def test_smollm3_tied_atomic_checkpointer_roundtrip(tmp_path) -> None:
    rec = _build_tiny_smollm3_rec()
    ckpt = AtomicCheckpointer(tmp_path / "ckpts", keep_last=2, keep_best=1)
    saved = ckpt.save(
        step=1,
        model=rec,
        optimizer=None,
        scheduler=None,
        data_cursor=4,
        metrics={"expected_ce": 1.23},
        manifest={"test": True},
        metric_key="expected_ce",
        higher_is_better=False,
    )
    assert (saved / "model.safetensors").exists()

    rec2 = _build_tiny_smollm3_rec()
    restored = ckpt.load(saved, model=rec2, map_location="cpu")
    assert restored["step"] == 1
    assert restored["data_cursor"] == 4


def test_smollm3_recurrent_generate_fixed_and_adaptive() -> None:
    torch.manual_seed(1)
    rec = _build_tiny_smollm3_rec().eval()
    prompt_ids = torch.tensor([[1, 10, 11, 12, 13]], dtype=torch.long)
    attn = torch.ones_like(prompt_ids)

    for k in (1, 2, 4):
        out = rec.generate_adaptive(
            prompt_ids,
            attention_mask=attn,
            max_new_tokens=5,
            fixed_loops=k,
            eos_token_id=2,
        )
        assert len(out["generated_ids"]) >= 1
        assert all(d == k for d in out["token_depths"]), f"Expected depth {k}, got {out['token_depths']}"

    out_ad = rec.generate_adaptive(
        prompt_ids,
        attention_mask=attn,
        max_new_tokens=5,
        halt_threshold=0.75,
        fixed_loops=None,
        eos_token_id=2,
    )
    assert len(out_ad["generated_ids"]) >= 1
    assert all(1 <= d <= 4 for d in out_ad["token_depths"])
