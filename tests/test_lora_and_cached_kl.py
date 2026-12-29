"""Unit tests for zero-param-grad Taylor scoring, pure-PyTorch LoRA merge, and cached top-K KL healing."""

from __future__ import annotations

from pathlib import Path

import torch

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.schedule import ScheduleGuard
from cogcore.pruning.healing import HealConfig, run_cached_kl_healing
from cogcore.pruning.lora import LoRALinear, inject_lora_layers, merge_lora_layers, set_lora_enabled
from cogcore.pruning.scoring import score_mlp_neurons


def _tiny_qwen_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    return Qwen3ForCausalLM(cfg).eval()


class _TinyTok:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=32):
        del padding, truncation
        rows = []
        for t in texts:
            ids = [((ord(ch) % 90) + 5) for ch in str(t)[: max_length - 1]] + [self.eos_token_id]
            rows.append(ids)
        w = max(len(r) for r in rows)
        inp = torch.zeros((len(rows), w), dtype=torch.long)
        mask = torch.zeros((len(rows), w), dtype=torch.long)
        for i, r in enumerate(rows):
            inp[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[i, : len(r)] = 1
        return {"input_ids": inp, "attention_mask": mask}


def test_zero_grad_taylor_scoring_keeps_params_frozen() -> None:
    model = _tiny_qwen_model()
    for p in model.parameters():
        p.requires_grad_(True)
    tok = _TinyTok()
    scores = score_mlp_neurons(
        model,
        tok,
        fact_texts=["Paris is the capital of France."],
        reason_texts=["Solve 2 + 3 step by step equals 5."],
        method="ratio_taylor_contrastive",
        batch_size=1,
        max_length=24,
        device="cpu",
    )
    assert scores.shape == (2, 64)
    assert torch.isfinite(scores).all()
    assert float(scores.abs().sum()) > 0.0
    assert all(p.grad is None for p in model.parameters())


def test_lora_inject_step_and_lossless_merge() -> None:
    torch.manual_seed(0)
    model = _tiny_qwen_model()
    n_trainable = inject_lora_layers(model, rank=4, alpha=8.0)
    assert n_trainable > 0
    assert any(isinstance(m, LoRALinear) for m in model.modules())

    # Simulate non-zero LoRA weights so merge mutates base weights meaningfully
    for m in model.modules():
        if isinstance(m, LoRALinear):
            with torch.no_grad():
                m.lora_b.fill_(0.02)

    x = torch.randint(2, 100, (1, 12))
    model.eval()
    with torch.no_grad():
        logits_lora = model(x).logits.clone()
        set_lora_enabled(model, False)
        logits_disabled = model(x).logits.clone()
        set_lora_enabled(model, True)
    assert float((logits_lora - logits_disabled).abs().max().item()) > 1e-4

    merged = merge_lora_layers(model)
    assert merged > 0
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        logits_merged = model(x).logits.clone()
    assert float((logits_lora - logits_merged).abs().max().item()) < 1e-4


def test_run_cached_kl_healing_updates_lora(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _tiny_qwen_model()
    inject_lora_layers(model, rank=4, alpha=8.0)

    logits_dir = tmp_path / "shards"
    logits_dir.mkdir(parents=True, exist_ok=True)
    ids = torch.randint(5, 100, (16,), dtype=torch.int32)
    lbls = ids.clone()
    lbls[:6] = -100
    n_val = int((lbls[1:] != -100).sum().item())
    top_idx = torch.randint(0, 128, (n_val, 8), dtype=torch.int32)
    top_logp = torch.log_softmax(torch.randn(n_val, 8), dim=-1).to(torch.float16)
    torch.save(
        [{"input_ids": ids, "labels": lbls, "top_idx": top_idx, "top_logp": top_logp}],
        str(logits_dir / "shard_00000.pt"),
    )

    cfg = HealConfig(
        max_steps=4,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=1e-2,
        warmup_steps=1,
        save_every_steps=2,
        log_every_steps=1,
        use_8bit_adam=False,
        gradient_checkpointing=False,
        kl_weight=0.9,
    )
    ckpt = AtomicCheckpointer(tmp_path / "ckpt", keep_last=1, keep_best=1)
    logger = MetricLogger(tmp_path / "logs", use_tensorboard=False)
    with ScheduleGuard(max_wall_minutes=5.0) as guard:
        res = run_cached_kl_healing(
            model,
            logits_dir,
            cfg,
            ckpt,
            guard,
            logger,
            manifest={"test": True},
            device="cpu",
            lora_ckpt_path=tmp_path / "lora_ckpt.pt",
        )
    logger.close()
    assert res["completed_steps"] == 4
    assert res["losses"][-1] < res["losses"][0]
    assert (tmp_path / "lora_ckpt.pt").exists()
