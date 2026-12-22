"""CPU-only unit tests for differential MLP scoring, physical compaction, and reload."""

from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cogcore.pruning.compact import compact_swiglu_mlps, load_pruned_model, save_pruned_model
from cogcore.pruning.scoring import score_mlp_neurons


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=64):
        rows = []
        for t in texts:
            ids = [1 + (ord(c) % 250) for c in t[:max_length]]
            if not ids:
                ids = [1]
            rows.append(ids)
        width = max(len(r) for r in rows)
        input_ids = torch.zeros((len(rows), width), dtype=torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            input_ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            attention_mask[i, : len(r)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    return Qwen3ForCausalLM(cfg)


def test_all_scoring_methods_shapes_and_finite() -> None:
    model = _tiny_qwen3()
    tok = _DummyTokenizer()
    facts = ["Entity001 was born in Valenport.", "Entity002 was born in Oakhaven."]
    reasons = ["Rule: A implies B. Context: A holds. Answer: B.", "Fact: X->Y, Y->Z. Answer: Z."]

    for method in (
        "contrastive_taylor",
        "wanda_reason",
        "wanda_contrastive",
        "ratio_wanda_contrastive",
        "ratio_taylor_contrastive",
        "magnitude",
        "random",
    ):
        scores = score_mlp_neurons(
            model, tok, fact_texts=facts, reason_texts=reasons, method=method, batch_size=2, device="cpu"
        )
        assert scores.shape == (2, 128)
        assert torch.isfinite(scores).all()


def test_nonuniform_mlp_and_layer_drop_on_qwen3_5(tmp_path: Path) -> None:
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
    from cogcore.pruning.compact import compact_drop_layers
    from cogcore.pruning.scoring import score_layer_block_influence

    torch.manual_seed(7)
    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    tok = _DummyTokenizer()
    reasons = ["If A->B and B->C then A->C.", "Compute 12 + 34 = 46."]
    facts = ["Paris is France capital.", "Water boils at 100C."]

    bi = score_layer_block_influence(model, tok, reasons, batch_size=2, device=dev)
    assert len(bi) == 6 and all(isinstance(v, float) for v in bi)

    scores = score_mlp_neurons(model, tok, fact_texts=facts, reason_texts=reasons, method="ratio_wanda_contrastive", device=dev)
    rep = compact_swiglu_mlps(model, scores, prune_ratio=0.5, method="ratio_wanda_contrastive", min_neurons=8, non_uniform=True)
    assert rep.kept_intermediate_sizes is not None and len(set(rep.kept_intermediate_sizes)) > 1
    assert rep.params_after < rep.params_before

    # Re-score a non-uniformly pruned model (must handle per-layer widths cleanly!)
    scores_iter = score_mlp_neurons(model, tok, fact_texts=facts, reason_texts=reasons, method="ratio_wanda_contrastive", device=dev)
    assert scores_iter.shape == (6, max(rep.kept_intermediate_sizes))
    assert torch.isfinite(scores_iter).all()

    # Drop 2 middle layers while preserving ends
    keep_idx = [0, 1, 3, 5]
    drop_info = compact_drop_layers(model, keep_idx)
    assert drop_info["layers_after"] == 4
    assert len(model.model.layers) == 4
    assert len(model.config.layer_types) == 4

    save_dir = save_pruned_model(model.cpu(), None, rep, tmp_path / "q35_nonuniform")
    model = model.to(dev)
    reloaded, _ = load_pruned_model(save_dir)
    reloaded = reloaded.to(dev).eval()
    x = torch.randint(1, 200, (1, 8), device=dev)
    with torch.no_grad():
        assert torch.allclose(model(input_ids=x).logits, reloaded(input_ids=x).logits, atol=1e-5)


def test_physical_compaction_grad_and_reload_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _tiny_qwen3()
    tok = _DummyTokenizer()
    scores = score_mlp_neurons(
        model,
        tok,
        fact_texts=["Fact A is 1.", "Fact B is 2."],
        reason_texts=["If X then Y.", "Because P then Q."],
        method="contrastive_taylor",
        batch_size=2,
        device="cpu",
    )

    report = compact_swiglu_mlps(model, scores, prune_ratio=0.5, method="contrastive_taylor", min_neurons=16)
    assert report.kept_intermediate_size == 64
    assert report.params_after < report.params_before
    assert report.mlp_params_after < report.mlp_params_before
    assert model.config.intermediate_size == 64
    assert model.model.layers[0].mlp.gate_proj.out_features == 64
    assert model.model.layers[0].mlp.down_proj.in_features == 64

    input_ids = torch.randint(1, 200, (2, 12))
    out = model(input_ids=input_ids, labels=input_ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.model.layers[0].mlp.down_proj.weight.grad is not None
    assert torch.isfinite(model.model.layers[0].mlp.down_proj.weight.grad).all()

    save_dir = save_pruned_model(model, None, report, tmp_path / "pruned")
    reloaded, _ = load_pruned_model(save_dir)
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        logits_orig = model(input_ids=input_ids).logits
        logits_new = reloaded(input_ids=input_ids).logits
    assert torch.allclose(logits_orig, logits_new, atol=1e-5)


def test_chunked_taylor_ratio_on_long_seq() -> None:
    # Sequence length > 64 triggers multiple 64-token lm_head chunks cleanly
    torch.manual_seed(3)
    model = _tiny_qwen3()
    tok = _DummyTokenizer()
    long_reason = [" ".join(["step"] * 40) + " answer=42", " ".join(["calc"] * 40) + " answer=7"]
    long_fact = [" ".join(["fact"] * 40) + " capital=Paris", " ".join(["info"] * 40) + " year=1999"]
    scores = score_mlp_neurons(
        model,
        tok,
        fact_texts=long_fact,
        reason_texts=long_reason,
        method="ratio_taylor_contrastive",
        batch_size=1,
        max_length=128,
        device="cpu",
    )
    assert scores.shape == (2, 128)
    assert torch.isfinite(scores).all() and (scores > 0).all()


def test_uniform_streaming_sharded_save_vanilla_reload(tmp_path: Path) -> None:
    """Uniform pruned models stream into valid safetensors shards and reload via vanilla AutoModelForCausalLM."""
    from transformers import AutoModelForCausalLM

    torch.manual_seed(11)
    model = _tiny_qwen3().eval()
    tok = _DummyTokenizer()
    scores = score_mlp_neurons(
        model,
        tok,
        fact_texts=["Entity Z capital is Veld."],
        reason_texts=["If A then B and C."],
        method="ratio_wanda_contrastive",
        batch_size=1,
        device="cpu",
    )
    report = compact_swiglu_mlps(model, scores, prune_ratio=0.25, align_multiple=16, non_uniform=False)
    assert report.kept_intermediate_sizes == [96, 96]
    assert model.config.intermediate_size == 96

    # Force multiple shards using small max_shard_bytes
    save_dir = save_pruned_model(model, None, report, tmp_path / "uniform_sharded", max_shard_bytes=80_000)
    assert (save_dir / "model.safetensors.index.json").exists()
    assert len(list(save_dir.glob("model-*-of-*.safetensors"))) > 1

    reloaded = AutoModelForCausalLM.from_pretrained(str(save_dir)).eval()
    assert reloaded.config.intermediate_size == 96
    x = torch.randint(1, 200, (1, 10))
    with torch.no_grad():
        assert torch.allclose(model(input_ids=x).logits, reloaded(input_ids=x).logits, atol=1e-5)
