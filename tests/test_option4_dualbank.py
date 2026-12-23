"""Unit tests for Option 4 Dual-Bank architecture, next-token alignment, token routing, and gradient isolation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.dualbank import DualBankCausalLM, DualBankConfig, EntityTokenRouter, MemmapTokenDataset, compute_surprise_mask

DEFAULT_TOKENIZER = (
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)


def _tiny_cfg(fact_inter: int) -> DualBankConfig:
    return DualBankConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        fact_intermediate_size=fact_inter,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        isolate_trunk_on_facts=True,
    )


def test_dualbank_parameter_parity_and_unplug_equivalence(tmp_path: Path) -> None:
    torch.manual_seed(0)
    dense = DualBankCausalLM(_tiny_cfg(0))
    dual = DualBankCausalLM(_tiny_cfg(128))
    assert dense.count_parameters()["total"] == dual.count_parameters()["trunk_active"]
    assert dual.count_parameters()["fact_bank"] > 0

    x = torch.randint(0, 256, (2, 16), dtype=torch.long)
    dual.eval()
    with torch.no_grad():
        logits_dual_off = dual(x, use_fact_bank=False)["logits"]

    dual.save_pretrained(tmp_path / "dual_unplugged", unplug_fact_bank=True)
    unplugged = DualBankCausalLM.load_pretrained(tmp_path / "dual_unplugged", unplug_fact_bank=False).eval()
    assert unplugged.count_parameters()["total"] == dense.count_parameters()["total"]
    assert unplugged.count_parameters()["fact_bank"] == 0
    with torch.no_grad():
        logits_unplugged = unplugged(x, use_fact_bank=False)["logits"]
    assert torch.allclose(logits_dual_off, logits_unplugged, atol=1e-5)


def test_next_token_alignment_t_to_t_plus_1() -> None:
    """Verify training aligns input_ids[t] -> labels[t] = next_token (never double-shifting to t+2)."""
    torch.manual_seed(2)
    model = DualBankCausalLM(_tiny_cfg(0))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    seq = torch.tensor([[10, 20, 30, 40, 50, 60, 70]], dtype=torch.long)
    inp = seq[:, :-1]
    lbl = seq[:, 1:]

    model.train()
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        loss = model(inp, labels=lbl, use_fact_bank=False)["loss"]
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(inp, use_fact_bank=False)["logits"]
    assert int(logits[0, 0].argmax().item()) == 20
    assert int(logits[0, 1].argmax().item()) == 30
    assert int(logits[0, 2].argmax().item()) == 40


def test_dualbank_strict_gradient_isolation() -> None:
    torch.manual_seed(1)
    model = DualBankCausalLM(_tiny_cfg(128))
    seq = torch.randint(0, 256, (2, 13), dtype=torch.long)
    x, y = seq[:, :-1], seq[:, 1:]

    # 1. Fact stream (use_fact_bank=True): trunk_mlp weights MUST receive ZERO gradients!
    model.zero_grad(set_to_none=True)
    loss_f = model(x, labels=y, use_fact_bank=True)["loss"]
    loss_f.backward()
    for name, p in model.named_parameters():
        if ".trunk_mlp." in name:
            assert p.grad is None, f"Trunk weight {name} leaked gradient on fact token!"
        elif ".fact_mlp." in name or ".self_attn." in name or "embed_tokens" in name:
            assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"Expected non-zero grad for {name}"

    # 2. Reason stream (use_fact_bank=False): fact_mlp weights MUST receive ZERO gradients!
    model.zero_grad(set_to_none=True)
    loss_r = model(x, labels=y, use_fact_bank=False)["loss"]
    loss_r.backward()
    for name, p in model.named_parameters():
        if ".fact_mlp." in name:
            assert p.grad is None, f"Fact bank {name} leaked gradient on reason token!"
        elif ".trunk_mlp." in name or ".self_attn." in name or "embed_tokens" in name:
            assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"Expected non-zero grad for {name}"


def test_per_token_fact_mask_gradient_isolation() -> None:
    torch.manual_seed(3)
    model = DualBankCausalLM(_tiny_cfg(128))
    seq = torch.randint(0, 256, (1, 5), dtype=torch.long)
    x = seq[:, :-1]  # len 4
    y_full = seq[:, 1:]

    # Case A: Mixed mask [0, 1, 0, 1] -> last layer trunk_mlp gets zero grad on fact loss, last fact_mlp gets zero grad on syntax loss
    f_mix = torch.tensor([[[0.0], [1.0], [0.0], [1.0]]], dtype=torch.float32)
    lbl_fact = y_full.clone()
    lbl_fact[:, [0, 2]] = -100
    model.zero_grad(set_to_none=True)
    model(x, labels=lbl_fact, fact_mask=f_mix)["loss"].backward()
    for name, p in model.layers[-1].trunk_mlp.named_parameters():
        if p.grad is not None:
            assert p.grad.abs().max().item() <= 1e-7, f"Last-layer trunk {name} leaked on fact token!"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.layers[-1].fact_mlp.parameters())

    lbl_syn = y_full.clone()
    lbl_syn[:, [1, 3]] = -100
    model.zero_grad(set_to_none=True)
    model(x, labels=lbl_syn, fact_mask=f_mix)["loss"].backward()
    for name, p in model.layers[-1].fact_mlp.named_parameters():
        if p.grad is not None:
            assert p.grad.abs().max().item() <= 1e-7, f"Last-layer fact {name} leaked on syntax token!"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.layers[-1].trunk_mlp.parameters())

    # Case B: Causal prefix [1, 1, 0, 0] with loss ONLY on [0, 1] -> ALL layers trunk_mlp get zero grad!
    f_pref = torch.tensor([[[1.0], [1.0], [0.0], [0.0]]], dtype=torch.float32)
    lbl_pref = y_full.clone()
    lbl_pref[:, [2, 3]] = -100
    model.zero_grad(set_to_none=True)
    model(x, labels=lbl_pref, fact_mask=f_pref)["loss"].backward()
    for name, p in model.named_parameters():
        if ".trunk_mlp." in name and p.grad is not None:
            assert p.grad.abs().max().item() <= 1e-7, f"Trunk {name} leaked on causal all-fact prefix!"
        elif ".fact_mlp." in name:
            assert p.grad is not None and p.grad.abs().sum().item() > 0.0


def test_entity_and_surprise_routers() -> None:
    tok = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER, local_files_only=True)
    router = EntityTokenRouter(DEFAULT_TOKENIZER, device="cpu")
    txt = "The Australian Democrats is a party in Australia. Paris was founded in 250."
    ids = tok(txt, add_special_tokens=False)["input_ids"]
    seq = torch.tensor([ids], dtype=torch.long)
    x, y = seq[:, :-1], seq[:, 1:]
    m_ent = router.compute_mask(x, y)
    assert m_ent.shape == (1, x.shape[1], 1)
    assert 0.1 < float(m_ent.mean().item()) < 0.9

    model = DualBankCausalLM(
        DualBankConfig(
            vocab_size=len(tok),
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            fact_intermediate_size=64,
        )
    )
    m_sur = compute_surprise_mask(model, x, y, frac=0.30, use_amp=False)
    assert m_sur.shape == (1, x.shape[1], 1)
    assert abs(float(m_sur.mean().item()) - 0.30) <= 0.1


def test_memmap_dataset_and_atomic_checkpoint_roundtrip(tmp_path: Path) -> None:
    tokens = np.arange(0, 500, dtype=np.uint16) % 256
    bin_p = tmp_path / "toy.bin"
    tokens.tofile(bin_p)

    ds = MemmapTokenDataset(bin_p, seq_len=16, seed=7)
    x, y, cur = ds.get_batch(0, batch_size=4, device="cpu")
    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert cur == 4

    model = DualBankCausalLM(_tiny_cfg(128))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = AtomicCheckpointer(tmp_path / "ckpts", keep_last=1, keep_best=1)
    saved = ckpt.save(10, model, opt, None, cur, {"mean_reason_nll": 4.2}, {"test": True}, "mean_reason_nll", False)
    model2 = DualBankCausalLM(_tiny_cfg(128))
    restored = ckpt.load(saved, model2, map_location="cpu")
    assert restored["step"] == 10
    assert restored["data_cursor"] == 4


def test_prepare_and_eval_dry_run_offline(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    corpus_dir = tmp_path / "corpus"
    subprocess.run(
        [sys.executable, str(repo / "scripts/prepare_option4_corpus.py"), "--out-dir", str(corpus_dir), "--dry-run-local"],
        check=True,
    )
    assert (corpus_dir / "fact_train.bin").exists()
    assert (corpus_dir / "reason_train.bin").exists()
    assert (corpus_dir / "probe_wiki_memorization.jsonl").exists()
    assert (corpus_dir / "probe_counterfactual_seen.jsonl").exists()

    out_root = tmp_path / "out"
    for mode in ("dense", "dualbank_entity", "dualbank_surprise"):
        subprocess.run(
            [
                sys.executable,
                str(repo / "scripts/train_option4_pretrain.py"),
                "--mode", mode,
                "--corpus-dir", str(corpus_dir),
                "--out-dir", str(out_root / mode),
                "--total-tokens", "2048",
                "--seq-len", "64",
                "--micro-batch-size", "2",
                "--grad-accum", "4",
                "--hidden-size", "64",
                "--num-layers", "2",
                "--num-heads", "4",
                "--num-kv-heads", "2",
                "--intermediate-size", "128",
                "--fact-intermediate-size", "128",
                "--eval-every", "4",
                "--save-every", "4",
                "--log-every", "2",
            ],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/eval_option4_phase0.py"),
            "--corpus-dir", str(corpus_dir),
            "--out-root", str(out_root),
            "--val-batches", "2",
            "--max-probes", "5",
            "--out-json", str(out_root / "phase0_summary.json"),
        ],
        check=True,
    )
    assert (out_root / "phase0_summary.json").exists()
