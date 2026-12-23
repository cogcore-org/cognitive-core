"""CPU-only unit tests for Slot 15 Weekend Option A components."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from cogcore.common.schedule import ScheduleGuard
from cogcore.dualbank.model import DualBankCausalLM, DualBankConfig

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from prune_option4_dense_contrastive import prune_and_heal
TOK_DIR = Path(
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)
TOK_AVAILABLE = TOK_DIR.exists()


def _write_toy_corpus(corpus_dir: Path, vocab_size: int = 49152) -> None:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    (corpus_dir / "corpus_manifest.json").write_text(
        json.dumps({"vocab_size": vocab_size, "seq_len": 32}), encoding="utf-8"
    )
    rng = np.random.default_rng(7)
    low = min(50, max(0, vocab_size - 2))
    arr = rng.integers(low, vocab_size, size=(3000,), dtype=np.uint16)
    for fn in (
        "reason_train.bin",
        "fact_train.bin",
        "val_wiki_fact.bin",
        "val_fineweb_fact.bin",
        "val_cosmopedia_reason.bin",
        "val_finemath_reason.bin",
        "val_code_reason.bin",
        "val_incontext_qa.bin",
    ):
        arr.tofile(corpus_dir / fn)

    mem = [
        {"uid": "w1", "prefix": "Alan Turing worked in", "answer": "Bletchley Park", "full_sentence": "Alan Turing worked in Bletchley Park."},
        {"uid": "w2", "prefix": "Marie Curie discovered", "answer": "radium", "full_sentence": "Marie Curie discovered radium."},
    ]
    cf = [
        {
            "uid": "c1",
            "prompt": "Reference Note: Alan Turing worked in Mars Base.\nQuestion: Based only on the Reference Note above, Alan Turing worked in",
            "cf_answer": "Mars Base",
            "original_answer": "Bletchley Park",
            "original_sentence": "Alan Turing worked in Bletchley Park.",
        },
        {
            "uid": "c2",
            "prompt": "Reference Note: Marie Curie discovered Krypton.\nQuestion: Based only on the Reference Note above, Marie Curie discovered",
            "cf_answer": "Krypton",
            "original_answer": "radium",
            "original_sentence": "Marie Curie discovered radium.",
        },
    ]
    (corpus_dir / "probe_wiki_memorization.jsonl").write_text(
        "\n".join(json.dumps(r) for r in mem) + "\n", encoding="utf-8"
    )
    (corpus_dir / "probe_counterfactual_seen.jsonl").write_text(
        "\n".join(json.dumps(r) for r in cf) + "\n", encoding="utf-8"
    )


def test_schedule_guard_iso_multiday_and_hhmm() -> None:
    now = datetime(2026, 12, 11, 23, 45, 0)
    g_future = ScheduleGuard(stop_before_local="2026-12-14 15:40", now_fn=lambda: now)
    assert not g_future.should_stop()

    later = datetime(2026, 12, 14, 15, 41, 0)
    g_past = ScheduleGuard(stop_before_local="2026-12-14 15:40", now_fn=lambda: later)
    assert g_past.should_stop()
    assert g_past.stop_reason() == "stop_before_local:2026-12-14 15:40"

    g_hhmm = ScheduleGuard(stop_before_local="02:00", now_fn=lambda: now)
    assert not g_hhmm.should_stop()


def test_contrastive_prune_and_heal_cpu(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_toy_corpus(corpus_dir, vocab_size=512)
    src_dir = tmp_path / "dense" / "final_model"
    cfg = DualBankConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=32,
        fact_intermediate_size=0,
        max_position_embeddings=128,
    )
    DualBankCausalLM(cfg).save_pretrained(src_dir, unplug_fact_bank=True)

    out_dir = tmp_path / "dense_pruned"
    report = prune_and_heal(
        src_dir,
        corpus_dir,
        out_dir,
        prune_ratio=0.25,
        alpha=0.35,
        calib_batches=2,
        heal_steps=2,
        batch_size=2,
        grad_accum=2,
        seq_len=32,
        device=torch.device("cpu"),
    )
    assert report["orig_intermediate_size"] == 32
    assert report["pruned_intermediate_size"] == 24
    assert report["params_after"]["trunk_active"] < report["params_before"]["trunk_active"]
    reloaded = DualBankCausalLM.load_pretrained(out_dir / "final_model", device="cpu")
    x = torch.randint(0, 512, (2, 16))
    y = torch.randint(0, 512, (2, 16))
    out = reloaded(x, labels=y, use_fact_bank=False)
    assert torch.isfinite(out["loss"])


@pytest.mark.skipif(not TOK_AVAILABLE, reason="Offline SmolLM2 tokenizer snapshot unavailable")
def test_lmlm_mask_pretrain_and_stage2_rlvr_cpu(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_toy_corpus(corpus_dir, vocab_size=49152)
    pretrain_out = tmp_path / "lmlm_mask"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "train_option4_pretrain.py"),
            "--mode", "lmlm_mask",
            "--corpus-dir", str(corpus_dir),
            "--out-dir", str(pretrain_out),
            "--total-tokens", "256",
            "--seq-len", "32",
            "--micro-batch-size", "2",
            "--grad-accum", "2",
            "--hidden-size", "64",
            "--num-layers", "2",
            "--num-heads", "4",
            "--num-kv-heads", "2",
            "--intermediate-size", "128",
            "--eval-every", "2",
            "--eval-batches", "1",
            "--save-every", "2",
            "--log-every", "1",
            "--cleanup-ckpts",
        ],
        check=True,
        env=env,
        cwd=str(REPO),
    )
    tr = json.loads((pretrain_out / "train_results.json").read_text(encoding="utf-8"))
    assert tr["params"]["fact_bank"] == 0
    assert tr["stop_reason"] is None

    sft_rows = []
    for i in range(6):
        sft_rows.append({
            "domain": "squad_ans",
            "system_msg": "Answer from context.",
            "user_msg": f"Context:\nItem {i} color is blue.\nQuestion: What color is Item {i}?",
            "completion": "blue",
        })
        sft_rows.append({
            "domain": "squad_unans",
            "system_msg": "Answer only from context; otherwise reply Insufficient evidence to answer.",
            "user_msg": f"Context:\nItem {i} weighs 5kg.\nQuestion: What color is Item {i}?",
            "completion": "Insufficient evidence to answer.",
        })
        sft_rows.append({
            "domain": "gsm8k",
            "system_msg": None,
            "user_msg": f"Solve: {i} + 2?",
            "completion": f"Step: {i} + 2 = {i+2}. #### {i+2}",
        })
    sft_jsonl = tmp_path / "stage2_sft.jsonl"
    sft_jsonl.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    fe_cf = tmp_path / "fe_cf.jsonl"
    fe_cf.write_text(
        json.dumps({"context": "Glass is green.", "question": "Color?", "answer": "green", "original_answer": "clear", "choices": ["green", "clear"]}) + "\n",
        encoding="utf-8",
    )
    fe_un = tmp_path / "fe_un.jsonl"
    fe_un.write_text(
        json.dumps({"context": "The sky is wide.", "question": "How heavy?", "answer": "unanswerable"}) + "\n",
        encoding="utf-8",
    )

    stage2_out = tmp_path / "stage2_out"
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "train_option4_stage2_rlvr.py"),
            "--arm-name", "lmlm_mask",
            "--base-model-dir", str(pretrain_out / "final_model"),
            "--corpus-dir", str(corpus_dir),
            "--out-dir", str(stage2_out),
            "--sft-jsonl", str(sft_jsonl),
            "--faitheval-cf", str(fe_cf),
            "--faitheval-unans", str(fe_un),
            "--sft-steps", "2",
            "--sft-batch-size", "2",
            "--sft-grad-accum", "1",
            "--max-seq-len", "64",
            "--grpo-steps", "2",
            "--group-size", "2",
            "--grpo-batch-size", "1",
            "--max-gen-tokens", "6",
            "--max-eval-probes", "2",
            "--val-batches", "1",
            "--eval-seq-len", "32",
            "--device", "cpu",
        ],
        check=True,
        env=env,
        cwd=str(REPO),
    )
    res = json.loads((stage2_out / "stage2_rlvr_results.json").read_text(encoding="utf-8"))
    assert res["stop_reason"] is None
    assert {"pretrain", "post_sft", "post_rlvr"}.issubset(res["stages"].keys())
    assert (stage2_out / "sft_model" / "model.safetensors").exists()
    assert (stage2_out / "rlvr_model" / "model.safetensors").exists()
