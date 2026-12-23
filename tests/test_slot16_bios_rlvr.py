"""CPU-only unit tests for Slot 16 bioS module and CPT+SFT+GRPO pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cogcore.dualbank.bios import (
    build_bios_memmap,
    build_bios_qa_splits,
    generate_bios_profiles,
    measure_router_coverage,
    render_paraphrases,
)
from cogcore.dualbank.model import DualBankCausalLM, DualBankConfig
from cogcore.dualbank.routing import EntityTokenRouter

REPO = Path(__file__).resolve().parents[1]
TOK_DIR = Path(
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)
TOK_AVAILABLE = TOK_DIR.exists()


def test_bios_profiles_unique_and_disjoint_splits() -> None:
    profiles = generate_bios_profiles(1000, 500, seed=42)
    assert len(profiles) == 1000
    assert len({p.full_name for p in profiles}) == 1000
    assert sum(1 for p in profiles if p.split == "train") == 500
    assert sum(1 for p in profiles if p.split == "eval") == 500

    splits = build_bios_qa_splits(profiles, eval_people=60, seed=42)
    train_ids = {r["person_id"] for pool in splits["train"].values() for r in pool}
    eval_ids = {r["person_id"] for pool in splits["eval"].values() for r in pool}
    assert train_ids.isdisjoint(eval_ids)
    assert len(splits["eval"]["bios_closed_book_qa"]) == 300
    assert len(splits["eval"]["bios_empty_rag"]) == 300
    assert len(splits["eval"]["bios_counterfactual_rag"]) == 300
    assert len(render_paraphrases(profiles[0], num_paraphrases=12)) == 12


@pytest.mark.skipif(not TOK_AVAILABLE, reason="Offline SmolLM2 tokenizer snapshot unavailable")
def test_bios_router_coverage_and_pipeline_smoke_cpu(tmp_path: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), local_files_only=True)
    router = EntityTokenRouter(str(TOK_DIR), device="cpu")
    profiles = generate_bios_profiles(1000, 500, seed=42)
    cov = measure_router_coverage(profiles, tok, router, sample_people=100)
    assert cov >= 0.90, f"Expected >=0.90 router coverage on bioS payload tokens, got {cov}"

    # Build tiny Slot 15 mock base checkpoints + tiny corpus_dir for 2-step CPU smoke run
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    arr = rng.integers(50, 20000, size=(1200,), dtype=np.uint16)
    for fn in ("reason_train.bin", "val_cosmopedia_reason.bin", "val_finemath_reason.bin", "val_code_reason.bin"):
        arr.tofile(corpus_dir / fn)

    slot15_root = tmp_path / "slot15"
    dense_cfg = DualBankConfig(
        vocab_size=49152, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=32, fact_intermediate_size=0, max_position_embeddings=256,
    )
    DualBankCausalLM(dense_cfg).save_pretrained(slot15_root / "dense" / "final_model", unplug_fact_bank=True)
    DualBankCausalLM(dense_cfg).save_pretrained(slot15_root / "lmlm_mask" / "final_model", unplug_fact_bank=True)
    sgtm_cfg = DualBankConfig(
        vocab_size=49152, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=32, fact_intermediate_size=32, max_position_embeddings=256,
    )
    DualBankCausalLM(sgtm_cfg).save_pretrained(slot15_root / "dualbank_entity" / "final_model", unplug_fact_bank=False)

    sft_jsonl = tmp_path / "sft.jsonl"
    sft_jsonl.write_text(
        json.dumps({"domain": "squad_ans", "system_msg": "Use context.", "user_msg": "Context: A.\nQuestion: Q?", "completion": "A"}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "slot16_out"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "run_slot16_bios_rlvr.py"),
            "--slot15-root", str(slot15_root),
            "--corpus-dir", str(corpus_dir),
            "--sft-jsonl", str(sft_jsonl),
            "--out-dir", str(out_dir),
            "--arms", "dense_cpt,lmlm_cpt,sgtm_entity_cpt,dense_cpt_pruned20",
            "--num-people", "20",
            "--train-people", "10",
            "--eval-people", "2",
            "--num-paraphrases", "4",
            "--cpt-steps", "2",
            "--seq-len", "32",
            "--micro-batch-size", "2",
            "--grad-accum", "2",
            "--prune-ratio", "0.25",
            "--calib-batches", "1",
            "--heal-steps", "1",
            "--sft-steps", "2",
            "--sft-batch-size", "2",
            "--sft-grad-accum", "1",
            "--max-seq-len", "64",
            "--grpo-steps", "2",
            "--group-size", "2",
            "--grpo-batch-size", "1",
            "--max-gen-tokens", "6",
            "--val-batches", "1",
            "--max-eval-items", "2",
            "--min-dense-post-sft-em", "0.0",
            "--device", "cpu",
        ],
        check=True,
        env=env,
        cwd=str(REPO),
    )

    summary = json.loads((out_dir / "slot16_summary.json").read_text(encoding="utf-8"))
    assert summary["router_payload_coverage"] >= 0.90
    assert set(summary["arms"].keys()) == {"dense_cpt", "lmlm_cpt", "sgtm_entity_cpt", "dense_cpt_pruned20"}
    assert "post_cpt_plugged_routed" in summary["arms"]["sgtm_entity_cpt"]["stages"]
    for a in summary["arms"].values():
        assert {"post_cpt", "post_sft", "post_rlvr"}.issubset(a["stages"].keys())
