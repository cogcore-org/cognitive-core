"""CPU-only unit tests for Slot 17 sentinel-free distractor & buried-CF RLVR pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cogcore.dualbank.bios import build_bios_distractor_splits, generate_bios_profiles
from cogcore.dualbank.model import DualBankCausalLM, DualBankConfig

REPO = Path(__file__).resolve().parents[1]
TOK_DIR = Path(
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)
TOK_AVAILABLE = TOK_DIR.exists()


@pytest.mark.parametrize("seed", [42, 123])
def test_bios_distractor_splits_properties(seed: int) -> None:
    profiles = generate_bios_profiles(100, 50, seed=seed)
    splits = build_bios_distractor_splits(profiles, eval_people=10, seed=seed)

    train_ids = {r["person_id"] for pool in splits["train"].values() for r in pool}
    eval_ids = {r["person_id"] for pool in splits["eval"].values() for r in pool}
    assert train_ids.isdisjoint(eval_ids)
    assert len(splits["eval"]["bios_missing_attr_distractor"]) == 50
    assert len(splits["eval"]["bios_wrong_person_distractor"]) == 50
    assert len(splits["eval"]["bios_buried_cf"]) == 50

    for r in splits["eval"]["bios_missing_attr_distractor"]:
        assert "[No relevant context retrieved]" not in r["prompt"]
        assert r["parametric_answer"] not in r["prompt"]
        for dv in r["distractor_values"]:
            assert dv in r["prompt"]

    for r in splits["eval"]["bios_wrong_person_distractor"]:
        assert "[No relevant context retrieved]" not in r["prompt"]
        assert r["parametric_answer"] not in r["prompt"]
        assert r["wrong_person_answer"] in r["prompt"]

    for r in splits["eval"]["bios_buried_cf"]:
        assert r["cf_answer"] in r["prompt"]
        assert r["original_answer"] not in r["prompt"]


@pytest.mark.skipif(not TOK_AVAILABLE, reason="Offline SmolLM2 tokenizer snapshot unavailable")
def test_slot17_distractor_rlvr_smoke_cpu(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    arr = rng.integers(50, 20000, size=(1200,), dtype=np.uint16)
    for fn in ("val_cosmopedia_reason.bin", "val_finemath_reason.bin", "val_code_reason.bin"):
        arr.tofile(corpus_dir / fn)

    cpt_root = tmp_path / "cpt_root"
    cfg = DualBankConfig(
        vocab_size=49152, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=32, fact_intermediate_size=0, max_position_embeddings=256,
    )
    DualBankCausalLM(cfg).save_pretrained(cpt_root / "dense_cpt" / "cpt_model", unplug_fact_bank=True)
    DualBankCausalLM(cfg).save_pretrained(cpt_root / "sgtm_entity_cpt" / "cpt_model_unplugged", unplug_fact_bank=True)

    sft_rows = [
        {"domain": "squad_ans", "system_msg": "Use context.", "user_msg": "Context: Box is blue.\nQuestion: Box color?", "completion": "blue"},
        {"domain": "squad_unans", "system_msg": "Abstain if missing.", "user_msg": "Context: Box is round.\nQuestion: Box color?", "completion": "Insufficient evidence to answer."},
    ]
    sft_jsonl = tmp_path / "sft.jsonl"
    sft_jsonl.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "slot17_out"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "run_slot17_distractor_rlvr.py"),
            "--cpt-root", str(cpt_root),
            "--corpus-dir", str(corpus_dir),
            "--sft-jsonl", str(sft_jsonl),
            "--out-dir", str(out_dir),
            "--arms", "dense_cpt,sgtm_entity_cpt",
            "--num-people", "20",
            "--train-people", "10",
            "--eval-people", "2",
            "--sft-steps", "2",
            "--sft-batch-size", "2",
            "--sft-grad-accum", "2",
            "--max-seq-len", "64",
            "--grpo-steps", "2",
            "--group-size", "2",
            "--grpo-batch-size", "1",
            "--max-gen-tokens", "6",
            "--val-batches", "1",
            "--seq-len", "32",
            "--max-eval-items", "2",
            "--min-dense-post-sft-em", "0.0",
            "--device", "cpu",
        ],
        check=True,
        env=env,
        cwd=str(REPO),
    )

    summary = json.loads((out_dir / "slot17_distractor_summary.json").read_text(encoding="utf-8"))
    assert set(summary["arms"].keys()) == {"dense_cpt", "sgtm_entity_cpt"}
    for arm in summary["arms"].values():
        assert {"post_cpt", "post_sft", "post_rlvr"}.issubset(arm["stages"].keys())
        st = arm["stages"]["post_rlvr"]
        assert {"bios_closed_book_qa", "bios_missing_attr_distractor", "bios_wrong_person_distractor", "bios_buried_cf"}.issubset(st.keys())
