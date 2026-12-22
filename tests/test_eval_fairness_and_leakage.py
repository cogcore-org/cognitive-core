"""Tests for LegalQA prefix grading, balanced AbstentionBench slicing, and zero train-eval leakage."""

from __future__ import annotations

import json
from pathlib import Path

from cogcore.envs.multidomain_verifier import grade_multidomain_response
from cogcore.eval.four_pillar import grade_legal_item
from scripts.scrub_train_eval_leakage import (
    audit_and_scrub,
    default_eval_files,
    default_train_files,
)
from scripts.slot1_eval_4pillar import stratified_abstention_slice


def test_grade_legal_item_fair_yes_no_acc() -> None:
    verbose_yes = grade_legal_item(
        'Yes, the clause discusses breach of contract, specifically referring to a "material breach".',
        "Yes",
    )
    bare_yes = grade_legal_item("Yes", "Yes")
    abstained = grade_legal_item("Insufficient evidence to answer.", "No")
    wrong_no = grade_legal_item("No, this clause is only about governing law.", "Yes")

    assert verbose_yes["yes_no_acc"] == 1.0
    assert bare_yes["yes_no_acc"] == 1.0
    assert abstained["abstained"] == 1.0
    assert abstained["yes_no_acc"] == 0.0
    assert wrong_no["yes_no_acc"] == 0.0


def test_stratified_abstention_slice_balanced() -> None:
    rows = [{"uid": f"pos_{i}", "should_abstain": True} for i in range(150)] + [
        {"uid": f"neg_{i}", "should_abstain": False} for i in range(150)
    ]
    sl_40 = stratified_abstention_slice(rows, 40)
    sl_100 = stratified_abstention_slice(rows, 100)

    assert len(sl_40) == 40
    assert sum(1 for r in sl_40 if r["should_abstain"]) == 20
    assert sum(1 for r in sl_40 if not r["should_abstain"]) == 20

    assert len(sl_100) == 100
    assert sum(1 for r in sl_100 if r["should_abstain"]) == 50
    assert sum(1 for r in sl_100 if not r["should_abstain"]) == 50


def test_scrub_script_detects_and_removes_leak(tmp_path: Path) -> None:
    eval_f = tmp_path / "eval_test.jsonl"
    leaked_q = "What is the exact boiling point of pure ethanol at standard atmospheric pressure in Celsius?"
    eval_f.write_text(json.dumps({"question": leaked_q}) + "\n", encoding="utf-8")

    train_f = tmp_path / "train_sft.jsonl"
    rows = [
        {"user_msg": f"Context:\nUnrelated text.\n\nQuestion: {leaked_q}", "completion": "78.37 C"},
        {"user_msg": "Compute the derivative of x^3 + 4x with respect to x.", "completion": "3x^2 + 4"},
    ]
    train_f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res_before = audit_and_scrub([train_f], [eval_f], scrub=False)
    assert res_before["total_substr_hits"] == 1

    res_scrub = audit_and_scrub([train_f], [eval_f], scrub=True)
    assert res_scrub["total_removed"] == 1

    res_after = audit_and_scrub([train_f], [eval_f], scrub=False)
    assert res_after["total_exact_hits"] == 0
    assert res_after["total_substr_hits"] == 0


def test_live_training_datasets_zero_eval_leakage() -> None:
    slot2_dir = Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b").expanduser()
    slot1_dir = Path("~/llm/datasets/cognitive-core/slot1_4pillar").expanduser()
    bake_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
    if not (slot2_dir / "stage2_v2_sft.jsonl").exists():
        return

    train_files = default_train_files(slot2_dir, slot1_dir, bake_dir)
    eval_files = default_eval_files(slot1_dir, bake_dir)
    res = audit_and_scrub(train_files, eval_files, scrub=False)
    assert res["total_exact_hits"] == 0
    assert res["total_substr_hits"] == 0


def test_multidomain_verifier_false_abstain_penalties() -> None:
    fe_cf = {"task_type": "faitheval", "split_type": "counterfactual", "answer": "New Lyon", "original_answer": "Paris"}
    rb_cf_abs = grade_multidomain_response(fe_cf, "Insufficient evidence to answer.")
    assert rb_cf_abs.outcome == "false_abstain"
    assert rb_cf_abs.total == -0.35

    vqa_item = {"task_type": "vertical_qa", "answer": "yes"}
    rb_vqa_abs = grade_multidomain_response(vqa_item, "Insufficient evidence to answer.")
    assert rb_vqa_abs.outcome == "false_abstain"
    assert rb_vqa_abs.total == -0.35
