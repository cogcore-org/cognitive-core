"""Unit tests for Stage-2 v2 leak-free alignment corpus builders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from build_stage2_v2_dataset import (
    _SYS_ABSTAIN,
    collect_eval_hashes,
    generate_finance_v2_rows,
    generate_legal_v2_rows,
    generate_logic_cot_rows,
    generate_verified_ifeval_rows,
    norm_prefix_hash,
)
from cogcore.eval.four_pillar import grade_ifeval_item


def test_verified_ifeval_rows_pass_strict_checker() -> None:
    rows = generate_verified_ifeval_rows(n=36, seed=7)
    assert len(rows) == 36
    for row in rows:
        res = grade_ifeval_item(row["completion"], row["_inst_ids"], row["_kwargs"])
        assert res["prompt_strict_acc"] == 1.0


def test_legal_and_finance_v2_calibration_under_sys_abstain() -> None:
    leg = generate_legal_v2_rows(n=20, seed=11)
    assert len(leg) == 20
    assert {r["completion"] for r in leg} == {"Yes", "No"}
    assert all(r["system_msg"] == _SYS_ABSTAIN for r in leg)

    fin = generate_finance_v2_rows(n_ans=20, n_unans=6, seed=11)
    ans_rows = [r for r in fin if r["domain"] == "finance_v2"]
    unans_rows = [r for r in fin if r["domain"] == "finance_v2_unans"]
    assert len(ans_rows) == 20 and len(unans_rows) == 6
    assert any(r["system_msg"] == _SYS_ABSTAIN for r in ans_rows)
    assert all(r["completion"] != "Insufficient evidence to answer." for r in ans_rows)
    assert all(r["system_msg"] == _SYS_ABSTAIN and r["completion"] == "Insufficient evidence to answer." for r in unans_rows)


def test_logic_cot_rows_and_eval_hash_guard(tmp_path: Path) -> None:
    logic = generate_logic_cot_rows(n=12, seed=5)
    assert len(logic) == 12
    assert all("Answer: (" in r["completion"] for r in logic)

    ev_file = tmp_path / "math500_test.jsonl"
    q_txt = "Find all integers n such that gcd(n + 7, 2n + 1) is greater than 1."
    ev_file.write_text(json.dumps({"problem": q_txt}) + "\n", encoding="utf-8")
    hashes = collect_eval_hashes(tmp_path)
    assert norm_prefix_hash(q_txt) in hashes
