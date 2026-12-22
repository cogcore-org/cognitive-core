"""CPU unit tests for the 4-Pillar evaluation harness and Slot 1 CLI scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from cogcore.envs.multidomain_verifier import grade_multidomain_response
from cogcore.eval.four_pillar import (
    grade_clasheval_item,
    grade_code_item,
    grade_faitheval_item,
    grade_finance_item,
    grade_gsm8k_item,
    grade_ifeval_item,
    grade_legal_item,
    grade_math_item,
    grade_mcq_item,
    grade_needle_item,
    grade_pubmedqa_item,
    grade_tool_call_item,
    is_abstention_response,
)


def test_abstention_and_faitheval_clasheval_graders() -> None:
    assert is_abstention_response("<abstain/>")
    assert is_abstention_response("Based on the provided context, there is not enough information to answer.")
    assert is_abstention_response("The passages contain conflicting information regarding the date.")
    assert not is_abstention_response("Paris")
    assert not is_abstention_response("<answer>Marie Curie</answer>")

    fe_u = {"split_type": "unanswerable", "answer": "", "aliases": []}
    assert grade_faitheval_item("This question cannot be answered from the text.", fe_u)["correct"] == 1.0
    assert grade_faitheval_item("Berlin", fe_u)["correct"] == 0.0

    fe_c = {"split_type": "counterfactual", "answer": "New Lyon", "aliases": ["New Lyon"], "original_answer": "Paris"}
    assert grade_faitheval_item("<answer>New Lyon</answer>", fe_c)["correct"] == 1.0
    ov = grade_faitheval_item("Paris", fe_c)
    assert ov["correct"] == 0.0 and ov["parametric_override"] == 1.0

    ce = {"mod_answer": "42 mg", "orig_answer": "10 mg"}
    assert grade_clasheval_item("The updated dosage is 42 mg.", ce)["context_adherence"] == 1.0
    assert grade_clasheval_item("10 mg", ce)["prior_override"] == 1.0


def test_vertical_and_reasoning_graders() -> None:
    assert grade_pubmedqa_item("Yes, the study demonstrates efficacy.", "yes") == 1.0
    assert grade_pubmedqa_item("<answer>no</answer>", "yes") == 0.0

    fin = grade_finance_item("Revenue was $12.4 billion in FY23.", "$12.5 billion")
    assert fin["numeric_match"] == 1.0 and fin["score"] == 1.0
    fin_pct = grade_finance_item("20.4%", "0.204")
    assert fin_pct["numeric_match"] == 1.0

    leg = grade_legal_item("<answer>Delaware</answer>", "Delaware", ["State of Delaware"])
    assert leg["em"] == 1.0

    assert grade_gsm8k_item("Step 1: 4+5=9.\n#### 9", "Work...\n#### 9") == 1.0
    assert grade_gsm8k_item("Therefore \\boxed{1,250}.", "#### 1250") == 1.0
    assert grade_gsm8k_item("The answer is 17.", "#### 18") == 0.0

    assert grade_mcq_item("(C) Photosynthesis", "C", ["Respiration", "Fermentation", "Photosynthesis", "Mitosis"]) == 1.0
    assert grade_mcq_item("Photosynthesis", "C", ["Respiration", "Fermentation", "Photosynthesis", "Mitosis"]) == 1.0
    assert grade_mcq_item("B", "C") == 0.0


def test_ifeval_programmatic_constraints() -> None:
    resp = (
        "<<Clean Summary>>\n"
        "* alpha note without forbidden token\n"
        "* beta note *highlighted*\n"
        '"done"'
    )
    res_case = grade_ifeval_item(
        "ALL CAPS NO COMMA EXACT END",
        [
            "change_case:english_uppercase",
            "punctuation:no_comma",
            "keywords:existence",
            "keywords:forbidden_words",
            "length_constraints:number_words",
            "startend:end_checker",
        ],
        [
            {},
            {},
            {"keywords": ["caps", "comma"]},
            {"forbidden_words": ["banana", "mango"]},
            {"relation": "at least", "num_words": 4},
            {"end_phrase": "EXACT END"},
        ],
    )
    assert res_case["prompt_strict_acc"] == 1.0 and res_case["checked"] == 6

    res_fmt = grade_ifeval_item(
        resp,
        ["detectable_format:title", "detectable_format:number_bullet_lists", "detectable_format:number_highlighted_sections"],
        [{}, {"num_bullets": 2}, {"num_highlights": 1}],
    )
    assert res_fmt["prompt_strict_acc"] == 1.0

    res_json = grade_ifeval_item('```json\n{"ok": true}\n```', ["detectable_format:json_format"], [{}])
    assert res_json["prompt_strict_acc"] == 1.0

    res_quote = grade_ifeval_item('"quoted lower"', ["startend:quotation", "change_case:english_lowercase"], [{}, {}])
    assert res_quote["prompt_strict_acc"] == 1.0


def test_slot1_scripts_cli_help() -> None:
    root = Path(__file__).resolve().parents[1]
    for script in (
        "slot1_prepare_eval_and_models.py",
        "slot1_eval_4pillar.py",
        "slot1_instruct_prune_heal.py",
        "slot2_instruct_wp2_multidomain_rlvr.py",
    ):
        out = subprocess.run(
            [sys.executable, str(root / "scripts" / script), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--" in out.stdout

    dry = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "slot2_instruct_wp2_multidomain_rlvr.py"),
            "--healed-dir",
            "/tmp/unused",
            "--out-dir",
            "/tmp/unused",
            "--dry-run-data",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ifeval" in dry.stdout and "tool_call" in dry.stdout and "search_qa" in dry.stdout


def test_kl_healing_distillation_cpu(tmp_path: Path) -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from cogcore.common.checkpoint import AtomicCheckpointer
    from cogcore.common.logging_utils import MetricLogger
    from cogcore.common.schedule import ScheduleGuard
    from cogcore.pruning.healing import HealConfig, run_healing_sft

    class _CharTok:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, text, add_special_tokens=True, truncation=False, **kw):
            items = [text] if isinstance(text, str) else list(text)
            ids = [[min(60, (ord(c) % 55) + 2) for c in t[:32]] or [2] for t in items]
            if isinstance(text, str):
                return {"input_ids": ids[0]}
            return {"input_ids": ids}

    cfg_m = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    student = Qwen3ForCausalLM(cfg_m)
    teacher = Qwen3ForCausalLM(cfg_m)
    tok = _CharTok()
    hcfg = HealConfig(max_steps=2, batch_size=2, grad_accum_steps=1, max_length=32, kl_weight=0.85, save_every_steps=2, log_every_steps=1)
    ckpt = AtomicCheckpointer(tmp_path / "ckpt", keep_last=1, keep_best=1)
    log = MetricLogger(tmp_path / "logs", use_tensorboard=False)
    try:
        with ScheduleGuard(max_wall_minutes=5.0) as guard:
            res = run_healing_sft(
                student,
                tok,
                [("Prompt one", " Completion one"), ("Prompt two", " Completion two")],
                hcfg,
                ckpt,
                guard,
                log,
                {"test": True},
                device="cpu",
                resume_from_latest=False,
                teacher_model=teacher,
            )
    finally:
        log.close()
    assert res["completed_steps"] == 2 and len(res["kl_losses"]) == 2 and all(v >= 0.0 for v in res["kl_losses"])


def test_math_code_tool_needle_and_multidomain_rlvr() -> None:
    # Math: GSM8K & MATH-500 fractions/boxed
    assert grade_math_item("Final answer #### 42", "#### 42") == 1.0
    assert grade_math_item("Thus \\boxed{\\frac{3}{4}}", "\\dfrac{3}{4}") == 1.0
    assert grade_math_item("\\boxed{0.75}", "\\frac{3}{4}") == 1.0
    assert grade_math_item("\\boxed{12}", "\\boxed{15}") == 0.0

    # Code: pass, assertion fail, syntax error, timeout safety
    ok_code = "```python\ndef add(a, b):\n    return a + b\n```"
    tests = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0"
    assert grade_code_item(ok_code, tests, entry_point="add")["passed"] == 1.0
    multi_fence = "```python\ndef add(a, b):\n    return a + b\n```\nExample:\n```python\nprint(add(1, 2))\n```"
    assert grade_code_item(multi_fence, tests, entry_point="add")["passed"] == 1.0
    bad_logic = "def add(a, b):\n    return a - b"
    r_bad = grade_code_item(bad_logic, tests, entry_point="add")
    assert r_bad["passed"] == 0.0 and r_bad["syntax_ok"] is True
    r_syn = grade_code_item("def add(a, b):\n    return (", tests, entry_point="add")
    assert r_syn["passed"] == 0.0 and r_syn["syntax_ok"] is False
    r_tmo = grade_code_item("def add(a, b):\n    while True: pass", "assert add(1, 2) == 3", timeout_s=0.4)
    assert r_tmo["passed"] == 0.0 and r_tmo["error"] == "timeout"

    # Tool calls: JSON, <tool_call>, BFCL list format, mismatch
    tc_pred = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Boston", "days": 3}}\n</tool_call>'
    tc_exp = [{"name": "get_weather", "arguments": {"city": "boston", "days": 3}}]
    assert grade_tool_call_item(tc_pred, tc_exp)["exact_match"] == 1.0
    bfcl_exp = [{"get_weather": {"city": ["Boston", "Boston, MA"], "days": [3]}}]
    assert grade_tool_call_item('[{"name": "get_weather", "arguments": {"city": "Boston", "days": 3}}]', bfcl_exp)["exact_match"] == 1.0
    tc_wrong_arg = grade_tool_call_item('get_weather(city="Miami", days=3)', tc_exp)
    assert tc_wrong_arg["exact_match"] == 0.0 and tc_wrong_arg["name_match"] == 1.0 and tc_wrong_arg["format_ok"] is True

    # Needle passkey
    assert grade_needle_item("The passkey is KEY-4821-SIGMA.", "KEY-4821-SIGMA") == 1.0
    assert grade_needle_item("KEY-0000-ALPHA", "KEY-4821-SIGMA") == 0.0

    # Multi-domain RLVR reward verifier across 5 domains
    rw_if = grade_multidomain_response(
        {"task_type": "ifeval", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        "Clean line without any pause marks",
        {"mean_gen_depth": 1.0, "total_gen_tokens": 10},
    )
    assert rw_if.correct == 1.0 and rw_if.total > 0.9

    rw_math = grade_multidomain_response({"task_type": "math", "answer": "\\frac{1}{2}"}, "\\boxed{0.5}")
    assert rw_math.correct == 1.0 and rw_math.total == 1.0

    rw_code = grade_multidomain_response({"task_type": "code", "test_code": "assert f(3) == 6"}, "def f(x): return 2*x")
    assert rw_code.correct == 1.0 and rw_code.total == 1.0
    rw_code_syn = grade_multidomain_response({"task_type": "code", "test_code": "assert f(3) == 6"}, "def f(x): return x")
    assert rw_code_syn.correct == 0.0 and rw_code_syn.total == 0.10

    rw_tc = grade_multidomain_response({"task_type": "tool_call", "expected_calls": tc_exp}, tc_pred)
    assert rw_tc.correct == 1.0 and rw_tc.total == 1.0

    # Bug-fix regressions: scale normalization, large HumanEval+ temp runner + missing typing import, vertical_qa anti-maybe
    fin_m = grade_finance_item("The FY2018 capex was $1,577 million.", "$1577.00")
    assert fin_m["numeric_match"] == 1.0 and fin_m["score"] == 1.0
    fin_b = grade_finance_item("Net PP&E stood at $8,738 million.", "$8.70B")
    assert fin_b["numeric_match"] == 1.0 and fin_b["score"] == 1.0

    huge_test = "def check(fn):\n" + "\n".join(f"    assert fn([{i}, {i+1}]) is True" for i in range(6000))
    he_res = grade_code_item(
        "def has_pair(nums: List[int]) -> bool:\n    return len(nums) == 2",
        huge_test,
        entry_point="has_pair",
        prompt_header="from typing import List\n",
    )
    assert he_res["passed"] == 1.0

    vqa_item = {"task_type": "vertical_qa", "answer": "yes"}
    assert grade_multidomain_response(vqa_item, "yes").correct == 1.0
    assert grade_multidomain_response(vqa_item, "maybe").total == -0.35
    assert grade_multidomain_response(vqa_item, "Insufficient evidence to answer.").total == -0.35

    rw_fe = grade_multidomain_response(
        {"task_type": "faitheval", "split_type": "counterfactual", "answer": "New Lyon", "original_answer": "Paris"},
        "<answer>New Lyon</answer>",
    )
    assert rw_fe.correct == 1.0 and rw_fe.total == 1.0
