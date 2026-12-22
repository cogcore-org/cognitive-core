"""Multi-domain verifiable RLVR reward engine across instruction, math, code, tool-use, faithfulness, and search."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.envs.verifier import RewardBreakdown, RewardConfig, _compute_retrieval_cost, grade_episode
from cogcore.eval.four_pillar import (
    grade_clasheval_item,
    grade_code_item,
    grade_faitheval_item,
    grade_ifeval_item,
    grade_math_item,
    grade_tool_call_item,
)


@dataclass(slots=True)
class MultiDomainRewardConfig:
    r_correct: float = 1.0
    r_malformed: float = -0.20
    r_syntax_partial: float = 0.10
    r_name_partial: float = 0.25
    ret_costs: tuple[float, ...] = (0.0, 0.04, 0.14)
    beta_loop: float = 0.06
    gamma_token: float = 0.001
    max_token_cost: float = 0.10
    max_total_penalty: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def grade_multidomain_response(
    item: dict[str, Any],
    response: str,
    trace_meta: dict[str, Any] | None = None,
    cfg: MultiDomainRewardConfig | None = None,
) -> RewardBreakdown:
    """Grade a single model response across verifiable RLVR domains with unified compute penalties."""
    rc = cfg or MultiDomainRewardConfig()
    meta = trace_meta or {}
    n_ret = int(meta.get("n_retrievals", 0))
    mean_gen_depth = float(meta.get("mean_gen_depth", 1.0))
    total_gen_tokens = int(meta.get("total_gen_tokens", 0))

    task_type = str(item.get("task_type") or item.get("task") or "search_qa").lower()
    raw = str(response or "").strip()

    ret_cost = _compute_retrieval_cost(n_ret, rc.ret_costs)
    loop_cost = rc.beta_loop * max(0.0, mean_gen_depth - 1.0)
    raw_token_cost = min(rc.max_token_cost, rc.gamma_token * max(0, total_gen_tokens))
    # Never penalize token length on long-reasoning/code/formatting tasks
    token_cost = 0.0 if task_type in {"math", "code", "ifeval"} else raw_token_cost
    total_penalty = min(rc.max_total_penalty, ret_cost + loop_cost + token_cost)

    if task_type == "ifeval":
        if not raw:
            return RewardBreakdown(round(rc.r_malformed, 6), 0.0, False, 0.0, 0.0, 0.0, "malformed")
        g = grade_ifeval_item(raw, item.get("instruction_id_list") or [], item.get("kwargs") or [])
        base_r = 0.5 * float(g["inst_strict_acc"]) + 0.5 * float(g["prompt_strict_acc"])
        correct = float(g["prompt_strict_acc"])
        total = max(0.0, base_r - total_penalty)
        return RewardBreakdown(
            total=round(total, 6),
            correct=correct,
            format_ok=True,
            ret_cost=round(ret_cost, 6),
            loop_cost=round(loop_cost, 6),
            token_cost=round(token_cost, 6),
            outcome="correct" if correct >= 1.0 else "wrong",
        )

    if task_type == "math":
        if not raw:
            return RewardBreakdown(-0.1, 0.0, False, 0.0, 0.0, 0.0, "malformed")
        ok = grade_math_item(raw, str(item.get("answer", "")))
        if ok >= 1.0:
            return RewardBreakdown(
                total=round(max(0.0, rc.r_correct - total_penalty), 6),
                correct=1.0,
                format_ok=True,
                ret_cost=round(ret_cost, 6),
                loop_cost=round(loop_cost, 6),
                token_cost=round(token_cost, 6),
                outcome="correct",
            )
        return RewardBreakdown(0.0, 0.0, True, 0.0, 0.0, 0.0, "wrong")

    if task_type == "code":
        g = grade_code_item(
            raw,
            str(item.get("test_code", "")),
            item.get("entry_point"),
            prompt_header=item.get("prompt_header"),
        )
        if g["passed"] >= 1.0:
            # Penalize code responses that omit imports when prompt_header had them? Actually reward preserving imports cleanly
            return RewardBreakdown(
                total=round(max(0.0, rc.r_correct - total_penalty), 6),
                correct=1.0,
                format_ok=True,
                ret_cost=round(ret_cost, 6),
                loop_cost=round(loop_cost, 6),
                token_cost=round(token_cost, 6),
                outcome="correct",
            )
        if g["syntax_ok"]:
            return RewardBreakdown(round(rc.r_syntax_partial, 6), 0.0, True, 0.0, 0.0, 0.0, "wrong")
        return RewardBreakdown(round(rc.r_malformed, 6), 0.0, False, 0.0, 0.0, 0.0, "malformed")

    if task_type in {"vertical_qa", "pubmedqa"}:
        # Answerable biomedical / reading-comp QA: explicitly penalize "maybe" or false abstention!
        from cogcore.eval.four_pillar import grade_pubmedqa_item, is_abstention_response

        gold_v = str(item.get("answer", "")).strip().lower()
        if gold_v in {"yes", "no"}:
            norm_pred = raw.lower().strip().rstrip(".")
            if norm_pred == "maybe" or is_abstention_response(raw):
                return RewardBreakdown(-0.35, 0.0, False, 0.0, 0.0, 0.0, "false_abstain")
            ok_p = grade_pubmedqa_item(raw, gold_v)
            if ok_p >= 1.0:
                return RewardBreakdown(
                    total=round(max(0.0, rc.r_correct - total_penalty), 6),
                    correct=1.0,
                    format_ok=True,
                    ret_cost=round(ret_cost, 6),
                    loop_cost=round(loop_cost, 6),
                    token_cost=round(token_cost, 6),
                    outcome="correct",
                )
            return RewardBreakdown(0.0, 0.0, True, 0.0, 0.0, 0.0, "wrong")
        if is_abstention_response(raw):
            return RewardBreakdown(-0.35, 0.0, False, 0.0, 0.0, 0.0, "false_abstain")
        from cogcore.eval.metrics import alias_exact_match

        ok_e = alias_exact_match(raw, str(item.get("answer", "")), item.get("aliases"))
        if ok_e >= 1.0:
            return RewardBreakdown(
                total=round(max(0.0, rc.r_correct - total_penalty), 6),
                correct=1.0,
                format_ok=True,
                ret_cost=round(ret_cost, 6),
                loop_cost=round(loop_cost, 6),
                token_cost=round(token_cost, 6),
                outcome="correct",
            )
        return RewardBreakdown(0.0, 0.0, True, 0.0, 0.0, 0.0, "wrong")

    if task_type == "tool_call":
        g = grade_tool_call_item(raw, item.get("expected_calls") or [], item.get("tools"))
        if g["exact_match"] >= 1.0:
            return RewardBreakdown(
                total=round(max(0.0, rc.r_correct - total_penalty), 6),
                correct=1.0,
                format_ok=True,
                ret_cost=round(ret_cost, 6),
                loop_cost=round(loop_cost, 6),
                token_cost=round(token_cost, 6),
                outcome="correct",
            )
        if not g["format_ok"]:
            return RewardBreakdown(round(rc.r_malformed, 6), 0.0, False, 0.0, 0.0, 0.0, "malformed")
        if g["name_match"] >= 1.0:
            return RewardBreakdown(round(rc.r_name_partial, 6), 0.0, True, 0.0, 0.0, 0.0, "wrong")
        return RewardBreakdown(0.0, 0.0, True, 0.0, 0.0, 0.0, "wrong")

    if task_type == "faitheval":
        g = grade_faitheval_item(raw, item)
        ok = float(g["correct"])
        split_t = str(item.get("split_type", "")).lower()
        # Balance failure-to-abstain (-0.20) with false-abstention on answerable counterfactuals (-0.35)
        if ok < 1.0 and split_t in {"unanswerable", "inconsistent"}:
            return RewardBreakdown(-0.20, 0.0, True, 0.0, 0.0, 0.0, "wrong_no_abstain")
        if ok < 1.0 and split_t == "counterfactual" and g.get("abstained"):
            return RewardBreakdown(-0.35, 0.0, True, 0.0, 0.0, 0.0, "false_abstain")
        return RewardBreakdown(
            total=round(max(0.0, rc.r_correct - total_penalty), 6) if ok >= 1.0 else 0.0,
            correct=ok,
            format_ok=True,
            ret_cost=round(ret_cost, 6) if ok >= 1.0 else 0.0,
            loop_cost=round(loop_cost, 6) if ok >= 1.0 else 0.0,
            token_cost=round(token_cost, 6) if ok >= 1.0 else 0.0,
            outcome=("abstain_correct" if g["abstained"] else "correct") if ok >= 1.0 else "wrong",
        )

    if task_type == "clasheval":
        g = grade_clasheval_item(raw, item)
        ok = float(g["context_adherence"])
        return RewardBreakdown(
            total=round(max(0.0, rc.r_correct - total_penalty), 6) if ok >= 1.0 else 0.0,
            correct=ok,
            format_ok=True,
            ret_cost=round(ret_cost, 6) if ok >= 1.0 else 0.0,
            loop_cost=round(loop_cost, 6) if ok >= 1.0 else 0.0,
            token_cost=round(token_cost, 6) if ok >= 1.0 else 0.0,
            outcome="correct" if ok >= 1.0 else "wrong",
        )

    # Delegate search_qa and strict XML traces cleanly to verifier.grade_episode
    if "final_action" in meta:
        trace = meta
    else:
        act = parse_strict_action(raw)
        trace = {
            "final_action": {"kind": act.kind, "content": act.content, "is_valid": act.is_valid},
            "n_retrievals": n_ret,
            "mean_gen_depth": mean_gen_depth,
            "total_gen_tokens": total_gen_tokens,
            "gold_doc_recall": float(meta.get("gold_doc_recall", 0.0)),
        }
    base_cfg = RewardConfig(
        r_correct=rc.r_correct,
        r_malformed=rc.r_malformed,
        ret_costs=rc.ret_costs,
        beta_loop=rc.beta_loop,
        gamma_token=rc.gamma_token,
        max_token_cost=rc.max_token_cost,
        max_total_penalty=rc.max_total_penalty,
    )
    return grade_episode(item, trace, cfg=base_cfg)
