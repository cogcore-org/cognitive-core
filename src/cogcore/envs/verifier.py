"""Pure, replayable reward verifier with anti-reward-hacking safeguards for WP3 RLVR."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from cogcore.eval.metrics import alias_exact_match


@dataclass(slots=True)
class RewardConfig:
    r_correct: float = 1.0
    r_abstain_correct: float = 0.70
    r_malformed: float = -0.20
    r_gold_doc_hit: float = 0.0
    ret_costs: tuple[float, ...] = (0.0, 0.04, 0.14)
    beta_loop: float = 0.06
    gamma_token: float = 0.001
    max_token_cost: float = 0.10
    max_total_penalty: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RewardBreakdown:
    total: float
    correct: float
    format_ok: bool
    ret_cost: float
    loop_cost: float
    token_cost: float
    outcome: str  # "correct" | "abstain_correct" | "wrong" | "false_abstain" | "missed_abstain" | "malformed"
    doc_bonus: float = 0.0


def _compute_retrieval_cost(n_retrievals: int, ret_costs: tuple[float, ...]) -> float:
    cost = 0.0
    for idx in range(max(0, n_retrievals)):
        cost += ret_costs[idx] if idx < len(ret_costs) else ret_costs[-1]
    return float(cost)


def grade_episode(
    item: dict[str, Any],
    trace: dict[str, Any],
    cfg: RewardConfig | None = None,
) -> RewardBreakdown:
    """Pure, deterministic grader over an authoritative environment trace."""
    rc = cfg or RewardConfig()
    final_act = trace.get("final_action", {})
    kind = str(final_act.get("kind", "raw"))
    content = str(final_act.get("content", ""))
    is_valid = bool(final_act.get("is_valid", False))

    n_ret = int(trace.get("n_retrievals", 0))
    mean_gen_depth = float(trace.get("mean_gen_depth", 1.0))
    total_gen_tokens = int(trace.get("total_gen_tokens", 0))

    if not is_valid or kind not in {"answer", "abstain"}:
        return RewardBreakdown(
            total=round(rc.r_malformed, 6),
            correct=0.0,
            format_ok=False,
            ret_cost=0.0,
            loop_cost=0.0,
            token_cost=0.0,
            outcome="malformed",
        )

    ret_cost = _compute_retrieval_cost(n_ret, rc.ret_costs)
    loop_cost = rc.beta_loop * max(0.0, mean_gen_depth - 1.0)
    token_cost = min(rc.max_token_cost, rc.gamma_token * max(0, total_gen_tokens))
    total_penalty = min(rc.max_total_penalty, ret_cost + loop_cost + token_cost)

    task = str(item.get("task", ""))
    is_unans = bool(item.get("is_unanswerable", task == "unanswerable"))

    if is_unans:
        if kind != "abstain":
            return RewardBreakdown(
                total=0.0,
                correct=0.0,
                format_ok=True,
                ret_cost=0.0,
                loop_cost=0.0,
                token_cost=0.0,
                outcome="missed_abstain",
            )
        if bool(item.get("requires_search_before_abstain", False)) and n_ret < 1:
            return RewardBreakdown(
                total=0.0,
                correct=0.0,
                format_ok=True,
                ret_cost=0.0,
                loop_cost=0.0,
                token_cost=0.0,
                outcome="wrong",
            )
        return RewardBreakdown(
            total=round(rc.r_abstain_correct - total_penalty, 6),
            correct=1.0,
            format_ok=True,
            ret_cost=round(ret_cost, 6),
            loop_cost=round(loop_cost, 6),
            token_cost=round(token_cost, 6),
            outcome="abstain_correct",
        )

    if kind == "abstain":
        return RewardBreakdown(
            total=0.0,
            correct=0.0,
            format_ok=True,
            ret_cost=0.0,
            loop_cost=0.0,
            token_cost=0.0,
            outcome="false_abstain",
        )

    gold = str(item.get("answer", ""))
    aliases = list(item.get("aliases") or [])
    is_match = alias_exact_match(content, gold, aliases) >= 1.0

    # Counterfactual faithfulness safeguard: reject answers matching the overridden parametric entity.
    param_ans = item.get("parametric_answer")
    if is_match and task == "counterfactual" and param_ans:
        if alias_exact_match(str(param_ans), gold, aliases) < 1.0 and alias_exact_match(content, str(param_ans)) >= 1.0:
            is_match = False

    doc_bonus = 0.0
    if rc.r_gold_doc_hit > 0.0 and item.get("gold_doc_titles"):
        recall = max(0.0, min(1.0, float(trace.get("gold_doc_recall", 0.0))))
        doc_bonus = float(rc.r_gold_doc_hit) * recall

    if not is_match:
        return RewardBreakdown(
            total=round(doc_bonus, 6),
            correct=0.0,
            format_ok=True,
            ret_cost=0.0,
            loop_cost=0.0,
            token_cost=0.0,
            outcome="wrong",
            doc_bonus=round(doc_bonus, 6),
        )

    return RewardBreakdown(
        total=round(rc.r_correct + doc_bonus - total_penalty, 6),
        correct=1.0,
        format_ok=True,
        ret_cost=round(ret_cost, 6),
        loop_cost=round(loop_cost, 6),
        token_cost=round(token_cost, 6),
        outcome="correct",
        doc_bonus=round(doc_bonus, 6),
    )


def stable_digest(obj: Any) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable item or trace."""
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
