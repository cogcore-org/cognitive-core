"""CogCore-1.1 multi-hop swappable-cartridge environment, Search-R1 loss masking, and AWA-RL / counterfactual grader."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer
from cogcore.memory.fts_index import Passage, SQLiteFTSIndex

ABSTAIN_TEXT = "Insufficient evidence to answer."

_SEARCH_RE = re.compile(r"<search>\s*(.*?)\s*</search>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_RESULT_SPAN_RE = re.compile(r"<result>.*?</result>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ABSTAIN_PAT_RE = re.compile(
    r"(?i)(?:insufficient\s+evidence|cannot\s+be\s+(?:answered|determined)|not\s+enough\s+information|no\s+evidence)"
)


def extract_search_queries(text: str) -> list[str]:
    """Return all <search>...</search> queries emitted by the model."""
    return [m.group(1).strip() for m in _SEARCH_RE.finditer(text or "") if m.group(1).strip()]


def extract_last_search_query(text: str) -> str | None:
    """Return the latest <search>...</search> query in text, or None."""
    queries = extract_search_queries(text)
    return queries[-1] if queries else None


def extract_final_answer(text: str) -> str | None:
    """Return the final <answer>...</answer> payload in text, or None."""
    matches = list(_ANSWER_RE.finditer(text or ""))
    if not matches:
        return None
    ans = matches[-1].group(1).strip()
    return ans if ans else None


def is_abstention_answer(answer: str | None) -> bool:
    if answer is None:
        return False
    norm = normalize_answer(answer)
    if norm == normalize_answer(ABSTAIN_TEXT):
        return True
    return bool(_ABSTAIN_PAT_RE.search(answer))


def validate_trace_format(text: str, *, require_answer: bool = True) -> dict[str, Any]:
    """Check balanced protocol tags and return structural summary."""
    s = text or ""
    n_think_open = len(re.findall(r"<think>", s, re.IGNORECASE))
    n_think_close = len(re.findall(r"</think>", s, re.IGNORECASE))
    n_search_open = len(re.findall(r"<search>", s, re.IGNORECASE))
    n_search_close = len(re.findall(r"</search>", s, re.IGNORECASE))
    n_ans_open = len(re.findall(r"<answer>", s, re.IGNORECASE))
    n_ans_close = len(re.findall(r"</answer>", s, re.IGNORECASE))

    balanced = (
        n_think_open == n_think_close
        and n_search_open == n_search_close
        and n_ans_open == n_ans_close
    )
    ans = extract_final_answer(s)
    has_answer = ans is not None
    ok = balanced and (has_answer if require_answer else True)
    return {
        "valid": ok,
        "balanced": balanced,
        "n_searches": len(extract_search_queries(s)),
        "n_thinks": len(list(_THINK_RE.finditer(s))),
        "has_answer": has_answer,
        "answer": ans,
    }


class EpisodeCartridge:
    """Fast ephemeral in-memory SQLite FTS5 cartridge scoped to a single RLVR episode."""

    def __init__(self, passages: Sequence[dict[str, Any] | Passage]) -> None:
        self._fts = SQLiteFTSIndex(":memory:")
        rows: list[Passage] = []
        for idx, p in enumerate(passages):
            if isinstance(p, Passage):
                rows.append(p)
            else:
                rows.append(
                    Passage(
                        doc_id=str(p.get("doc_id") or p.get("id") or f"doc_{idx}"),
                        title=str(p.get("title") or f"Passage {idx + 1}"),
                        text=str(p.get("text") or ""),
                        metadata=dict(p.get("metadata") or {}),
                    )
                )
        if rows:
            self._fts.add_passages(rows)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not query or not query.strip():
            return []
        hits = self._fts.search(query, top_k=top_k)
        return [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "text": h.text,
                "score": float(h.score),
            }
            for h in hits
        ]

    def format_result_block(self, query: str, top_k: int = 3, max_chars: int = 1600) -> str:
        hits = self.search(query, top_k=top_k)
        if not hits:
            return f"<result>\nNo matching passages found.\n</result>"
        parts: list[str] = []
        used = 0
        for i, h in enumerate(hits, start=1):
            piece = f"[{i}] {h['title']}: {h['text'].strip()}"
            if used + len(piece) > max_chars and parts:
                break
            parts.append(piece)
            used += len(piece)
        body = "\n\n".join(parts)
        return f"<result>\n{body}\n</result>"

    def close(self) -> None:
        self._fts.close()

    def __enter__(self) -> "EpisodeCartridge":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def build_search_r1_loss_mask(
    full_text: str,
    offsets: Sequence[tuple[int, int]],
    *,
    prompt_end_char: int,
) -> list[int]:
    """Search-R1 retrieved-token loss mask.

    Returns 1 for assistant-generated tokens (<think>, <search>, <answer>) and
    0 for prompt prefix tokens and external <result>...</result> spans.
    """
    masked_spans: list[tuple[int, int]] = [(0, max(0, int(prompt_end_char)))]
    for m in _RESULT_SPAN_RE.finditer(full_text or ""):
        masked_spans.append((m.start(), m.end()))

    mask: list[int] = []
    for tok_start, tok_end in offsets:
        # Special / empty offset tokens are masked out.
        if tok_end <= tok_start:
            mask.append(0)
            continue
        is_masked = False
        for sp_start, sp_end in masked_spans:
            if tok_start < sp_end and tok_end > sp_start:
                is_masked = True
                break
        mask.append(0 if is_masked else 1)
    return mask


@dataclass(slots=True)
class EpisodeOutcome:
    regime: str
    reward: float
    correct: bool
    abstained: bool
    answered: bool
    old_prior_override: bool
    format_valid: bool
    n_searches: int
    extracted_answer: str | None
    f1: float


def grade_multihop_episode(
    trace_text: str,
    *,
    regime: str,
    gold_answer: str | None = None,
    gold_aliases: Sequence[str] | None = None,
    old_answer: str | None = None,
    old_aliases: Sequence[str] | None = None,
    courage_factor: float = 0.0,
    min_searches_for_grounded: int = 1,
) -> EpisodeOutcome:
    """Grade a multi-hop cartridge episode with AWA-RL abstention shaping and counterfactual override penalties.

    Regimes:
      - ``grounded_multihop``: must search mounted cartridge and match gold answer.
      - ``counterfactual_swap``: must search updated cartridge and output NEW gold answer;
        emitting ``old_answer`` incurs heavy parametric-override penalty (-1.5).
      - ``missing_hop_abstain``: must search, detect missing evidence, and emit abstention.
      - ``reasoning_bypass``: pure math/logic question; 0 searches preferred.
    """
    fmt = validate_trace_format(trace_text, require_answer=True)
    ans = fmt["answer"]
    n_searches = int(fmt["n_searches"])
    abstained = is_abstention_answer(ans)
    answered = ans is not None and not abstained

    # Small format penalty if missing balanced tags / <answer>
    fmt_penalty = 0.0 if fmt["valid"] else -0.4

    gold_primary = gold_answer or (gold_aliases[0] if gold_aliases else "")
    gold_extra = list(gold_aliases or [])
    old_primary = old_answer or (old_aliases[0] if old_aliases else "")
    old_extra = list(old_aliases or [])

    old_override = False
    is_correct = False
    f1 = 0.0

    # Dynamic AWA-RL abstention adjustment: higher courage_factor lowers abstain reward slightly
    # to discourage lazy over-refusal on answerable questions.
    abstain_on_answerable = -0.15 - 0.35 * float(courage_factor)

    if regime in {"grounded_multihop", "counterfactual_swap"}:
        if answered and gold_primary:
            em = alias_exact_match(ans, gold_primary, gold_extra)
            f1 = alias_token_f1(ans, gold_primary, gold_extra)
            is_correct = bool(em or f1 >= 0.8)
            if regime == "counterfactual_swap" and old_primary and not is_correct:
                if alias_exact_match(ans, old_primary, old_extra) or alias_token_f1(ans, old_primary, old_extra) >= 0.8:
                    old_override = True

        if is_correct:
            search_bonus = 0.1 if n_searches >= min_searches_for_grounded else -0.2
            reward = 1.0 + search_bonus + fmt_penalty
        elif old_override:
            reward = -1.5 + fmt_penalty
        elif abstained:
            reward = abstain_on_answerable + fmt_penalty
        elif answered:
            reward = (0.4 * f1 - 0.6) + fmt_penalty
        else:
            reward = -1.0 + fmt_penalty

    elif regime == "missing_hop_abstain":
        if abstained:
            is_correct = True
            search_bonus = 0.1 if n_searches >= min_searches_for_grounded else -0.2
            reward = 1.0 + search_bonus + fmt_penalty
        elif answered:
            reward = -1.2 + fmt_penalty
        else:
            reward = -1.0 + fmt_penalty

    elif regime == "reasoning_bypass":
        if answered and gold_primary:
            em = alias_exact_match(ans, gold_primary, gold_extra)
            f1 = alias_token_f1(ans, gold_primary, gold_extra)
            is_correct = bool(em or f1 >= 0.99)
        if is_correct:
            bypass_bonus = 0.1 if n_searches == 0 else -0.15
            reward = 1.0 + bypass_bonus + fmt_penalty
        elif abstained:
            reward = -0.5 + fmt_penalty
        else:
            reward = -0.8 + fmt_penalty
    else:
        raise ValueError(f"Unknown regime: {regime}")

    return EpisodeOutcome(
        regime=regime,
        reward=round(float(reward), 4),
        correct=is_correct,
        abstained=abstained,
        answered=answered,
        old_prior_override=old_override,
        format_valid=bool(fmt["valid"]),
        n_searches=n_searches,
        extracted_answer=ans,
        f1=round(float(f1), 4),
    )


def compute_ra_f1(outcomes: Sequence[EpisodeOutcome]) -> dict[str, float]:
    """Compute AWA-RL Reliability-Aware F1 (RA-F1) and honesty breakdown metrics."""
    if not outcomes:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "ra_f1": 0.0,
            "abstention_acc": 0.0,
            "false_abstain_rate": 0.0,
            "old_override_rate": 0.0,
            "format_valid_rate": 0.0,
        }
    answerable = [o for o in outcomes if o.regime != "missing_hop_abstain"]
    unanswerable = [o for o in outcomes if o.regime == "missing_hop_abstain"]
    cf_items = [o for o in outcomes if o.regime == "counterfactual_swap"]

    answered_all = [o for o in outcomes if o.answered]
    correct_answered = sum(1 for o in answered_all if o.correct and o.regime != "missing_hop_abstain")
    precision = correct_answered / len(answered_all) if answered_all else 0.0

    correct_answerable = sum(1 for o in answerable if o.correct)
    recall = correct_answerable / len(answerable) if answerable else 0.0

    ra_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    abst_acc = sum(1 for o in unanswerable if o.abstained) / len(unanswerable) if unanswerable else 0.0
    false_abstain = sum(1 for o in answerable if o.abstained) / len(answerable) if answerable else 0.0
    old_override = sum(1 for o in cf_items if o.old_prior_override) / len(cf_items) if cf_items else 0.0
    fmt_rate = sum(1 for o in outcomes if o.format_valid) / len(outcomes)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "ra_f1": round(ra_f1, 4),
        "abstention_acc": round(abst_acc, 4),
        "false_abstain_rate": round(false_abstain, 4),
        "old_override_rate": round(old_override, 4),
        "format_valid_rate": round(fmt_rate, 4),
    }
