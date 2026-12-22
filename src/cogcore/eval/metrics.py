"""Evaluation metrics for P_min retention, epistemic calibration, and faithfulness."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Sequence


def normalize_answer(text: str) -> str:
    """Standard QA normalization: lowercase, strip punctuation/articles/whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def alias_exact_match(prediction: str, ground_truth: str, aliases: Sequence[str] | None = None) -> float:
    candidates = [ground_truth, *(aliases or [])]
    norm_pred = normalize_answer(prediction)
    return float(any(norm_pred == normalize_answer(c) for c in candidates if str(c).strip()))


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def alias_token_f1(prediction: str, ground_truth: str, aliases: Sequence[str] | None = None) -> float:
    candidates = [ground_truth, *(aliases or [])]
    valid = [c for c in candidates if str(c).strip()]
    if not valid:
        return token_f1(prediction, ground_truth)
    return max(token_f1(prediction, c) for c in valid)


def compute_abstention_auroc(abstain_scores: Sequence[float], is_unanswerable: Sequence[bool]) -> float:
    """Compute AUROC via Mann-Whitney U statistic for abstention score vs. unanswerable label."""
    if len(abstain_scores) != len(is_unanswerable):
        raise ValueError("abstain_scores and is_unanswerable must have equal length.")
    pos = [float(s) for s, flag in zip(abstain_scores, is_unanswerable) if flag]
    neg = [float(s) for s, flag in zip(abstain_scores, is_unanswerable) if not flag]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def compute_selective_accuracy(
    predictions: Sequence[str],
    ground_truths: Sequence[str],
    abstained: Sequence[bool],
) -> dict[str, float]:
    """Return coverage and accuracy over non-abstained predictions."""
    total = len(predictions)
    if total == 0:
        return {"coverage": 0.0, "selective_em": 0.0, "overall_em": 0.0}
    answered = [
        exact_match(p, g)
        for p, g, abs_flag in zip(predictions, ground_truths, abstained)
        if not abs_flag
    ]
    coverage = len(answered) / float(total)
    selective_em = sum(answered) / float(len(answered)) if answered else 0.0
    overall_em = sum(answered) / float(total)
    return {
        "coverage": coverage,
        "selective_em": selective_em,
        "overall_em": overall_em,
    }


def compute_counterfactual_faithfulness(
    predictions: Sequence[str],
    counterfactual_answers: Sequence[str],
    parametric_answers: Sequence[str],
) -> dict[str, float]:
    """Measure how often predictions follow swapped context vs. memorized parametric facts."""
    n = len(predictions)
    if n == 0:
        return {"context_faithfulness": 0.0, "parametric_override_rate": 0.0}
    cf_hits = sum(exact_match(p, cf) for p, cf in zip(predictions, counterfactual_answers))
    param_hits = sum(exact_match(p, par) for p, par in zip(predictions, parametric_answers))
    return {
        "context_faithfulness": cf_hits / float(n),
        "parametric_override_rate": param_hits / float(n),
    }
