"""Pure-CPU smoke tests for CogCore-1.1 trainer and evaluator helper logic."""

from __future__ import annotations

import random
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from eval_cogcore_1_1_multihop import aggregate_eval_results
from train_cogcore_1_1_multihop import (
    apply_search_r1_label_mask,
    compute_dr_grpo_advantages,
    select_curriculum_passages,
)
from cogcore.envs.multihop_cartridge import EpisodeOutcome


def test_apply_search_r1_label_mask_sets_minus_100() -> None:
    prompt = "P:"
    gen1 = "<search>q</search>"
    res1 = "<result>ext</result>"
    gen2 = "<answer>ok</answer>"
    full = prompt + gen1 + res1 + gen2
    ids = list(range(100, 100 + len(full)))
    offsets = [(i, i + 1) for i in range(len(full))]
    labels = apply_search_r1_label_mask(ids, full, offsets, prompt_end_char=len(prompt))

    p_end = len(prompt)
    g1_end = p_end + len(gen1)
    r1_end = g1_end + len(res1)
    assert all(x == -100 for x in labels[:p_end])
    assert all(x != -100 for x in labels[p_end:g1_end])
    assert all(x == -100 for x in labels[g1_end:r1_end])
    assert all(x != -100 for x in labels[r1_end:])


def test_dr_grpo_advantages_zero_variance_and_floor() -> None:
    assert compute_dr_grpo_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]
    advs = compute_dr_grpo_advantages([1.0, 0.0, 1.0, 0.0], adv_std_floor=0.25)
    assert abs(sum(advs)) < 1e-6
    assert advs[0] > 0 and advs[1] < 0


def test_zerosearch_curriculum_passages() -> None:
    passages = [{"title": f"P{i}", "text": f"t{i}"} for i in range(10)]
    early = select_curriculum_passages(passages, progress=0.0, rng=random.Random(0), min_distractors=2)
    late = select_curriculum_passages(passages, progress=1.0, rng=random.Random(0), min_distractors=2)
    assert len(early) < len(late) == 10


def test_aggregate_eval_results() -> None:
    outcomes = [
        EpisodeOutcome("grounded_multihop", 1.1, True, False, True, False, True, 1, "A", 1.0),
        EpisodeOutcome("counterfactual_swap", -1.5, False, False, True, True, True, 1, "OLD", 0.0),
        EpisodeOutcome("missing_hop_abstain", 1.1, True, True, False, False, True, 1, "Insufficient evidence to answer.", 0.0),
        EpisodeOutcome("reasoning_bypass", 1.1, True, False, True, False, True, 0, "42", 1.0),
    ]
    agg = aggregate_eval_results(outcomes)
    assert agg["n_total"] == 4
    assert agg["overall"]["old_override_rate"] == 1.0
    assert agg["overall"]["abstention_acc"] == 1.0
    assert agg["per_regime"]["reasoning_bypass"]["mean_searches"] == 0.0
