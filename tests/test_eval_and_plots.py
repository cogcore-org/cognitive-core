"""Tests for synthetic Phase 0 suite generation, calibration metrics, and headless plotting."""

from pathlib import Path

from cogcore.eval.metrics import (
    compute_abstention_auroc,
    compute_counterfactual_faithfulness,
    compute_selective_accuracy,
    exact_match,
    token_f1,
)
from cogcore.eval.phase0_data import generate_synthetic_phase0_suite
from cogcore.eval.plots import plot_pmin_curve


def test_phase0_suite_and_metrics() -> None:
    suite = generate_synthetic_phase0_suite(seed=42, n_entities=120)
    assert len(suite.passages) == 240
    assert len(suite.fact_calibration_texts) == 32
    assert len(suite.reason_calibration_texts) == 32
    assert len(suite.healing_sft_texts) == 50
    assert set(suite.probes.keys()) == {
        "closed_book_trivia",
        "in_context_deduction",
        "memory_grounded_multihop",
        "epistemic_control",
    }

    assert exact_match("The Borealis-3!", "borealis3") == 1.0
    assert token_f1("Valenport city", "Valenport") > 0.5

    auroc = compute_abstention_auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert auroc == 1.0

    sel = compute_selective_accuracy(["Valenport", "wrong", "ignore"], ["Valenport", "Oakhaven", ""], [False, False, True])
    assert sel["coverage"] == 2.0 / 3.0
    assert sel["selective_em"] == 0.5

    cf = compute_counterfactual_faithfulness(["Aldercrest", "Valenport"], ["Aldercrest", "Oakhaven"], ["Valenport", "Valenport"])
    assert cf["context_faithfulness"] == 0.5
    assert cf["parametric_override_rate"] == 0.5


def test_plot_pmin_curve_writes_png(tmp_path: Path) -> None:
    rows = [
        {"method": "contrastive_taylor", "prune_ratio": 0.0, "closed_book_trivia_score": 0.8, "reasoning_score": 0.85, "tokens_per_sec": 100.0},
        {"method": "contrastive_taylor", "prune_ratio": 0.5, "closed_book_trivia_score": 0.3, "reasoning_score": 0.80, "tokens_per_sec": 135.0},
        {"method": "random", "prune_ratio": 0.0, "closed_book_trivia_score": 0.8, "reasoning_score": 0.85, "tokens_per_sec": 100.0},
        {"method": "random", "prune_ratio": 0.5, "closed_book_trivia_score": 0.2, "reasoning_score": 0.25, "tokens_per_sec": 135.0},
    ]
    out = plot_pmin_curve(rows, tmp_path / "pmin.png")
    assert out.exists() and out.stat().st_size > 1000
