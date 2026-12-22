"""Evaluation suites, epistemic calibration metrics, and diagnostic plots."""

from cogcore.eval.metrics import (
    compute_abstention_auroc,
    compute_counterfactual_faithfulness,
    compute_selective_accuracy,
    exact_match,
    token_f1,
)
from cogcore.eval.phase0_data import Phase0Suite, generate_synthetic_phase0_suite
from cogcore.eval.plots import plot_pmin_curve

__all__ = [
    "Phase0Suite",
    "compute_abstention_auroc",
    "compute_counterfactual_faithfulness",
    "compute_selective_accuracy",
    "exact_match",
    "generate_synthetic_phase0_suite",
    "plot_pmin_curve",
    "token_f1",
]
