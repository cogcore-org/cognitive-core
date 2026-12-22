"""CPU unit tests for Before-Slot-9 prep (NF4 non-uniform quantization, Stage-0 index tracking & gate selectors)."""

from __future__ import annotations

import subprocess
import sys

import bitsandbytes as bnb
import torch
import torch.nn as nn

from cogcore.pruning.compact import compose_original_indices, quantize_linear_layers_nf4
from scripts.slot9_micro_ablations import rank_scalpel_candidates, select_safe_layer_drop


def test_compose_original_indices_tracks_multistage_pruning() -> None:
    s1 = [[0, 2, 4, 6, 8, 10], [1, 3, 5, 7, 9, 11]]
    s2 = [[1, 3, 5], [0, 2, 4]]
    composed = compose_original_indices(s1, s2)
    assert composed == [[2, 6, 10], [1, 5, 9]]
    assert compose_original_indices(None, s2) == [[1, 3, 5], [0, 2, 4]]


def test_quantize_linear_layers_nf4_handles_nonuniform_cpu_module() -> None:
    class _ToyMLP(nn.Module):
        def __init__(self, hidden: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l0 = _ToyMLP(32, 16)
            self.l1 = _ToyMLP(32, 24)
            self.lm_head = nn.Linear(32, 64, bias=False)

    mod = _ToyModel().to(dtype=torch.bfloat16)
    replaced = quantize_linear_layers_nf4(mod, skip_names=("lm_head",), compute_dtype=torch.bfloat16)
    assert replaced == 6
    assert isinstance(mod.l0.gate_proj, bnb.nn.Linear4bit)
    assert isinstance(mod.l1.down_proj, bnb.nn.Linear4bit)
    assert isinstance(mod.l0.gate_proj.weight, bnb.nn.Params4bit)
    assert mod.l0.down_proj.in_features == 16
    assert mod.l1.down_proj.in_features == 24
    # lm_head stays full precision
    assert isinstance(mod.lm_head, nn.Linear)
    assert not isinstance(mod.lm_head, bnb.nn.Linear4bit)


def test_rank_scalpel_and_layer_drop_selectors() -> None:
    torch.manual_seed(11)
    n_l, w = 4, 64
    facts = torch.rand(n_l, w)
    code = torch.rand(n_l, w)
    # Give disjoint top neurons to code vs facts so stronger alpha + code_weight strictly boosts code survival
    facts[:, :16] += 5.0
    code[:, 16:32] += 5.0
    math = code.clone()
    grounding = torch.rand(n_l, w)
    cands = rank_scalpel_candidates(
        {"code": code, "math": math, "facts": facts, "grounding": grounding},
        num_layers=n_l,
        prune_ratio=0.5,
        non_uniform=False,
    )
    assert len(cands) == 6
    assert cands[0]["survival_top20"]["code"] >= 0.85

    rec = select_safe_layer_drop([
        {"num_dropped": 0, "dropped_layers": [], "est_params_after": 6500, "acc": {"gsm8k": 0.85, "humaneval_plus": 0.50, "faitheval_counterfactual": 0.80}},
        {"num_dropped": 4, "dropped_layers": [4, 9, 18, 22], "est_params_after": 5900, "acc": {"gsm8k": 0.80, "humaneval_plus": 0.50, "faitheval_counterfactual": 0.78}},
        {"num_dropped": 6, "dropped_layers": [4, 9, 13, 18, 22, 26], "est_params_after": 5600, "acc": {"gsm8k": 0.78, "humaneval_plus": 0.48, "faitheval_counterfactual": 0.76}},
        {"num_dropped": 8, "dropped_layers": [4, 8, 9, 13, 18, 22, 25, 26], "est_params_after": 5300, "acc": {"gsm8k": 0.55, "humaneval_plus": 0.30, "faitheval_counterfactual": 0.65}},
    ])
    assert rec["num_dropped"] == 6
    assert rec["drop_layer_indices"] == [4, 9, 13, 18, 22, 26]


def test_eval_cli_accepts_load_in_4bit() -> None:
    res = subprocess.run([sys.executable, "scripts/slot1_eval_4pillar.py", "--help"], capture_output=True, text=True, check=True)
    assert "--load-in-4bit" in res.stdout
