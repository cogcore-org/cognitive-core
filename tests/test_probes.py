"""CPU unit tests for lightweight mid-layer linear probes (`cogcore.runtime.probes`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cogcore.runtime.probes import (
    LinearProbeArtifact,
    MidLayerProbeRunner,
    load_probe_manifest,
)


def _save_probe(tmp_path: Path, name: str = "probe.npz", **overrides) -> Path:
    mu = np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float32)
    sd = np.array([2.0, 0.5, 1.0, 0.0], dtype=np.float32)  # zero sd tests clamp
    w = np.array([0.8, -0.4, 0.2, 0.9], dtype=np.float32)
    b = np.array([0.1], dtype=np.float32)
    layer_index = np.array([2], dtype=np.int32)
    payload = {
        "mu": mu,
        "sd": sd,
        "w": w,
        "b": b,
        "layer_index": layer_index,
        "C": np.array([0.01], dtype=np.float32),
        "tau_fa5": np.array([0.6], dtype=np.float32),
        "tau_fa2": np.array([0.8], dtype=np.float32),
    }
    payload.update(overrides)
    out = tmp_path / name
    np.savez_compressed(out, **payload)
    return out


def test_probe_round_trip_and_zero_sd_clamp(tmp_path: Path) -> None:
    p = _save_probe(tmp_path)
    art = LinearProbeArtifact.from_npz(p)
    assert art.layer_index == 2
    assert art.C == pytest.approx(0.01)
    assert art.default_threshold == pytest.approx(0.6)
    assert art.tau_fa5 == pytest.approx(0.6)
    assert art.tau_fa2 == pytest.approx(0.8)

    x = np.array([3.0, -1.5, 1.5, 0.5], dtype=np.float64)
    # Manual standardized dot product with zero sd clamped to 1.0
    z = (1.0 * 0.8) + (1.0 * -0.4) + (1.0 * 0.2) + (0.5 * 0.9) + 0.1
    expected = 1.0 / (1.0 + math.exp(-z))
    assert art.predict_proba(x) == pytest.approx(expected, rel=1e-6)

    d_default = art.decide(x)
    assert d_default["decision"] is True
    assert d_default["threshold"] == pytest.approx(0.6)
    assert d_default["margin"] == pytest.approx(expected - 0.6, abs=1e-5)
    assert d_default["layer_index"] == 2

    d_strict = art.decide(x, threshold=0.9)
    assert d_strict["decision"] is False
    assert d_strict["margin"] == pytest.approx(expected - 0.9, abs=1e-5)


def test_probe_shape_mismatch_raises(tmp_path: Path) -> None:
    art = LinearProbeArtifact.from_npz(_save_probe(tmp_path))
    with pytest.raises(ValueError, match="does not match"):
        art.predict_proba(np.array([1.0, 2.0]))


def test_load_probe_manifest(tmp_path: Path) -> None:
    mp = tmp_path / "probe_manifest.json"
    mp.write_text(json.dumps({"model": {"sufficiency_probe": {"layer_index": 25}}}), encoding="utf-8")
    man = load_probe_manifest(mp)
    assert man["model"]["sufficiency_probe"]["layer_index"] == 25


def test_midlayer_probe_runner_standard_and_vlm_backbones(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    class _Block(nn.Module):
        def __init__(self, vec: list[float]) -> None:
            super().__init__()
            self.register_buffer("vec", torch.tensor(vec, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            b, s, _ = x.shape
            return (self.vec.view(1, 1, -1).expand(b, s, -1),)

    class _Backbone(nn.Module):
        def __init__(self, vecs: list[list[float]]) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block(v) for v in vecs])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
            for lyr in self.layers:
                h = lyr(h)[0]
            return h

    class _StdCausalLM(nn.Module):
        def __init__(self, vecs: list[list[float]]) -> None:
            super().__init__()
            self.model = _Backbone(vecs)
            self.dummy = nn.Parameter(torch.zeros(1))

    class _VLMCausalLM(nn.Module):
        def __init__(self, vecs: list[list[float]]) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = _Backbone(vecs)
            self.dummy = nn.Parameter(torch.zeros(1))

    class _FakeTok:
        def __call__(self, text: str, return_tensors: str = "pt", **_kw):
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

    vecs = [
        [0.0, 0.0, 0.0, 0.0],
        [3.0, -1.5, 1.5, 0.5],  # layer_index=2 -> index 1
        [-5.0, 5.0, -5.0, 0.0],
    ]
    art = LinearProbeArtifact.from_npz(_save_probe(tmp_path))
    expected = art.predict_proba(np.array(vecs[1], dtype=np.float64))

    for wrapper in (_StdCausalLM(vecs), _VLMCausalLM(vecs)):
        runner = MidLayerProbeRunner(wrapper, _FakeTok(), art, system_prompt="Be honest.")
        out = runner.score_text("Question: test?")
        assert out["prob"] == pytest.approx(expected, abs=1e-5)
        assert out["decision"] is True
        assert out["layer_index"] == 2
        assert out["latency_ms"] >= 0.0
        # Ensure zero leaked forward hooks
        for lyr in runner._layers:
            assert len(lyr._forward_hooks) == 0
