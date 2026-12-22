"""CPU unit tests for Slot 8 evaluation upgrades and mechanistic diagnosis probes."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex
from scripts.diagnose_cogcore_mechanisms import (
    _make_bypass_hooks,
    compute_gram_svd_summary,
    inspect_safetensors_anatomy,
)
from scripts.slot1_eval_4pillar import (
    _effective_max_tokens,
    _oracle_passages_by_title,
)


def test_effective_max_tokens_respects_think_and_nothink() -> None:
    assert _effective_max_tokens(is_rec=False, max_new_tokens=512, think_mode="no_think") == 512
    assert _effective_max_tokens(is_rec=False, max_new_tokens=1024, think_mode="think") == 1792
    assert _effective_max_tokens(is_rec=True, max_new_tokens=64, think_mode="think") == 64


def test_oracle_passages_by_title_finds_exact_titles(tmp_path: Path) -> None:
    db_p = tmp_path / "mini.db"
    with SQLiteFTSIndex(db_p) as idx:
        idx.add_passages([
            Passage(doc_id="d1", title="Just Playing (Dreams)", text="Performed by The Notorious B.I.G."),
            Passage(doc_id="d2", title="The Notorious B.I.G.", text="Cause of death was a drive-by shooting."),
            Passage(doc_id="d3", title="Unrelated Article", text="Nothing useful here."),
        ])
        hits = _oracle_passages_by_title(idx, ["Just Playing (Dreams)", "The Notorious B.I.G."], limit=4)
    titles = {h.title for h in hits}
    assert titles == {"Just Playing (Dreams)", "The Notorious B.I.G."}


def test_compute_gram_svd_summary_matches_exact_svdvals() -> None:
    torch.manual_seed(7)
    w = torch.randn(64, 16)
    summary = compute_gram_svd_summary(w)
    exact_s = torch.linalg.svdvals(w)
    assert abs(summary["s1"] - float(exact_s[0].item())) < 1e-3
    assert summary["shape"] == [64, 16]
    assert 1 <= summary["rank_energy_50"] <= summary["rank_energy_90"] <= 16


def test_make_bypass_hooks_turns_decoder_layer_into_identity() -> None:
    class _ToyTupleLayer(nn.Module):
        def forward(self, hidden_states: torch.Tensor, **kwargs):
            return (hidden_states * 5.0 + 10.0, "aux_cache")

    class _ToyTensorLayer(nn.Module):
        def forward(self, x: torch.Tensor):
            return x * 0.0

    x = torch.randn(2, 5, 8)
    tup_layer = _ToyTupleLayer()
    h1, h2 = _make_bypass_hooks(tup_layer)
    try:
        out_t, aux = tup_layer(hidden_states=x, use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    assert torch.allclose(out_t, x)
    assert aux == "aux_cache"

    ten_layer = _ToyTensorLayer()
    t1, t2 = _make_bypass_hooks(ten_layer)
    try:
        out_s = ten_layer(x)
    finally:
        t1.remove()
        t2.remove()
    assert torch.allclose(out_s, x)


def test_inspect_safetensors_anatomy_reads_buckets_and_layer_types(tmp_path: Path) -> None:
    mdir = tmp_path / "toy_model"
    mdir.mkdir()
    cfg = {
        "tie_word_embeddings": False,
        "vocab_size": 100,
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "intermediate_size": 16,
        "layer_types": ["linear_attention", "full_attention"],
    }
    (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (mdir / "pruning_report.json").write_text(json.dumps({"kept_intermediate_sizes": [10, 14]}), encoding="utf-8")
    save_file(
        {
            "model.embed_tokens.weight": torch.zeros(100, 8),
            "lm_head.weight": torch.zeros(100, 8),
            "model.layers.0.linear_attn.qkv.weight": torch.zeros(16, 8),
            "model.layers.0.mlp.gate_proj.weight": torch.zeros(10, 8),
            "model.layers.1.self_attn.q_proj.weight": torch.zeros(8, 8),
            "model.layers.1.mlp.gate_proj.weight": torch.zeros(14, 8),
        },
        str(mdir / "model.safetensors"),
    )
    info = inspect_safetensors_anatomy(mdir)
    assert info["buckets_params"]["embed_tokens"] == 800
    assert info["buckets_params"]["lm_head"] == 800
    assert info["buckets_params"]["linear_attention"] == 128
    assert info["buckets_params"]["full_attention"] == 64
    assert info["kept_by_layer_type_mean"] == {"linear_attention": 10.0, "full_attention": 14.0}
