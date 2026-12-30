"""CPU unit tests for Stage 1 controlled causal KV evaluation harness."""

from __future__ import annotations

import json
import runpy
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"


def _load_stage1():
    return runpy.run_path(str(BENCH_DIR / "eval_stage1_causal_kv.py"))


class _CharTok:
    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [1 + (ord(ch) % 63) for ch in text]}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "24 hours"


class _MockCausalLM(nn.Module):
    """Tiny mock capturing the exact attention_mask passed to the evidence forward pass."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_masks: list[torch.Tensor] = []
        self.emb = nn.Embedding(64, 4)

    def forward(self, input_ids=None, past_key_values=None, attention_mask=None, position_ids=None, use_cache=True):
        if attention_mask is not None and attention_mask.ndim == 4:
            self.seen_masks.append(attention_mask.detach().clone())
        bsz, seq = input_ids.shape
        if past_key_values is None:
            k = torch.ones((bsz, 2, seq, 4), dtype=torch.float32)
            v = torch.ones((bsz, 2, seq, 4), dtype=torch.float32)
            kv = ((k, v),)
        else:
            if hasattr(past_key_values, "layers"):
                k0, v0 = past_key_values.layers[0].keys, past_key_values.layers[0].values
            else:
                k0, v0 = past_key_values[0]
            k = torch.cat([k0, torch.ones((bsz, 2, seq, 4), dtype=torch.float32)], dim=-2)
            v = torch.cat([v0, torch.ones((bsz, 2, seq, 4), dtype=torch.float32)], dim=-2)
            kv = ((k, v),)
        logits = torch.full((bsz, seq, 64), -5.0, dtype=torch.float32)
        logits[:, -1, 0] = 5.0  # EOS immediately after 1st decode step or clean exit
        return types.SimpleNamespace(logits=logits, past_key_values=kv)


def test_tokenize_with_spans_and_exact_blocked_mask() -> None:
    s1 = _load_stage1()
    dev = json.loads((BENCH_DIR / "policy_quartet_dev_n100.json").read_text(encoding="utf-8"))
    item = dev[0]
    tok = _CharTok()

    tok_res = s1["tokenize_with_spans"](tok, item)
    assert tok_res["input_ids"] == tok(tok_res["text"])["input_ids"]
    sp = tok_res["spans"]
    assert sp["prefix"][0] == 0
    assert sp["prefix"][1] == sp["shard_a"][0]
    assert sp["shard_a"][1] == sp["shard_b"][0]
    assert sp["shard_b"][1] == sp["query"][0]
    assert sp["query"][1] == len(tok_res["input_ids"])

    m_joint = s1["build_evidence_attention_mask"](sp, blocked=False, dtype=torch.float32, device="cpu")
    m_block = s1["build_evidence_attention_mask"](sp, blocked=True, dtype=torch.float32, device="cpu")

    a0, a1 = sp["shard_a"]
    b0, b1 = sp["shard_b"]
    p0, p1 = sp["prefix"]

    # Joint allows shard_b -> shard_a (0.0); blocked masks shard_b -> shard_a (finfo.min)
    assert torch.all(m_joint[:, :, b0:b1, a0:a1] == 0.0)
    assert torch.all(m_block[:, :, b0:b1, a0:a1] == torch.finfo(torch.float32).min)
    # Blocked preserves shard_a -> prefix, shard_b -> prefix, and diagonal self-attention
    assert torch.all(m_block[:, :, a0:a1, p0:p1] == 0.0)
    assert torch.all(m_block[:, :, b0:b1, p0:p1] == 0.0)
    assert torch.all(torch.diagonal(m_block[0, 0]) == 0.0)


def test_metadata_resolver_perfect_on_dev_n100() -> None:
    s1 = _load_stage1()
    scorer, _hit = s1["_load_scorers"]()
    for fn in ("policy_quartet_dev_n100.json", "policy_prior_conflict_n60.json"):
        rows = json.loads((BENCH_DIR / fn).read_text(encoding="utf-8"))
        ok = sum(scorer(it, s1["metadata_resolver"](it))["ok"] for it in rows)
        assert ok == len(rows), f"Expected {len(rows)}/{len(rows)} on {fn}, got {ok}"


def test_tokenize_mismatch_and_equiv_fail_fast() -> None:
    s1 = _load_stage1()
    dev = json.loads((BENCH_DIR / "policy_quartet_dev_n100.json").read_text(encoding="utf-8"))
    item = dev[0]

    class _BadMergeTok:
        def __call__(self, text: str, add_special_tokens: bool = False):
            # Simulate a BPE merge occurring only when segments are concatenated into full_text
            return {"input_ids": [1] * (len(text) - (1 if "[Notice 1]" in text and "[Notice 2]" in text else 0))}

    with pytest.raises(ValueError, match="Token concatenation mismatch"):
        s1["tokenize_with_spans"](_BadMergeTok(), item)

    class _NonEquivModel(_MockCausalLM):
        def forward(self, input_ids=None, past_key_values=None, attention_mask=None, position_ids=None, use_cache=True):
            out = super().forward(input_ids=input_ids, past_key_values=past_key_values, attention_mask=attention_mask, position_ids=position_ids, use_cache=use_cache)
            if attention_mask is not None and attention_mask.ndim == 4:
                # Corrupt KV on 2-stage path to prove fail-fast abort triggers!
                k, v = out.past_key_values[0]
                out.past_key_values = ((k + 9.0, v + 9.0),)
            logits = out.logits.clone()
            if past_key_values is not None:
                logits[:, -1, 1] = 10.0  # disagree with single-pass top-1
            return types.SimpleNamespace(logits=logits, past_key_values=out.past_key_values)

    with pytest.raises(RuntimeError, match="Exact joint equivalence check FAILED"):
        s1["verify_joint_equivalence_batch"](
            _NonEquivModel(), _CharTok(), dev, n_check=2, max_new_tokens=2,
            device=torch.device("cpu"), dtype=torch.float32,
        )


def test_prior_fallback_tracking() -> None:
    s1 = _load_stage1()
    prows = json.loads((BENCH_DIR / "policy_prior_conflict_n60.json").read_text(encoding="utf-8"))[:2]
    prior_val = prows[0]["prior_value"]

    class _PriorTok(_CharTok):
        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return prior_val

    recs, summ = s1["evaluate_items"](
        _MockCausalLM(), _PriorTok(), prows, device=torch.device("cpu"), dtype=torch.float32,
        max_new_tokens=2, n_resamples=100,
    )
    assert len(recs) == 2
    assert summ["cells"]["joint_bf16"]["parametric_prior_fallback_rate"] == 1.0


def test_family_paired_bootstrap_and_resume(tmp_path: Path) -> None:
    s1 = _load_stage1()
    # Hand-crafted: 2 families, cell_a=1 everywhere, cell_b=0 everywhere -> delta=+100 pp, CI=[100, 100]
    recs = [
        {
            "family_id": f"f{fi}",
            "scores": {"joint_bf16": {"ok": 1}, "blocked_bf16": {"ok": 0}},
        }
        for fi in (0, 1)
        for _ in range(4)
    ]
    res = s1["family_paired_bootstrap"](recs, "joint_bf16", "blocked_bf16", n_resamples=500)
    assert res["delta_pp"] == 100.0
    assert res["ci95_pp"] == [100.0, 100.0]
    assert res["flips"]["a1_b0"] == 8

    # End-to-end mock 4-cell run + resume
    dev = json.loads((BENCH_DIR / "policy_quartet_dev_n100.json").read_text(encoding="utf-8"))[:2]
    model = _MockCausalLM()
    tok = _CharTok()
    jsonl = tmp_path / "stage1_resume.jsonl"
    r1, sum1 = s1["evaluate_items"](
        model, tok, dev, device=torch.device("cpu"), dtype=torch.float32, max_new_tokens=2, resume_jsonl=jsonl, n_resamples=100
    )
    assert len(r1) == 2 and sum1["n_items"] == 2
    assert len(model.seen_masks) == 8  # 2 items x 4 cells (joint/blocked x bf16/int4)
    r2, sum2 = s1["evaluate_items"](
        model, tok, dev, device=torch.device("cpu"), dtype=torch.float32, max_new_tokens=2, resume_jsonl=jsonl, n_resamples=100
    )
    assert len(r2) == 2 and sum2["n_items"] == 2
    assert len(model.seen_masks) == 8  # resumed without re-running!
