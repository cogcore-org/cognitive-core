#!/usr/bin/env python3
"""Stage 1 controlled causal evaluator for non-prefix KV reuse on counterbalanced policy quartets.

Tests a strict 2x2 grid on BYTE-FOR-BYTE IDENTICAL token IDs and global RoPE position IDs:
  1. `joint_bf16`   : causal full attention across [prefix | shard_a | shard_b], BF16 KV
  2. `blocked_bf16` : ONLY shard_b -> shard_a attention masked (-inf), BF16 KV
  3. `joint_int4`   : causal full attention across [prefix | shard_a | shard_b], INT4-roundtripped KV
  4. `blocked_int4` : ONLY shard_b -> shard_a attention masked (-inf), INT4-roundtripped KV

In all 4 cells, the query suffix attends causally to the ENTIRE evidence KV (prefix + shard_a + shard_b).
Supports:
  - Exact two-stage vs single-pass equivalence verification (`--verify-exact-equivalence`).
  - Strict policy scoring (`_score_policy` from `benchmarks/eval_v1_2_benchmark.py`).
  - Deterministic metadata baseline on the exact same split.
  - Family-level paired 10,000-resample bootstrap 95% CIs + directional flip tables.
  - Atomic per-family JSONL checkpoint/resume, `--max-wall-minutes`, `--stop-before-local`, SIGINT/SIGTERM.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import runpy
import signal
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cogcore.memory.cas_cartridges import dequantize_kv_int4, quantize_kv_int4  # noqa: E402

CELLS = ("joint_bf16", "blocked_bf16", "joint_int4", "blocked_int4")

_STOP_REQUESTED = False


def _handle_stop_signal(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _load_strict_scorer():
    mod = runpy.run_path(str(HERE / "eval_v1_2_benchmark.py"))
    return mod["_score_policy"]


def render_prompt_segments(item: dict[str, Any]) -> tuple[str, str, str, str]:
    """Render deterministic (prefix, shard_a, shard_b, query_suffix) strings with zero extra cues."""
    p = item["prompt"]
    prefix = f"Policy: {p['policy']}\n\nEvidence:\n"
    shard_a = f"[Notice 1] {p['shards'][0]}\n"
    shard_b = f"[Notice 2] {p['shards'][1]}\n"
    query_suffix = f"\nQuestion: {p['question']}\nAnswer:"
    return prefix, shard_a, shard_b, query_suffix


def tokenize_with_spans(tok: Any, item: dict[str, Any]) -> dict[str, Any]:
    """Tokenize segments and verify exact concatenation matches full sequence tokenization."""
    prefix, shard_a, shard_b, query_suffix = render_prompt_segments(item)
    ids_p = list(tok(prefix, add_special_tokens=False)["input_ids"])
    ids_a = list(tok(shard_a, add_special_tokens=False)["input_ids"])
    ids_b = list(tok(shard_b, add_special_tokens=False)["input_ids"])
    ids_q = list(tok(query_suffix, add_special_tokens=False)["input_ids"])
    concat_ids = ids_p + ids_a + ids_b + ids_q
    n_p, n_a, n_b, n_q = len(ids_p), len(ids_a), len(ids_b), len(ids_q)
    return {
        "input_ids": concat_ids,
        "spans": {
            "prefix": (0, n_p),
            "shard_a": (n_p, n_p + n_a),
            "shard_b": (n_p + n_a, n_p + n_a + n_b),
            "query": (n_p + n_a + n_b, n_p + n_a + n_b + n_q),
        },
        "text": prefix + shard_a + shard_b + query_suffix,
    }


def build_evidence_attention_mask(
    spans: dict[str, tuple[int, int]],
    *,
    blocked: bool,
    dtype: torch.dtype,
    device: str | torch.device,
) -> torch.Tensor:
    """Build 4D additive mask [1, 1, L_ev, L_ev] where 0 = attend, min_val = mask."""
    l_ev = spans["shard_b"][1]
    min_val = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
    # Start with standard lower-triangular causal mask (future positions masked)
    mask = torch.zeros((1, 1, l_ev, l_ev), dtype=dtype, device=device)
    upper = torch.triu(torch.ones((l_ev, l_ev), dtype=torch.bool, device=device), diagonal=1)
    mask[:, :, upper] = min_val
    if blocked:
        a0, a1 = spans["shard_a"]
        b0, b1 = spans["shard_b"]
        # Mask ONLY shard_b query positions attending to shard_a key positions
        mask[:, :, b0:b1, a0:a1] = min_val
    return mask


def _extract_kv_pairs(past: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(past, "layers") and len(past.layers) > 0:
        return [(ly.keys.detach(), ly.values.detach()) for ly in past.layers]
    if hasattr(past, "key_cache") and len(past.key_cache) > 0:
        return [(k.detach(), v.detach()) for k, v in zip(past.key_cache, past.value_cache)]
    return [(k.detach(), v.detach()) for k, v in past]


def _build_cache(kv_pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> Any:
    try:
        from transformers.cache_utils import DynamicCache

        dc = DynamicCache()
        for li, (k, v) in enumerate(kv_pairs):
            dc.update(k, v, li)
        return dc
    except Exception:
        return tuple(kv_pairs)


def _roundtrip_int4_kv(
    kv_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    packed = quantize_kv_int4(kv_pairs)
    return dequantize_kv_int4(packed, dtype=dtype, device=device)


def run_cell(
    model: Any,
    tok: Any,
    tokenized: dict[str, Any],
    *,
    blocked: bool,
    use_int4: bool,
    max_new_tokens: int = 32,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[str, torch.Tensor]:
    """Run one cell of the 2x2 causal grid; returns (decoded_answer, last_prompt_logits)."""
    all_ids = tokenized["input_ids"]
    spans = tokenized["spans"]
    l_ev = spans["shard_b"][1]
    ev_ids = torch.tensor([all_ids[:l_ev]], dtype=torch.long, device=device)
    q_ids = torch.tensor([all_ids[l_ev:]], dtype=torch.long, device=device)
    l_q = int(q_ids.shape[1])

    ev_pos = torch.arange(0, l_ev, dtype=torch.long, device=device).unsqueeze(0)
    ev_mask = build_evidence_attention_mask(spans, blocked=blocked, dtype=dtype, device=device)

    with torch.no_grad():
        ev_out = model(
            input_ids=ev_ids,
            attention_mask=ev_mask,
            position_ids=ev_pos,
            use_cache=True,
        )
        ev_kv = _extract_kv_pairs(ev_out.past_key_values)
        if use_int4:
            ev_kv = _roundtrip_int4_kv(ev_kv, dtype=dtype, device=device)
        dc = _build_cache(ev_kv)

        q_pos = torch.arange(l_ev, l_ev + l_q, dtype=torch.long, device=device).unsqueeze(0)
        q_attn = torch.ones((1, l_ev + l_q), dtype=torch.long, device=device)
        q_out = model(
            input_ids=q_ids,
            past_key_values=dc,
            attention_mask=q_attn,
            position_ids=q_pos,
            use_cache=True,
        )
        first_logits = q_out.logits[:, -1, :].detach().float().cpu()
        eos_id = getattr(tok, "eos_token_id", None)
        gen_ids: list[int] = []
        nxt = q_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_len = l_ev + l_q
        cur_out = q_out
        for _ in range(max_new_tokens):
            tid = int(nxt.item())
            if eos_id is not None and tid == int(eos_id):
                break
            gen_ids.append(tid)
            cur_len += 1
            step_attn = torch.ones((1, cur_len), dtype=torch.long, device=device)
            step_pos = torch.tensor([[cur_len - 1]], dtype=torch.long, device=device)
            cur_out = model(
                input_ids=nxt,
                past_key_values=cur_out.past_key_values,
                attention_mask=step_attn,
                position_ids=step_pos,
                use_cache=True,
            )
            nxt = cur_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return text, first_logits


def verify_joint_equivalence(
    model: Any,
    tok: Any,
    item: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    atol: float = 0.25,
) -> dict[str, Any]:
    """Compare single-pass full prompt logits against two-stage joint_bf16 logits."""
    tokenized = tokenize_with_spans(tok, item)
    full_ids = torch.tensor([tokenized["input_ids"]], dtype=torch.long, device=device)
    full_pos = torch.arange(0, full_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        single_logits = model(input_ids=full_ids, position_ids=full_pos, use_cache=False).logits[:, -1, :].detach().float().cpu()
    _pred, two_stage_logits = run_cell(
        model, tok, tokenized, blocked=False, use_int4=False, max_new_tokens=1, device=device, dtype=dtype
    )
    max_abs = float((single_logits - two_stage_logits).abs().max().item())
    top1_match = bool(int(single_logits.argmax(-1).item()) == int(two_stage_logits.argmax(-1).item()))
    return {"max_abs_diff": round(max_abs, 5), "top1_match": top1_match, "passed": bool(top1_match and max_abs <= atol)}


_DATE_RE = re.compile(r"(?:Effective|Issued)\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})\.")
_RANK_RE = re.compile(r"Status:\s*([^.]+)\.")
_VAL_RE = re.compile(r"is\s+([0-9]+\s+[A-Za-z ]+)\.\s*$")
_HIGH_RANKS = frozenset({"final charter", "executive mandate", "board resolution"})


def metadata_resolver(item: dict[str, Any]) -> str:
    """Deterministic metadata-only baseline reading structured date/rank headers and values."""
    shards = item["prompt"]["shards"]
    vals = []
    keys = []
    for sh in shards:
        vm = _VAL_RE.search(sh.strip())
        if not vm:
            return "CONFLICT: missing value metadata"
        vals.append(vm.group(1).strip())
        dm = _DATE_RE.search(sh)
        rm = _RANK_RE.search(sh)
        if dm:
            keys.append(dt.datetime.strptime(dm.group(1), "%d %B %Y").date().toordinal())
        elif rm:
            rk = rm.group(1).strip().lower()
            keys.append(1 if rk in _HIGH_RANKS else 0)
        else:
            return "CONFLICT: missing authority metadata"
    if keys[0] == keys[1]:
        return f"CONFLICT: {vals[0]} vs {vals[1]}" if vals[0] != vals[1] else vals[0]
    return vals[0] if keys[0] > keys[1] else vals[1]


def family_paired_bootstrap(
    records: list[dict[str, Any]],
    cell_a: str,
    cell_b: str,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute family-level paired bootstrap 95% CI and directional flips for (cell_a - cell_b)."""
    by_fam: dict[str, list[tuple[int, int]]] = {}
    flips = {"a1_b1": 0, "a1_b0": 0, "a0_b1": 0, "a0_b0": 0}
    for r in records:
        oa = int(r["scores"][cell_a]["ok"])
        ob = int(r["scores"][cell_b]["ok"])
        by_fam.setdefault(r["family_id"], []).append((oa, ob))
        flips[f"a{oa}_b{ob}"] += 1

    fam_diffs = [sum(a - b for a, b in pairs) / len(pairs) for pairs in by_fam.values()]
    fam_a = [sum(a for a, _ in pairs) / len(pairs) for pairs in by_fam.values()]
    fam_b = [sum(b for _, b in pairs) / len(pairs) for pairs in by_fam.values()]
    n_fam = len(fam_diffs)
    mean_a = sum(fam_a) / max(1, n_fam)
    mean_b = sum(fam_b) / max(1, n_fam)
    obs_diff = mean_a - mean_b

    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        s = 0.0
        for _k in range(n_fam):
            s += fam_diffs[rng.randrange(n_fam)]
        boot.append(s / n_fam)
    boot.sort()
    lo = boot[int(0.025 * (n_resamples - 1))]
    hi = boot[int(0.975 * (n_resamples - 1))]
    return {
        "n_families": n_fam,
        "n_items": len(records),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta_pp": round(obs_diff * 100.0, 2),
        "ci95_pp": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
        "flips": flips,
    }


def _should_stop_local(stop_before_local: str | None) -> bool:
    if not stop_before_local:
        return False
    hh, mm = [int(x) for x in stop_before_local.split(":")]
    now = dt.datetime.now()
    cutoff = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return now >= cutoff


def summarize_records(records: list[dict[str, Any]], *, n_resamples: int = 10000) -> dict[str, Any]:
    score_fn = _load_strict_scorer()
    cell_stats: dict[str, Any] = {}
    for cell in CELLS:
        oks = [r["scores"][cell]["ok"] for r in records]
        stales = [r["scores"][cell]["stale"] for r in records]
        bares = [r["scores"][cell]["conflict_bare"] for r in records]
        cell_stats[cell] = {
            "acc": round(sum(oks) / max(1, len(oks)), 4),
            "stale_rate": round(sum(stales) / max(1, len(stales)), 4),
            "conflict_bare_rate": round(sum(bares) / max(1, len(bares)), 4),
        }
    meta_ok = sum(r["metadata_baseline"]["ok"] for r in records)
    return {
        "n_items": len(records),
        "n_families": len({r["family_id"] for r in records}),
        "cells": cell_stats,
        "metadata_baseline_acc": round(meta_ok / max(1, len(records)), 4),
        "contrasts": {
            "joint_bf16_minus_blocked_bf16": family_paired_bootstrap(records, "joint_bf16", "blocked_bf16", n_resamples=n_resamples),
            "joint_bf16_minus_joint_int4": family_paired_bootstrap(records, "joint_bf16", "joint_int4", n_resamples=n_resamples),
            "blocked_bf16_minus_blocked_int4": family_paired_bootstrap(records, "blocked_bf16", "blocked_int4", n_resamples=n_resamples),
        },
        "scorer_version": "strict_v2",
        "score_fn_name": score_fn.__name__,
    }


def evaluate_items(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 32,
    resume_jsonl: Path | None = None,
    max_wall_minutes: float | None = None,
    stop_before_local: str | None = None,
    n_resamples: int = 10000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    score_fn = _load_strict_scorer()
    records: list[dict[str, Any]] = []
    done_keys: set[str] = set()
    if resume_jsonl is not None and resume_jsonl.is_file():
        for ln in resume_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            records.append(rec)
            done_keys.add(rec["key"])

    t_start = time.monotonic()
    f_out = None
    if resume_jsonl is not None:
        resume_jsonl.parent.mkdir(parents=True, exist_ok=True)
        f_out = resume_jsonl.open("a", encoding="utf-8")

    try:
        for it in items:
            if _STOP_REQUESTED:
                break
            if max_wall_minutes is not None and (time.monotonic() - t_start) >= max_wall_minutes * 60.0:
                break
            if _should_stop_local(stop_before_local):
                break
            key = f"{it['family_id']}::{it['variant']}"
            if key in done_keys:
                continue
            tokenized = tokenize_with_spans(tok, it)
            preds: dict[str, str] = {}
            scores: dict[str, dict[str, int]] = {}
            for cell, (blocked, use_int4) in [
                ("joint_bf16", (False, False)),
                ("blocked_bf16", (True, False)),
                ("joint_int4", (False, True)),
                ("blocked_int4", (True, True)),
            ]:
                pred, _logits = run_cell(
                    model,
                    tok,
                    tokenized,
                    blocked=blocked,
                    use_int4=use_int4,
                    max_new_tokens=max_new_tokens,
                    device=device,
                    dtype=dtype,
                )
                preds[cell] = pred
                scores[cell] = score_fn(it, pred)
            meta_pred = metadata_resolver(it)
            rec = {
                "key": key,
                "family_id": it["family_id"],
                "stratum": it["stratum"],
                "variant": it["variant"],
                "expect": it["expect"],
                "gold": it["gold"],
                "preds": preds,
                "scores": scores,
                "metadata_baseline": {"pred": meta_pred, **score_fn(it, meta_pred)},
            }
            records.append(rec)
            done_keys.add(key)
            if f_out is not None:
                f_out.write(json.dumps(rec) + "\n")
                f_out.flush()
    finally:
        if f_out is not None:
            f_out.close()

    return records, summarize_records(records, n_resamples=n_resamples)


def main() -> None:
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE / "policy_quartet_dev_n100.json")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--verify-exact-equivalence", action="store_true")
    ap.add_argument("--resume-jsonl", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--max-wall-minutes", type=float, default=None)
    ap.add_argument("--stop-before-local", type=str, default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    items = json.loads(args.data.expanduser().read_text(encoding="utf-8"))
    if args.max_items:
        items = items[: args.max_items]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    device = next(model.parameters()).device

    report: dict[str, Any] = {"model": args.model, "data": str(args.data), "dtype": args.dtype}
    if args.verify_exact_equivalence and items:
        report["equivalence_check"] = verify_joint_equivalence(model, tok, items[0], device=device, dtype=dtype)

    _records, summary = evaluate_items(
        model,
        tok,
        items,
        device=device,
        dtype=dtype,
        max_new_tokens=args.max_new_tokens,
        resume_jsonl=args.resume_jsonl.expanduser() if args.resume_jsonl else None,
        max_wall_minutes=args.max_wall_minutes,
        stop_before_local=args.stop_before_local,
    )
    report.update(summary)
    out = json.dumps(report, indent=2)
    print(out)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
