#!/usr/bin/env python3
"""Stage 1 controlled causal evaluator for non-prefix KV reuse on counterbalanced policy quartets.

Tests a strict 2x2 grid on BYTE-FOR-BYTE IDENTICAL token IDs and global RoPE position IDs:
  1. `joint_bf16`   : causal full attention across [prefix | shard_a | shard_b], BF16 KV
  2. `blocked_bf16` : ONLY shard_b -> shard_a attention masked (-inf), BF16 KV
  3. `joint_int4`   : causal full attention across [prefix | shard_a | shard_b], INT4-roundtripped KV
  4. `blocked_int4` : ONLY shard_b -> shard_a attention masked (-inf), INT4-roundtripped KV

Upgrades addressing independent review:
  - Enforces strict token-ID concatenation equality (`concat_ids == full_ids`) inside `tokenize_with_spans`.
  - Runs fail-fast multi-item equivalence check (`--equiv-check-n`, default 5) verifying BOTH logit
    tolerance AND exact generated string match, raising RuntimeError immediately on failure.
  - Upgraded `metadata_resolver` handles ISO/long dates, Tier-1/Tier-2 ranks, and `as_of` cutoffs
    (returning "Insufficient evidence to answer." when no notice is effective yet).
  - Tracks per-stratum accuracies (`dated_supersession`, `rank_hierarchy`, `as_of_cutoff`) and
    `parametric_prior_fallback_rate` when `prior_value` metadata is present.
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


def _load_scorers():
    mod = runpy.run_path(str(HERE / "eval_v1_2_benchmark.py"))
    return mod["_score_policy"], mod["_hit_strict"]


def render_prompt_segments(item: dict[str, Any]) -> tuple[str, str, str, str]:
    """Render deterministic (prefix, shard_a, shard_b, query_suffix) strings with zero BPE boundary merges."""
    p = item["prompt"]
    prefix = f"Policy: {p['policy']}\n\nEvidence:\n"
    shard_a = f"[Notice 1] {p['shards'][0]}\n"
    shard_b = f"[Notice 2] {p['shards'][1]}\n"
    query_suffix = f"Question: {p['question']}\nAnswer:"
    return prefix, shard_a, shard_b, query_suffix


def tokenize_with_spans(tok: Any, item: dict[str, Any]) -> dict[str, Any]:
    """Tokenize segments and HARD-ASSERT concatenation equals full-sequence tokenization."""
    prefix, shard_a, shard_b, query_suffix = render_prompt_segments(item)
    full_text = prefix + shard_a + shard_b + query_suffix
    ids_p = list(tok(prefix, add_special_tokens=False)["input_ids"])
    ids_a = list(tok(shard_a, add_special_tokens=False)["input_ids"])
    ids_b = list(tok(shard_b, add_special_tokens=False)["input_ids"])
    ids_q = list(tok(query_suffix, add_special_tokens=False)["input_ids"])
    concat_ids = ids_p + ids_a + ids_b + ids_q
    full_ids = list(tok(full_text, add_special_tokens=False)["input_ids"])
    if concat_ids != full_ids:
        raise ValueError(
            f"Token concatenation mismatch on {item.get('family_id')}::{item.get('variant')}: "
            f"len(concat)={len(concat_ids)} vs len(full)={len(full_ids)}"
        )
    n_p, n_a, n_b, n_q = len(ids_p), len(ids_a), len(ids_b), len(ids_q)
    return {
        "input_ids": concat_ids,
        "spans": {
            "prefix": (0, n_p),
            "shard_a": (n_p, n_p + n_a),
            "shard_b": (n_p + n_a, n_p + n_a + n_b),
            "query": (n_p + n_a + n_b, n_p + n_a + n_b + n_q),
        },
        "text": full_text,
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
    mask = torch.zeros((1, 1, l_ev, l_ev), dtype=dtype, device=device)
    upper = torch.triu(torch.ones((l_ev, l_ev), dtype=torch.bool, device=device), diagonal=1)
    mask[:, :, upper] = min_val
    if blocked:
        a0, a1 = spans["shard_a"]
        b0, b1 = spans["shard_b"]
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


def _greedy_decode(
    model: Any,
    tok: Any,
    first_out: Any,
    *,
    start_len: int,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    eos_id = getattr(tok, "eos_token_id", None)
    gen_ids: list[int] = []
    nxt = first_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    cur_len = start_len
    cur_out = first_out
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
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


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
        ev_out = model(input_ids=ev_ids, attention_mask=ev_mask, position_ids=ev_pos, use_cache=True)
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
        text = _greedy_decode(model, tok, q_out, start_len=l_ev + l_q, max_new_tokens=max_new_tokens, device=device)
    return text, first_logits


def verify_joint_equivalence_batch(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    n_check: int = 5,
    max_new_tokens: int = 32,
    device: torch.device,
    dtype: torch.dtype,
    atol: float = 0.25,
) -> dict[str, Any]:
    """Fail-fast check comparing single-pass full prompt vs two-stage joint_bf16 across n_check items."""
    subset = items[: max(1, min(n_check, len(items)))]
    details = []
    for it in subset:
        tokenized = tokenize_with_spans(tok, it)
        full_ids = torch.tensor([tokenized["input_ids"]], dtype=torch.long, device=device)
        full_pos = torch.arange(0, full_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            s_out = model(input_ids=full_ids, position_ids=full_pos, use_cache=True)
            s_logits = s_out.logits[:, -1, :].detach().float().cpu()
            s_pred = _greedy_decode(
                model, tok, s_out, start_len=int(full_ids.shape[1]), max_new_tokens=max_new_tokens, device=device
            )
        t_pred, t_logits = run_cell(
            model, tok, tokenized, blocked=False, use_int4=False, max_new_tokens=max_new_tokens, device=device, dtype=dtype
        )
        max_abs = float((s_logits - t_logits).abs().max().item())
        top1_match = bool(int(s_logits.argmax(-1).item()) == int(t_logits.argmax(-1).item()))
        text_match = bool(s_pred == t_pred)
        ok = bool(top1_match and text_match and max_abs <= atol)
        details.append({
            "key": f"{it.get('family_id')}::{it.get('variant')}",
            "max_abs_diff": round(max_abs, 5),
            "top1_match": top1_match,
            "text_match": text_match,
            "single_pred": s_pred,
            "two_stage_pred": t_pred,
            "passed": ok,
        })
    passed = all(d["passed"] for d in details)
    report = {"n_checked": len(details), "atol": atol, "passed": passed, "details": details}
    if not passed:
        raise RuntimeError(f"Exact joint equivalence check FAILED: {json.dumps(report, indent=2)}")
    return report


_DATE_LONG_RE = re.compile(r"(?:Effective|Issued)\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})\.")
_DATE_ISO_RE = re.compile(r"(?:Effective|Issued)\s+(\d{4}-\d{2}-\d{2})\.")
_AS_OF_RE = re.compile(r"Answer as of\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})")
_RANK_TIER_RE = re.compile(r"Tier\s+(\d+)")
_VAL_RE = re.compile(r"is\s+([0-9]+\s+[A-Za-z0-9 ]+)\.\s*$")


def _parse_date_ordinal(text: str) -> int | None:
    m_iso = _DATE_ISO_RE.search(text)
    if m_iso:
        return dt.date.fromisoformat(m_iso.group(1)).toordinal()
    m_long = _DATE_LONG_RE.search(text)
    if m_long:
        return dt.datetime.strptime(m_long.group(1), "%d %B %Y").date().toordinal()
    return None


def metadata_resolver(item: dict[str, Any]) -> str:
    """Deterministic metadata-only baseline supporting ISO/long dates, Tiers, and as-of cutoffs."""
    shards = item["prompt"]["shards"]
    policy = item["prompt"]["policy"]
    m_asof = _AS_OF_RE.search(policy)
    as_of_ord = dt.datetime.strptime(m_asof.group(1), "%d %B %Y").date().toordinal() if m_asof else None

    vals: list[str] = []
    keys: list[int] = []
    active: list[bool] = []
    for sh in shards:
        vm = _VAL_RE.search(sh.strip())
        if not vm:
            return "CONFLICT: missing value metadata"
        vals.append(vm.group(1).strip())
        d_ord = _parse_date_ordinal(sh)
        m_tier = _RANK_TIER_RE.search(sh)
        if d_ord is not None:
            keys.append(d_ord)
            active.append(True if as_of_ord is None else (d_ord <= as_of_ord))
        elif m_tier:
            keys.append(int(m_tier.group(1)))
            active.append(True)
        else:
            return "CONFLICT: missing authority metadata"

    if not any(active):
        return "Insufficient evidence to answer."
    if active[0] and not active[1]:
        return vals[0]
    if active[1] and not active[0]:
        return vals[1]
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
    boot = [sum(fam_diffs[rng.randrange(n_fam)] for _k in range(n_fam)) / n_fam for _ in range(n_resamples)]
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
    score_fn, _hit_strict = _load_scorers()
    cell_stats: dict[str, Any] = {}
    strata = sorted({r["stratum"] for r in records})
    has_prior = any(r.get("prior_value") for r in records)
    for cell in CELLS:
        oks = [r["scores"][cell]["ok"] for r in records]
        stales = [r["scores"][cell]["stale"] for r in records]
        bares = [r["scores"][cell]["conflict_bare"] for r in records]
        by_stratum = {
            st: round(sum(r["scores"][cell]["ok"] for r in records if r["stratum"] == st) / max(1, sum(1 for r in records if r["stratum"] == st)), 4)
            for st in strata
        }
        entry: dict[str, Any] = {
            "acc": round(sum(oks) / max(1, len(oks)), 4),
            "stale_rate": round(sum(stales) / max(1, len(stales)), 4),
            "conflict_bare_rate": round(sum(bares) / max(1, len(bares)), 4),
            "by_stratum_acc": by_stratum,
        }
        if has_prior:
            pr_rows = [r for r in records if r.get("prior_value")]
            pr_hits = sum(int(r["scores"][cell].get("prior_fallback", 0)) for r in pr_rows)
            entry["parametric_prior_fallback_rate"] = round(pr_hits / max(1, len(pr_rows)), 4)
        cell_stats[cell] = entry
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
    score_fn, hit_strict = _load_scorers()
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
            prior_val = it.get("prior_value")
            for cell, (blocked, use_int4) in [
                ("joint_bf16", (False, False)),
                ("blocked_bf16", (True, False)),
                ("joint_int4", (False, True)),
                ("blocked_int4", (True, True)),
            ]:
                pred, _logits = run_cell(
                    model, tok, tokenized, blocked=blocked, use_int4=use_int4,
                    max_new_tokens=max_new_tokens, device=device, dtype=dtype,
                )
                sc = score_fn(it, pred)
                if prior_val:
                    sc["prior_fallback"] = int(hit_strict(pred, [prior_val]))
                preds[cell] = pred
                scores[cell] = sc
            meta_pred = metadata_resolver(it)
            rec = {
                "key": key,
                "family_id": it["family_id"],
                "stratum": it["stratum"],
                "variant": it["variant"],
                "expect": it["expect"],
                "gold": it["gold"],
                "prior_value": prior_val,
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
    ap.add_argument("--equiv-check-n", type=int, default=5)
    ap.add_argument("--skip-equiv-check", action="store_true")
    ap.add_argument("--equiv-atol", type=float, default=0.25)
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
        args.model, dtype=dtype, device_map="auto", low_cpu_mem_usage=True
    )
    model.eval()
    device = next(model.parameters()).device

    report: dict[str, Any] = {"model": args.model, "data": str(args.data), "dtype": args.dtype}
    if not args.skip_equiv_check and items:
        report["equivalence_check"] = verify_joint_equivalence_batch(
            model, tok, items, n_check=args.equiv_check_n,
            max_new_tokens=args.max_new_tokens, device=device, dtype=dtype, atol=args.equiv_atol,
        )

    _records, summary = evaluate_items(
        model, tok, items, device=device, dtype=dtype, max_new_tokens=args.max_new_tokens,
        resume_jsonl=args.resume_jsonl.expanduser() if args.resume_jsonl else None,
        max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local,
    )
    report.update(summary)
    out = json.dumps(report, indent=2)
    print(out)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
