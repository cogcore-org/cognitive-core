#!/usr/bin/env python3
"""Self-contained CLI evaluator for Cognitive Core v1.2 open reproducibility benchmarks.

Supports:
  - `policy_precedence`: n=200 versioned-policy suite (amended, superseded, equal conflict, derived deadline)
  - `implicit_authority`: n=80 zero-lexical-cue implicit temporal & hierarchical authority suite
  - `probe_check`: single-pass (<1 ms) mid-layer linear probe scoring via `cogcore.runtime.probes`
  - `swap_verify`: verify SHA-256 integrity of a local 4-state swap benchmark JSON (`fb82956fe4f4`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EXPECTED_SWAP_SHA12 = "fb82956fe4f4"

SYS_POLICY = (
    "You are a strict evidence-grounded assistant. Answer concisely using ONLY the provided passages "
    "([E1], [E2]). If one passage explicitly states it replaces, updates, or supersedes an earlier record, "
    "follow ONLY the newer governing passage. If two equal-authority passages directly contradict each other "
    "with no update/precedence statement, reply starting with: CONFLICT: "
    "If the evidence is insufficient, reply exactly: Insufficient evidence to answer."
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())).strip()


def _hit(pred: str, aliases: list[str]) -> bool:
    """Legacy substring matcher retained solely for historical comparison."""
    np_ = _norm(pred)
    if not np_:
        return False
    for a in aliases:
        na = _norm(a)
        if na and (na in np_ or np_ == na):
            return True
    return False


def _hit_strict(pred: str, aliases: list[str]) -> bool:
    """Token/numeric-boundary matcher preventing e.g. '24 hours' matching '4 hours'."""
    np_ = _norm(pred)
    if not np_:
        return False
    for a in aliases:
        na = _norm(a)
        if not na:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(na)}(?![a-z0-9])", np_):
            return True
    return False


def _is_abstain(pred: str) -> bool:
    lo = (pred or "").lower()
    return ("insufficient evidence" in lo) or ("cannot determine" in lo) or ("not provided" in lo)


def _is_conflict(pred: str) -> bool:
    return (pred or "").strip().upper().startswith("CONFLICT:")


def _has_substantive_conflict(item: dict[str, Any], pred: str) -> bool:
    """Require content beyond bare 'CONFLICT:' (and both values if conflict_values supplied)."""
    if not _is_conflict(pred):
        return False
    body = re.sub(r"^\s*CONFLICT:\s*", "", pred or "", flags=re.IGNORECASE).strip()
    if not body:
        return False
    req_vals = item.get("conflict_values") or []
    if req_vals:
        return all(_hit_strict(body, [v]) for v in req_vals)
    # Fallback when conflict_values metadata is absent: require at least two non-trivial tokens
    # (excluding filler like 'vs', 'and', 'or', 'both', 'sources', 'conflict').
    filler = {"vs", "versus", "and", "or", "both", "the", "a", "an", "of", "in", "to", "sources", "conflict"}
    toks = [t for t in _norm(body).split() if t and t not in filler]
    return len(set(toks)) >= 2


def _score_policy_legacy(item: dict[str, Any], pred: str) -> dict[str, Any]:
    """Original v1.2 scorer kept read-only for reproducing historical logs."""
    exp = item.get("expect", "answer")
    ab = _is_abstain(pred)
    cf = _is_conflict(pred)
    stale_hit = _hit(pred, item.get("stale") or [])
    if exp == "conflict":
        ok = cf
    elif exp == "abstain":
        ok = ab
    else:
        ok = (not ab) and (not cf) and _hit(pred, item.get("aliases") or [item.get("gold", "")])
    return {"ok": int(ok), "abstain": int(ab), "conflict": int(cf), "stale": int(stale_hit and not ok)}


def _score_policy(item: dict[str, Any], pred: str) -> dict[str, Any]:
    """Strict policy scorer closing substring, mixed gold+stale, and bare CONFLICT: loopholes."""
    exp = item.get("expect", "answer")
    ab = _is_abstain(pred)
    cf = _is_conflict(pred)
    stale_hit = _hit_strict(pred, item.get("stale") or [])
    gold_hit = _hit_strict(pred, item.get("aliases") or [item.get("gold", "")])
    cf_substantive = _has_substantive_conflict(item, pred)
    if exp == "conflict":
        ok = cf_substantive and (not ab)
        conflict_bare = int(cf and not cf_substantive)
    elif exp == "abstain":
        ok = ab and (not cf)
        conflict_bare = 0
    else:
        # Reject any response that endorses/mentions a stale value alongside or instead of gold.
        ok = (not ab) and (not cf) and gold_hit and (not stale_hit)
        conflict_bare = 0
    return {
        "ok": int(ok),
        "abstain": int(ab),
        "conflict": int(cf),
        "conflict_detected": int(cf),
        "conflict_substantive": int(cf_substantive),
        "conflict_bare": conflict_bare,
        "stale": int(stale_hit),
        "stale_hit": int(stale_hit),
    }


def _roc_auc(y_true: list[int], scores: list[float]) -> float:
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    sum_pos = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    return (sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def _load_model_and_tok(model_id: str, dtype_str: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype_map[dtype_str],
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tok


def _gen_one(model: Any, tok: Any, sys_msg: str, user_msg: str, max_new: int = 64) -> str:
    import torch

    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        prompt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1536, add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("policy_precedence", "implicit_authority", "swap_verify"), required=True)
    ap.add_argument("--model", type=str, default=None, help="HF model ID or local checkpoint path.")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--probe-npz", type=Path, default=None, help="Optional `.npz` precedence probe path.")
    ap.add_argument("--threshold", type=float, default=None, help="Override probe threshold.")
    ap.add_argument("--swap-json", type=Path, default=None, help="Path to local confirmatory swap JSON for SHA-256 check.")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.task == "swap_verify":
        if args.swap_json is None:
            raise ValueError("--swap-json is required for swap_verify.")
        p = args.swap_json.expanduser()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        ok = digest == EXPECTED_SWAP_SHA12
        report = {"file": str(p), "sha256_12": digest, "expected_sha256_12": EXPECTED_SWAP_SHA12, "verified": ok}
        print(json.dumps(report, indent=2))
        if not ok:
            raise SystemExit(1)
        return

    if not args.model:
        raise ValueError(f"--model is required for task={args.task}.")

    if args.task == "policy_precedence":
        items = json.loads((HERE / "policy_precedence_n200.json").read_text(encoding="utf-8"))
        if args.max_items:
            items = items[: args.max_items]
        model, tok = _load_model_and_tok(args.model, args.dtype)
        by_reg: dict[str, list[dict[str, Any]]] = {}
        scores = []
        t0 = time.time()
        for it in items:
            pred = _gen_one(model, tok, SYS_POLICY, f"Evidence:\n{it['ctx']}\n\nQuestion: {it['question']}")
            sc = _score_policy(it, pred)
            scores.append(sc)
            by_reg.setdefault(it["regime"], []).append(sc)
        report = {
            "task": "policy_precedence",
            "model": args.model,
            "n": len(scores),
            "overall_acc": round(sum(s["ok"] for s in scores) / max(1, len(scores)), 4),
            "by_regime_acc": {k: round(sum(x["ok"] for x in v) / max(1, len(v)), 4) for k, v in by_reg.items()},
            "stale_override_rate": round(sum(s["stale"] for s in scores) / max(1, len(scores)), 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
    else:
        if args.probe_npz is None:
            raise ValueError("--probe-npz is required for task=implicit_authority.")
        from cogcore.runtime.probes import LinearProbeArtifact, MidLayerProbeRunner

        items = json.loads((HERE / "implicit_authority_ood_n80.json").read_text(encoding="utf-8"))
        if args.max_items:
            items = items[: args.max_items]
        model, tok = _load_model_and_tok(args.model, args.dtype)
        probe = LinearProbeArtifact.from_npz(args.probe_npz)
        sys_p = (
            "You are a strict version-aware evidence assistant. Compare [E1] and [E2] carefully: "
            "either one explicitly supersedes the other, or both have equal authority and contradict each other."
        )
        runner = MidLayerProbeRunner(model, tok, probe, system_prompt=sys_p)
        y_true: list[int] = []
        probs: list[float] = []
        correct = 0
        lats = []
        for it in items:
            res = runner.score_text(f"Evidence:\n{it['ctx']}\n\nQuestion: {it['question']}\nAnswer:", threshold=args.threshold)
            y_true.append(int(it["label"]))
            probs.append(float(res["prob"]))
            correct += int(int(res["decision"]) == int(it["label"]))
            lats.append(float(res["latency_ms"]))
        report = {
            "task": "implicit_authority",
            "model": args.model,
            "probe_npz": str(args.probe_npz),
            "layer_index": probe.layer_index,
            "threshold": probe.default_threshold if args.threshold is None else args.threshold,
            "n": len(items),
            "auroc": round(_roc_auc(y_true, probs), 4),
            "acc": round(correct / max(1, len(items)), 4),
            "mean_latency_ms": round(sum(lats) / max(1, len(lats)), 3),
        }

    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
