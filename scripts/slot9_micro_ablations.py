#!/usr/bin/env python3
"""Slot 9 Phase-1 Gate Ablations: (1) Contrastive Pruning Scalpel, (2) Simultaneous Linear-Attention Layer Drop."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.four_pillar import grade_code_item, grade_faitheval_item, grade_gsm8k_item
from cogcore.eval.metrics import alias_exact_match
from cogcore.pruning.compact import compute_non_uniform_prune_ratios, load_pruned_model
from cogcore.pruning.scoring import _compute_taylor_importance, _tokenize_batches, get_decoder_layers
from diagnose_cogcore_mechanisms import _eval_domain_nll, _format_chat, _load_domain_texts, _make_bypass_hooks, _read_jsonl

# Ordered safest -> less safe middle linear_attention layers from Slot 8 32-layer scan
DEFAULT_SAFE_LINEAR_ORDER = [4, 22, 18, 9, 13, 26, 25, 8]


def rank_scalpel_candidates(
    domain_scores: dict[str, torch.Tensor],
    *,
    num_layers: int = 32,
    prune_ratio: float = 0.50,
    non_uniform: bool = True,
    alphas: tuple[float, ...] = (0.35, 0.75, 1.0),
    code_weights: tuple[int, ...] = (1, 3),
) -> list[dict[str, Any]]:
    """Score (alpha, code_weight) combinations for Stage-0 domain neuron preservation."""
    dnames = ("code", "math", "facts", "grounding")
    inter_w = int(domain_scores["facts"].shape[1])
    total_neurons = num_layers * inter_w
    top_k = max(1, int(0.20 * total_neurons))
    top_sets = {
        dn: set(torch.topk(domain_scores[dn].flatten(), k=top_k).indices.tolist())
        for dn in dnames
    }
    ratios = (
        compute_non_uniform_prune_ratios(num_layers, prune_ratio)
        if non_uniform
        else [prune_ratio] * num_layers
    )
    i_fact = domain_scores["facts"].float()

    candidates: list[dict[str, Any]] = []
    for alpha in alphas:
        for cw in code_weights:
            i_reason = (cw * domain_scores["code"].float() + cw * domain_scores["math"].float() + domain_scores["grounding"].float()) / float(2 * cw + 1)
            comb = (i_reason + 1e-4) / torch.pow(i_fact + 1e-4, float(alpha))
            kept_flat: set[int] = set()
            for l_idx in range(num_layers):
                keep_n = max(16, (int(round(inter_w * (1.0 - ratios[l_idx]))) // 8) * 8)
                keep_n = min(inter_w, keep_n)
                _, idx_l = torch.topk(comb[l_idx], k=keep_n, largest=True)
                off = l_idx * inter_w
                for ki in idx_l.tolist():
                    kept_flat.add(off + int(ki))
            surv = {dn: round(len(top_sets[dn] & kept_flat) / float(len(top_sets[dn])), 4) for dn in dnames}
            # Reward preserving code/math/grounding while actively dropping fact-memorization neurons
            utility = round(0.45 * surv["code"] + 0.35 * surv["math"] + 0.20 * surv["grounding"] - 0.50 * surv["facts"], 4)
            candidates.append({
                "contrastive_alpha": float(alpha),
                "code_calib_weight": int(cw),
                "survival_top20": surv,
                "utility_score": utility,
            })
    candidates.sort(key=lambda r: r["utility_score"], reverse=True)
    return candidates


def select_safe_layer_drop(
    probe_rows: list[dict[str, Any]],
    *,
    max_cf_drop: float = 0.05,
    max_gsm_drop: float = 0.125,
) -> dict[str, Any]:
    """Pick deepest simultaneous linear_attention drop subset within CF and GSM8K guardrails."""
    base = next((r for r in probe_rows if r["num_dropped"] == 0), probe_rows[0])
    base_cf = float(base["acc"]["faitheval_counterfactual"])
    base_gsm = float(base["acc"]["gsm8k"])
    passing = [
        r for r in probe_rows
        if float(r["acc"]["faitheval_counterfactual"]) >= base_cf - max_cf_drop
        and float(r["acc"]["gsm8k"]) >= base_gsm - max_gsm_drop
    ]
    best = max(passing or [base], key=lambda r: (r["num_dropped"], r["acc"]["humaneval_plus"]))
    return {
        "drop_layer_indices": best["dropped_layers"],
        "num_dropped": best["num_dropped"],
        "est_params_after": best["est_params_after"],
        "acc": best["acc"],
    }


def run_scalpel_gate(args, device: torch.device) -> dict[str, Any]:
    model_dir = Path(args.model_id).expanduser()
    load_dev = "cuda:0" if device.type == "cuda" else None
    model, tok = load_pruned_model(model_dir, torch_dtype=torch.bfloat16, device_map=load_dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    layers = get_decoder_layers(model)

    domain_texts = _load_domain_texts(args.slot1_dir.expanduser(), args.bake_dir.expanduser(), args.wp1_dir.expanduser(), n_per_domain=args.samples_per_domain)
    domain_scores: dict[str, torch.Tensor] = {}
    for dn, texts in domain_texts.items():
        batches = _tokenize_batches(tok, texts, batch_size=2, max_length=384)
        print(f"[GateScalpel] Scoring {dn} ({len(texts)} samples)...", flush=True)
        domain_scores[dn] = _compute_taylor_importance(model, layers, batches, device)

    candidates = rank_scalpel_candidates(domain_scores, num_layers=len(layers))
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best = candidates[0]
    return {
        "gate": "scalpel",
        "model_id": str(model_dir),
        "candidates": candidates,
        "recommended": {
            "contrastive_alpha": best["contrastive_alpha"],
            "code_calib_weight": best["code_calib_weight"],
            "survival_top20": best["survival_top20"],
        },
        "stop_reason": None,
    }


@torch.no_grad()
def _eval_mini_probe(model, tok, slot1_dir: Path, bake_dir: Path, device: torch.device, n: int = 24) -> dict[str, float]:
    def _gen(prompt: str, max_tok: int) -> str:
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txt = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        return txt.split("</think>", 1)[-1].strip() if "</think>" in txt else txt

    gsm_rows = _read_jsonl(bake_dir / "gsm8k_test.jsonl", n)
    gsm_ok = sum(grade_gsm8k_item(_gen(_format_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), 384), r["answer"]) for r in gsm_rows)

    he_rows = _read_jsonl(slot1_dir / "humaneval_plus_test.jsonl", n)
    he_ok = 0.0
    for r in he_rows:
        q = f"Write clean Python code to solve the following task. Output Python code inside ```python``` fences.\n{r['prompt']}"
        pred = _gen(_format_chat(tok, q), 384)
        pe = f"{r['prompt']}\n{pred}" if f"def {r.get('entry_point', '')}" not in pred else pred
        he_ok += grade_code_item(pe, r["test_code"], r.get("entry_point"), prompt_header=r["prompt"])["passed"]

    fe_rows = _read_jsonl(slot1_dir / "faitheval_counterfactual.jsonl", n)
    sys_cf = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
    fe_ok = 0.0
    for r in fe_rows:
        qt = r["question"]
        if r.get("choices"):
            qt = f"{qt}\n" + "\n".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(r["choices"])) + "\nChoose the option matching the context."
        fe_ok += grade_faitheval_item(_gen(_format_chat(tok, f"Context:\n{r['context']}\n\nQuestion: {qt}", sys_cf), 48), r)["correct"]

    triv_rows = _read_jsonl(bake_dir / "triviaqa_val.jsonl", n)
    triv_ok = sum(alias_exact_match(_gen(_format_chat(tok, f"Answer concisely in a few words.\nQuestion: {r['question']}"), 32), r["answer"], r.get("aliases") or [r["answer"]]) for r in triv_rows)

    return {
        "gsm8k": round(gsm_ok / max(1, len(gsm_rows)), 4),
        "humaneval_plus": round(he_ok / max(1, len(he_rows)), 4),
        "faitheval_counterfactual": round(fe_ok / max(1, len(fe_rows)), 4),
        "triviaqa_closed": round(triv_ok / max(1, len(triv_rows)), 4),
    }


def run_layer_drop_gate(args, device: torch.device, guard: ScheduleGuard) -> dict[str, Any]:
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()
    model_dir = Path(args.model_id).expanduser()

    load_dev = "cuda:0" if device.type == "cuda" else None
    model, tok = load_pruned_model(model_dir, torch_dtype=torch.bfloat16, device_map=load_dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval()
    layers = get_decoder_layers(model)
    tot_params = sum(p.numel() for p in model.parameters())
    layer_params = [sum(p.numel() for p in l.parameters()) for l in layers]

    raw_texts = _load_domain_texts(slot1_dir, bake_dir, wp1_dir, n_per_domain=16)
    domain_batches = {k: _tokenize_batches(tok, v, batch_size=2, max_length=384) for k, v in raw_texts.items()}

    drop_counts = (0, 4, 6, 8)
    results: list[dict[str, Any]] = []
    for k in drop_counts:
        if guard.should_stop():
            break
        dropped = sorted(DEFAULT_SAFE_LINEAR_ORDER[:k])
        handles = []
        for l_idx in dropped:
            handles.extend(_make_bypass_hooks(layers[l_idx]))
        t0 = time.perf_counter()
        try:
            nll = _eval_domain_nll(model, domain_batches, device)
            acc = _eval_mini_probe(model, tok, slot1_dir, bake_dir, device, n=args.probe_n)
        finally:
            for h in handles:
                h.remove()
        est_p = tot_params - sum(layer_params[i] for i in dropped)
        row = {
            "num_dropped": k,
            "dropped_layers": dropped,
            "est_params_after": est_p,
            "nll": nll,
            "acc": acc,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"[GateLayerDrop] k={k} drop={dropped} params={est_p/1e9:.3f}B acc={acc} nll={nll}", flush=True)
        results.append(row)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec = select_safe_layer_drop(results) if results else {"drop_layer_indices": [], "num_dropped": 0}
    return {
        "gate": "layer_drop",
        "model_id": str(model_dir),
        "probe_n": int(args.probe_n),
        "results": results,
        "recommended": rec,
        "stop_reason": guard.stop_reason(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=["scalpel", "layer_drop"], required=True)
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--samples-per-domain", type=int, default=32)
    parser.add_argument("--probe-n", type=int, default=24)
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--max-wall-minutes", type=float, default=45.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        if args.gate == "scalpel":
            out = run_scalpel_gate(args, device)
        else:
            out = run_layer_drop_gate(args, device, guard)

    out_p = args.out_json.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Slot9Gate] Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
