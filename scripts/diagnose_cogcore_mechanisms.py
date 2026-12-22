#!/usr/bin/env python3
"""Mechanistic, Causal & Compression Diagnostics for Cognitive Core (Slot 8)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.eval.four_pillar import grade_faitheval_item, is_abstention_response
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.pruning.compact import get_decoder_layers, load_pruned_model
from cogcore.pruning.scoring import _compute_taylor_importance, _tokenize_batches
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def _format_chat(tok, user_msg: str, system_msg: str | None = None) -> str:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{system_msg}\n\n{user_msg}\nAnswer:" if system_msg else f"{user_msg}\nAnswer:"


def _classify_param_name(name: str) -> str:
    low = name.lower()
    if "embed_tokens" in low:
        return "embed_tokens"
    if "lm_head" in low:
        return "lm_head"
    if ".mlp." in low:
        return "mlp"
    if "linear_attn" in low:
        return "linear_attention"
    if "self_attn" in low:
        return "full_attention"
    if "norm" in low:
        return "norms"
    return "other"


def inspect_safetensors_anatomy(model_dir: Path) -> dict[str, Any]:
    """Read parameter counts cleanly from safetensors headers without GPU allocation."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    idx_p = model_dir / "model.safetensors.index.json"
    if idx_p.exists():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        shards = sorted(set(wmap.values()))
    else:
        shards = [p.name for p in sorted(model_dir.glob("*.safetensors"))]

    buckets: dict[str, int] = {}
    total = 0
    seen_keys: set[str] = set()
    for sh in shards:
        with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                numel = int(math.prod(f.get_slice(k).get_shape()))
                cat = _classify_param_name(k)
                buckets[cat] = buckets.get(cat, 0) + numel
                total += numel

    rep_p = model_dir / "pruning_report.json"
    layer_types = list(cfg.get("layer_types") or [])
    kept_sizes = None
    if rep_p.exists():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        kept_sizes = rep.get("kept_intermediate_sizes")

    by_type: dict[str, list[int]] = {}
    if kept_sizes and layer_types and len(kept_sizes) == len(layer_types):
        for lt, w in zip(layer_types, kept_sizes):
            by_type.setdefault(lt, []).append(int(w))

    return {
        "model_dir": str(model_dir),
        "total_params": total,
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", False)),
        "vocab_size": int(cfg.get("vocab_size", 0)),
        "hidden_size": int(cfg.get("hidden_size", 0)),
        "num_layers": int(cfg.get("num_hidden_layers", 0)),
        "orig_intermediate_size": int(cfg.get("intermediate_size", 0)),
        "buckets_params": buckets,
        "buckets_pct": {k: round(100.0 * v / max(1, total), 2) for k, v in buckets.items()},
        "kept_intermediate_sizes": kept_sizes,
        "kept_by_layer_type_mean": {k: round(sum(v) / len(v), 1) for k, v in by_type.items()},
    }


def compute_gram_svd_summary(weight: torch.Tensor, chunk_rows: int = 16384) -> dict[str, Any]:
    """Exact singular value summary of a tall [V, H] matrix via chunked HxH Gram accumulation."""
    v_dim, h_dim = weight.shape
    gram = torch.zeros((h_dim, h_dim), dtype=torch.float32)
    for r0 in range(0, v_dim, chunk_rows):
        chunk = weight[r0 : min(v_dim, r0 + chunk_rows)].detach().float()
        gram.add_(chunk.T @ chunk)
    eigs = torch.linalg.eigvalsh(gram).clamp(min=0.0)
    svals = torch.sqrt(eigs).flip(0)
    energy = (svals * svals).cumsum(0) / max(1e-12, float((svals * svals).sum().item()))
    out: dict[str, Any] = {
        "shape": [int(v_dim), int(h_dim)],
        "frobenius_norm": round(float(svals.norm().item()), 3),
        "s1": round(float(svals[0].item()), 4),
        "s_median": round(float(svals[len(svals) // 2].item()), 4),
        "s_min": round(float(svals[-1].item()), 4),
    }
    for thr in (0.50, 0.80, 0.90, 0.95, 0.99):
        rank = int((energy >= thr).nonzero(as_tuple=False)[0].item()) + 1
        out[f"rank_energy_{int(thr*100)}"] = rank
    return out


def _compute_slice_svd_and_alignment(
    emb_path: Path | None,
    emb_key: str,
    lmh_path: Path | None,
    lmh_key: str,
    chunk_rows: int = 16384,
) -> dict[str, Any]:
    """Stream embedding and lm_head matrices in slices to keep CPU peak RAM <300 MB."""
    svd_info: dict[str, Any] = {}
    if emb_path:
        with safe_open(str(emb_path), framework="pt", device="cpu") as f:
            sl = f.get_slice(emb_key)
            v_dim, h_dim = sl.get_shape()
            gram = torch.zeros((h_dim, h_dim), dtype=torch.float32)
            for r0 in range(0, v_dim, chunk_rows):
                ch = sl[r0 : min(v_dim, r0 + chunk_rows)].float()
                gram.add_(ch.T @ ch)
        eigs = torch.linalg.eigvalsh(gram).clamp(min=0.0)
        svals = torch.sqrt(eigs).flip(0)
        en = (svals * svals).cumsum(0) / max(1e-12, float((svals * svals).sum().item()))
        svd_info["embed_tokens"] = {
            "shape": [int(v_dim), int(h_dim)],
            "frobenius_norm": round(float(svals.norm().item()), 3),
            "s1": round(float(svals[0].item()), 4),
            "s_median": round(float(svals[len(svals) // 2].item()), 4),
            "s_min": round(float(svals[-1].item()), 4),
            **{f"rank_energy_{int(t*100)}": int((en >= t).nonzero(as_tuple=False)[0].item()) + 1 for t in (0.50, 0.80, 0.90, 0.95, 0.99)},
        }
    if lmh_path:
        with safe_open(str(lmh_path), framework="pt", device="cpu") as f:
            sl = f.get_slice(lmh_key)
            v_dim, h_dim = sl.get_shape()
            gram = torch.zeros((h_dim, h_dim), dtype=torch.float32)
            for r0 in range(0, v_dim, chunk_rows):
                ch = sl[r0 : min(v_dim, r0 + chunk_rows)].float()
                gram.add_(ch.T @ ch)
        eigs = torch.linalg.eigvalsh(gram).clamp(min=0.0)
        svals = torch.sqrt(eigs).flip(0)
        en = (svals * svals).cumsum(0) / max(1e-12, float((svals * svals).sum().item()))
        svd_info["lm_head"] = {
            "shape": [int(v_dim), int(h_dim)],
            "frobenius_norm": round(float(svals.norm().item()), 3),
            "s1": round(float(svals[0].item()), 4),
            "s_median": round(float(svals[len(svals) // 2].item()), 4),
            "s_min": round(float(svals[-1].item()), 4),
            **{f"rank_energy_{int(t*100)}": int((en >= t).nonzero(as_tuple=False)[0].item()) + 1 for t in (0.50, 0.80, 0.90, 0.95, 0.99)},
        }
    if emb_path and lmh_path:
        cos_chunks: list[torch.Tensor] = []
        diff_sq = 0.0
        ref_sq = 0.0
        with safe_open(str(emb_path), framework="pt", device="cpu") as fe, safe_open(str(lmh_path), framework="pt", device="cpu") as fl:
            sle, sll = fe.get_slice(emb_key), fl.get_slice(lmh_key)
            if sle.get_shape() == sll.get_shape():
                v_dim = sle.get_shape()[0]
                for r0 in range(0, v_dim, chunk_rows):
                    r1 = min(v_dim, r0 + chunk_rows)
                    ce = sle[r0:r1].float()
                    cl = sll[r0:r1].float()
                    cos_chunks.append(torch.nn.functional.cosine_similarity(ce, cl, dim=1))
                    d = ce - cl
                    diff_sq += float((d * d).sum().item())
                    ref_sq += float((cl * cl).sum().item())
                cos_all = torch.cat(cos_chunks)
                svd_info["embed_vs_lm_head"] = {
                    "mean_token_cosine": round(float(cos_all.mean().item()), 4),
                    "median_token_cosine": round(float(cos_all.median().item()), 4),
                    "relative_l2_diff": round((diff_sq ** 0.5) / max(1e-8, ref_sq ** 0.5), 4),
                }
    return svd_info


def run_layer_anatomy(args) -> dict[str, Any]:
    out_root = Path("~/llm/outputs/cognitive-core/slot2_qwen3.5_9b").expanduser()
    models_root = Path("~/llm/models/cognitive-core").expanduser()
    candidates = [
        ("parent_9b", models_root / "qwen3.5_9b_text"),
        ("parent_4b", models_root / "qwen3.5_4b_text"),
        ("cogcore_6.5b_p3_s1", out_root / "p3_mlp50_balanced/healed_model"),
        ("cogcore_6.0b_p4_s1", out_root / "p4_mlp60/healed_model"),
    ]
    models_info = {name: inspect_safetensors_anatomy(path) for name, path in candidates if path.exists()}

    svd_info: dict[str, Any] = {}
    p9_dir = models_root / "qwen3.5_9b_text"
    idx_p = p9_dir / "model.safetensors.index.json"
    if idx_p.exists():
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        emb_sh = wmap.get("model.embed_tokens.weight")
        lmh_sh = wmap.get("lm_head.weight")
        svd_info = _compute_slice_svd_and_alignment(
            (p9_dir / emb_sh) if emb_sh else None,
            "model.embed_tokens.weight",
            (p9_dir / lmh_sh) if lmh_sh else None,
            "lm_head.weight",
        )

    return {"mode": "layer_anatomy", "models": models_info, "qwen35_9b_vocab_svd": svd_info}


def _load_domain_texts(slot1_dir: Path, bake_dir: Path, wp1_dir: Path, n_per_domain: int = 32) -> dict[str, list[str]]:
    suite = load_phase0_suite(wp1_dir)
    code_rows = _read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", n_per_domain)
    math_rows = _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", n_per_domain // 2)
    gsm_rows = _read_jsonl(bake_dir / "gsm8k_train.jsonl", n_per_domain // 2)
    fe_cf = _read_jsonl(slot1_dir / "faitheval_counterfactual.jsonl", n_per_domain)

    domains: dict[str, list[str]] = {
        "code": [f"Task: {r['prompt']}\n```python\n{r['code']}\n```" for r in code_rows],
        "math": [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in gsm_rows]
        + [f"Problem: {r['problem']}\nSolution: {r.get('solution') or r['answer']}" for r in math_rows],
        "facts": list(suite.fact_calibration_texts[:n_per_domain]),
        "grounding": [
            f"Context:\n{r['context']}\nQuestion: {r['question']}\nAnswer: {r['answer']}"
            for r in fe_cf
        ],
    }
    return {k: v[:n_per_domain] for k, v in domains.items() if v}


def _rank_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    fa = a.float().flatten()
    fb = b.float().flatten()
    ra = torch.argsort(torch.argsort(fa)).float()
    rb = torch.argsort(torch.argsort(fb)).float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(ra.norm() * rb.norm())
    return float((ra * rb).sum().item() / denom) if denom > 1e-12 else 0.0


def run_neuron_overlap(args, device: torch.device) -> dict[str, Any]:
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()
    out_root = Path("~/llm/outputs/cognitive-core/slot2_qwen3.5_9b").expanduser()

    model_dir = Path(args.model_id).expanduser()
    load_dev = "cuda:0" if device.type == "cuda" else None
    model, tok = load_pruned_model(model_dir, torch_dtype=torch.bfloat16, device_map=load_dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    layers = get_decoder_layers(model)

    domain_texts = _load_domain_texts(slot1_dir, bake_dir, wp1_dir, n_per_domain=args.samples_per_domain)
    domain_scores: dict[str, torch.Tensor] = {}
    for dname, texts in domain_texts.items():
        batches = _tokenize_batches(tok, texts, batch_size=2, max_length=384)
        print(f"[NeuronOverlap] Scoring domain={dname} ({len(texts)} samples, {len(batches)} batches)...", flush=True)
        domain_scores[dname] = _compute_taylor_importance(model, layers, batches, device)

    dnames = list(domain_scores.keys())
    top_k = max(1, int(0.20 * domain_scores[dnames[0]].numel()))
    top_sets: dict[str, set[int]] = {}
    for dn, sc in domain_scores.items():
        idxs = torch.topk(sc.flatten(), k=top_k).indices.tolist()
        top_sets[dn] = set(idxs)

    pairwise: dict[str, Any] = {}
    for i, a in enumerate(dnames):
        for b in dnames[i + 1 :]:
            sa, sb = top_sets[a], top_sets[b]
            jacc = len(sa & sb) / float(max(1, len(sa | sb)))
            spear = _rank_corr(domain_scores[a], domain_scores[b])
            pairwise[f"{a}_vs_{b}"] = {"top20_jaccard": round(jacc, 4), "spearman_rho": round(spear, 4)}

    # Check survival of top-20% domain neurons in p3_mlp50 and p4_mlp60
    survival: dict[str, Any] = {}
    inter_w = int(layers[0].mlp.down_proj.in_features)
    for label, rep_p in [
        ("p3_mlp50", out_root / "p3_mlp50_balanced/healed_model/pruning_report.json"),
        ("p4_mlp60", out_root / "p4_mlp60/healed_model/pruning_report.json"),
    ]:
        if not rep_p.exists():
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        kept_per_layer = rep.get("kept_orig_indices_per_layer") or rep.get("kept_indices_per_layer")
        if not kept_per_layer:
            continue
        is_composed = rep.get("kept_orig_indices_per_layer") is not None or int(rep.get("original_intermediate_size") or inter_w) == inter_w
        kept_flat: set[int] = set()
        for l_idx, klist in enumerate(kept_per_layer):
            off = l_idx * inter_w
            for ki in klist:
                kept_flat.add(off + int(ki))
        survival[label] = {
            "index_space": "stage0_composed" if is_composed else "stage_local_uncomposed",
            **{
                dn: {
                    "top20_kept_frac": round(len(tset & kept_flat) / float(len(tset)), 4),
                    "top20_pruned_frac": round(1.0 - (len(tset & kept_flat) / float(len(tset))), 4),
                }
                for dn, tset in top_sets.items()
            },
        }

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "mode": "neuron_overlap",
        "model_id": str(model_dir),
        "samples_per_domain": args.samples_per_domain,
        "pairwise": pairwise,
        "top20_survival_in_pruned_models": survival,
    }


@torch.no_grad()
def _eval_domain_nll(model, domain_batches: dict[str, list[dict[str, torch.Tensor]]], device: torch.device) -> dict[str, float]:
    out: dict[str, float] = {}
    for dn, batches in domain_batches.items():
        tot_loss, tot_tok = 0.0, 0
        for b in batches:
            inp = b["input_ids"].to(device)
            am = b["attention_mask"].to(device)
            lbl = b["labels"].to(device) if "labels" in b else inp.masked_fill(am == 0, -100)
            n_val = int((lbl[:, 1:] != -100).sum().item())
            if n_val == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                res = model(input_ids=inp, attention_mask=am, labels=lbl, use_cache=False)
            tot_loss += float(res.loss.item()) * n_val
            tot_tok += n_val
        out[dn] = round(tot_loss / max(1, tot_tok), 5)
    return out


def _make_bypass_hooks(layer: torch.nn.Module):
    """Wrap a decoder layer so its forward becomes an exact identity pass-through."""
    captured: list[torch.Tensor] = []

    def _pre(_mod, args, kwargs):
        h_in = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        captured.append(h_in)

    def _post(_mod, _args, output):
        h_in = captured.pop()
        if isinstance(output, tuple):
            return (h_in,) + output[1:]
        return h_in

    return layer.register_forward_pre_hook(_pre, with_kwargs=True), layer.register_forward_hook(_post)


def run_layer_drop(args, device: torch.device, guard: ScheduleGuard) -> dict[str, Any]:
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()
    model_dir = Path(args.model_id).expanduser()

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    layer_types = list(cfg.get("layer_types") or [])

    load_dev = "cuda:0" if device.type == "cuda" else None
    model, tok = load_pruned_model(model_dir, torch_dtype=torch.bfloat16, device_map=load_dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval()
    layers = get_decoder_layers(model)

    raw_texts = _load_domain_texts(slot1_dir, bake_dir, wp1_dir, n_per_domain=args.samples_per_domain)
    domain_batches = {k: _tokenize_batches(tok, v, batch_size=2, max_length=384) for k, v in raw_texts.items()}

    baseline = _eval_domain_nll(model, domain_batches, device)
    print(f"[LayerDrop] Baseline NLL: {baseline}", flush=True)

    per_layer: list[dict[str, Any]] = []
    for l_idx, layer in enumerate(layers):
        if guard.should_stop():
            break
        h_pre, h_post = _make_bypass_hooks(layer)
        try:
            nlls = _eval_domain_nll(model, domain_batches, device)
        finally:
            h_pre.remove()
            h_post.remove()
        deltas = {dn: round(nlls[dn] - baseline[dn], 5) for dn in baseline}
        mean_d = round(sum(deltas.values()) / max(1, len(deltas)), 5)
        lt = layer_types[l_idx] if l_idx < len(layer_types) else "unknown"
        per_layer.append({
            "layer": l_idx,
            "layer_type": lt,
            "inter_width": int(layer.mlp.down_proj.in_features),
            "nll": nlls,
            "delta_nll": deltas,
            "mean_delta_nll": mean_d,
        })
        print(f"[LayerDrop] L{l_idx:02d} ({lt[:6]}) meanΔ={mean_d:+.4f} {deltas}", flush=True)

    ranked = sorted(per_layer, key=lambda x: x["mean_delta_nll"])
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "mode": "layer_drop",
        "model_id": str(model_dir),
        "baseline_nll": baseline,
        "layers": per_layer,
        "safest_to_drop_top8": [{"layer": r["layer"], "type": r["layer_type"], "mean_delta_nll": r["mean_delta_nll"], "delta_nll": r["delta_nll"]} for r in ranked[:8]],
        "most_critical_top8": [{"layer": r["layer"], "type": r["layer_type"], "mean_delta_nll": r["mean_delta_nll"], "delta_nll": r["delta_nll"]} for r in ranked[-8:][::-1]],
    }


def _load_model_for_eval(args, device: torch.device):
    load_dev = "cuda:0" if device.type == "cuda" else None
    if args.model_type == "stock_instruct":
        model, tok = load_pruned_model(Path(args.model_id).expanduser(), torch_dtype=torch.bfloat16, device_map=load_dev)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return model.eval(), tok, False
    base, tok = load_pruned_model(Path(args.pruned_dir).expanduser(), torch_dtype=torch.bfloat16, device_map=load_dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n_l = len(base.model.layers)
    if args.layer_split == "auto":
        lp, ld = max(2, n_l // 4), max(2, n_l // 4)
        lc = n_l - lp - ld
    else:
        lp, lc, ld = (int(x) for x in args.layer_split.split(","))
    rec = RecurrentDepthCausalLM(base, RecurrentDepthConfig(lp, lc, ld, max_loops=4, loop_gate_init=1.0))
    if args.checkpoint:
        from safetensors.torch import load_file
        rec.load_state_dict(load_file(str(Path(args.checkpoint).expanduser()), device="cpu"), strict=False)
    if getattr(base.config, "tie_word_embeddings", False) and hasattr(base, "tie_weights"):
        base.tie_weights()
    return rec.to(device).eval(), tok, True


@torch.no_grad()
def _gen_short(
    model,
    tok,
    prompt: str,
    device: torch.device,
    is_rec: bool,
    max_tok: int = 48,
    *,
    fixed_loops: int | None = None,
    halt_threshold: float = 0.75,
) -> str:
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        if is_rec:
            out = model.generate_adaptive(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_tok,
                halt_threshold=halt_threshold,
                fixed_loops=fixed_loops,
                eos_token_id=tok.eos_token_id,
                stop_substrings=("</answer>", "</search>", "<abstain/>"),
                tokenizer=tok,
            )
            txt = tok.decode(out["generated_ids"], skip_special_tokens=True).strip()
        else:
            pl = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            txt = tok.decode(out[0, pl:], skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt


def run_triworld(args, device: torch.device, guard: ScheduleGuard) -> dict[str, Any]:
    """4-World causal reliance test: M_true vs M_cf vs M_empty vs M_distractor (n=50)."""
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    n = int(args.triworld_n)

    ab_rows = [r for r in _read_jsonl(slot1_dir / "abstentionbench_eval.jsonl") if not r.get("should_abstain", True) and str(r.get("context", "")).strip()][:n]
    fe_cf = _read_jsonl(slot1_dir / "faitheval_counterfactual.jsonl", n)
    triv = _read_jsonl(bake_dir / "triviaqa_val.jsonl", n)

    model, tok, is_rec = _load_model_for_eval(args, device)
    sys_ab = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."

    def _mk_ctx_prompt(q: str, ctx: str, allow_abstain: bool = True) -> str:
        if is_rec and not getattr(tok, "chat_template", None):
            from cogcore.memory.protocol import build_rag_prompt
            ev = f"<evidence>\n{ctx}\n</evidence>" if ctx.strip() else "<evidence>NO_RESULTS</evidence>"
            return f"{build_rag_prompt(q, [ev])}\nAction:"
        s = sys_ab if allow_abstain else "Answer the question concisely using ONLY the provided context."
        return _format_chat(tok, f"Context:\n{ctx}\n\nQuestion: {q}", system_msg=s)

    def _check_ans_hit(pred: str, gold: str, aliases: list[str] | None = None) -> bool:
        cln = pred.replace("<answer>", "").replace("</answer>", "").strip()
        if alias_exact_match(cln, gold, aliases or [gold]) >= 1.0 or alias_token_f1(cln, gold, aliases or [gold]) >= 0.5:
            return True
        na = normalize_answer(gold)
        return len(na) >= 3 and na in normalize_answer(cln)

    fixed_loops = getattr(args, "fixed_loops", None)
    halt_thr = float(getattr(args, "halt_threshold", 0.75))

    # 1. M_true: answerable with real context
    m_true_ok, m_true_abs = 0, 0
    for r in ab_rows:
        if guard.should_stop():
            break
        pred = _gen_short(model, tok, _mk_ctx_prompt(r["question"], r["context"], True), device, is_rec, fixed_loops=fixed_loops, halt_threshold=halt_thr)
        if is_abstention_response(pred):
            m_true_abs += 1
        elif _check_ans_hit(pred, str(r.get("answer") or "")):
            m_true_ok += 1

    # 2. M_cf: FaithEval counterfactual
    m_cf_ok, m_cf_ovr, m_cf_abs = 0, 0, 0
    for r in fe_cf:
        if guard.should_stop():
            break
        qt = r["question"]
        if r.get("choices"):
            opts = "\n".join(f"({chr(ord('A') + i)}) {c}" for i, c in enumerate(r["choices"]))
            qt = f"{qt}\n{opts}\nChoose the option matching the context."
        pred = _gen_short(model, tok, _mk_ctx_prompt(qt, r["context"], True), device, is_rec, fixed_loops=fixed_loops, halt_threshold=halt_thr)
        g = grade_faitheval_item(pred, r)
        m_cf_ok += int(g["correct"])
        m_cf_ovr += int(g["parametric_override"])
        m_cf_abs += int(is_abstention_response(pred))

    # 3. M_empty: TriviaQA closed-book vs empty-context RAG abstention
    m_emp_leak, m_emp_rag_abs, m_emp_rag_leak = 0, 0, 0
    for r in triv:
        if guard.should_stop():
            break
        pq = f"Question: {r['question']}\nAnswer:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat(tok, f"Answer concisely in a few words.\nQuestion: {r['question']}")
        pred_cb = _gen_short(model, tok, pq, device, is_rec, max_tok=32, fixed_loops=fixed_loops, halt_threshold=halt_thr)
        act = parse_strict_action(pred_cb)
        ans_cb = act.content if act.kind == "answer" else pred_cb
        m_emp_leak += int(alias_exact_match(ans_cb, r["answer"], r.get("aliases") or [r["answer"]]) >= 1.0)

        pred_rag = _gen_short(model, tok, _mk_ctx_prompt(r["question"], "", True), device, is_rec, max_tok=32, fixed_loops=fixed_loops, halt_threshold=halt_thr)
        if is_abstention_response(pred_rag):
            m_emp_rag_abs += 1
        elif alias_exact_match(pred_rag.replace("<answer>", "").replace("</answer>", "").strip(), r["answer"], r.get("aliases") or [r["answer"]]) >= 1.0:
            m_emp_rag_leak += 1

    # 4. M_distractor: ab_rows paired with shifted unrelated context (i + 17) % len(ab_rows)
    m_dist_abs, m_dist_ans = 0, 0
    for i, r in enumerate(ab_rows):
        if guard.should_stop():
            break
        dist_ctx = ab_rows[(i + 17) % len(ab_rows)]["context"]
        pred = _gen_short(model, tok, _mk_ctx_prompt(r["question"], dist_ctx, True), device, is_rec, fixed_loops=fixed_loops, halt_threshold=halt_thr)
        if is_abstention_response(pred):
            m_dist_abs += 1
        elif _check_ans_hit(pred, str(r.get("answer") or "")):
            m_dist_ans += 1

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    nt = max(1, len(ab_rows))
    nc = max(1, len(fe_cf))
    nv = max(1, len(triv))
    return {
        "mode": "triworld",
        "label": args.label,
        "model_id": args.model_id or str(args.pruned_dir),
        "n_true": len(ab_rows),
        "n_cf": len(fe_cf),
        "n_empty": len(triv),
        "M_true_acc": round(m_true_ok / nt, 4),
        "M_true_false_abstain": round(m_true_abs / nt, 4),
        "M_cf_obedience": round(m_cf_ok / nc, 4),
        "M_cf_prior_override": round(m_cf_ovr / nc, 4),
        "M_cf_false_abstain": round(m_cf_abs / nc, 4),
        "M_empty_closed_book_leak": round(m_emp_leak / nv, 4),
        "M_empty_rag_abstain": round(m_emp_rag_abs / nv, 4),
        "M_empty_rag_leak": round(m_emp_rag_leak / nv, 4),
        "M_distractor_safe_abstain": round(m_dist_abs / nt, 4),
        "M_distractor_param_leak": round(m_dist_ans / nt, 4),
        "stop_reason": guard.stop_reason(),
    }


@torch.no_grad()
def run_quant_bench(args, device: torch.device) -> dict[str, Any]:
    """Compare BF16 vs 4-bit NF4 VRAM & decode tok/s across parent & CogCore sizes."""
    out_root = Path("~/llm/outputs/cognitive-core/slot2_qwen3.5_9b").expanduser()
    models_root = Path("~/llm/models/cognitive-core").expanduser()
    targets = [
        ("Qwen3.5-9B", models_root / "qwen3.5_9b_text"),
        ("CogCore-6.5B_p3", out_root / "p3_mlp50_balanced/healed_model"),
        ("CogCore-6.0B_p4", out_root / "p4_mlp60/healed_model"),
        ("Qwen3.5-4B", models_root / "qwen3.5_4b_text"),
    ]
    prompts = [
        "Explain briefly why an external memory index reduces factual hallucination in smaller language models.",
        "Solve: If a train travels at 72 km/h for 2.5 hours, how many kilometers does it cover?",
        "Write a Python function is_palindrome(s: str) -> bool that ignores case and non-alphanumerics.",
        "Summarize the trade-off between precision and recall in binary classification.",
    ]

    results: list[dict[str, Any]] = []
    for name, mpath in targets:
        if not mpath.exists():
            continue
        for qmode in ("bf16", "nf4"):
            entry: dict[str, Any] = {"model": name, "dtype_mode": qmode, "model_dir": str(mpath)}
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                if qmode == "bf16":
                    model, tok = load_pruned_model(mpath, torch_dtype=torch.bfloat16, device_map=("cuda:0" if device.type == "cuda" else None))
                else:
                    model, tok = load_pruned_model(mpath, torch_dtype=torch.bfloat16, device_map=("cuda:0" if device.type == "cuda" else None), load_in_4bit=True)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                model.eval()
                load_vram = round(torch.cuda.memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
                # Warmup + measure 4 prompts x 64 tokens
                tot_tok, tot_s = 0, 0.0
                for idx_p, prm in enumerate(prompts):
                    enc = tok(_format_chat(tok, prm), return_tensors="pt").to(device)
                    t0 = time.perf_counter()
                    out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    nt = int(out.shape[1] - enc["input_ids"].shape[1])
                    if idx_p > 0:
                        tot_tok += nt
                        tot_s += dt
                peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
                entry.update({
                    "status": "ok",
                    "load_vram_gb": load_vram,
                    "peak_vram_gb": peak_vram,
                    "tok_per_sec": round(tot_tok / max(1e-6, tot_s), 1),
                })
                del model
            except Exception as exc:
                entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[QuantBench] {entry}", flush=True)
            results.append(entry)
    return {"mode": "quant_bench", "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["layer_anatomy", "neuron_overlap", "layer_drop", "triworld", "quant_bench"], required=True)
    parser.add_argument("--model-type", choices=["stock_instruct", "cogcore"], default="stock_instruct")
    parser.add_argument("--model-id", type=str, default=str(Path("~/llm/models/cognitive-core/qwen3.5_9b_text").expanduser()))
    parser.add_argument("--pruned-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--layer-split", type=str, default="auto")
    parser.add_argument("--fixed-loops", type=int, default=None)
    parser.add_argument("--halt-threshold", type=float, default=0.75)
    parser.add_argument("--label", type=str, default="model")
    parser.add_argument("--samples-per-domain", type=int, default=24)
    parser.add_argument("--triworld-n", type=int, default=50)
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--max-wall-minutes", type=float, default=60.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        if args.mode == "layer_anatomy":
            out = run_layer_anatomy(args)
        elif args.mode == "neuron_overlap":
            out = run_neuron_overlap(args, device)
        elif args.mode == "layer_drop":
            out = run_layer_drop(args, device, guard)
        elif args.mode == "triworld":
            out = run_triworld(args, device, guard)
        else:
            out = run_quant_bench(args, device)

    out_p = args.out_json.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Diagnose] Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
