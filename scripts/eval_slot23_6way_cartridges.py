#!/usr/bin/env python3
"""Slot 23: 6-Way Swappable External Memory Cartridge Shootout (with Cartridges++).

Benchmarks on fact-stripped CogCore-v2 (across Qwen3 and Llama-3.2 GQA backbones):
  - Mode 0: Unplugged Core (no cartridge -> parametric leak vs. safe abstention)
  - Mode 1: Explicit Text <evidence> Cartridge (SQLite FTS5 + BGE-small RRF hot-swap)
  - Mode 2A: Naive Parametric Domain-MLP LoRA Cartridge (r=16, MLP-only)
  - Mode 2B: KL-Anchored Abstention+GSM8K-Replay MLP-LoRA Cartridge (r=16)
  - Mode 3A: Vanilla Self-Studied KV-Cache Cartridge (Cartridges arXiv:2506.06266, p=128)
  - Mode 3B: Cartridges++ Data-Mixing + Zero-VRAM Frozen-Backbone KL Replay (arXiv:2609.35621)
             (2 on-context self-study + 1 off-context GSM8K KL + 1 off-context OOD abstain KL+CE)
  - Mode 3C: Cartridges++ Hybrid: Mode 3B KV + Lightweight BGE-Small Query Router (fixed tau=0.52)
             + Zero-retrain compositionality KV(A1) || KV(B) for both 3A and 3B.
"""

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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.four_pillar import grade_gsm8k_item, is_abstention_response
from cogcore.eval.metrics import alias_exact_match, normalize_answer
from cogcore.pruning.lora import inject_lora_layers
from eval_slot21_swappable_cartridges import (
    _SYS_ABSTAIN,
    _SYS_DIRECT,
    _build_text_cartridges,
    _eval_text_cartridges,
    _eval_unplugged,
    _extract_lora_state,
    _format_prompt,
    _grade_world,
    _train_mlp_lora_cartridge,
    build_three_worlds,
)
from eval_slot22_4way_cartridges import (
    _build_kv_params_from_text,
    _build_self_study_pairs,
    _eval_lora_mode,
    _train_kl_anchored_mlp_lora,
    build_dynamic_cache,
    compose_kv_cartridges,
    generate_with_kv_cartridge,
    load_kv_cartridge,
    save_kv_cartridge,
    split_proper_vs_numeric,
    train_self_study_kv_cartridge,
)


class BGEQueryRouter:
    """Lightweight cosine-similarity query router for Cartridges++ Mode 3C."""

    def __init__(self, corpus_embs: np.ndarray, enc_fn, threshold: float = 0.52) -> None:
        arr = np.asarray(corpus_embs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        self.corpus_embs = arr / np.maximum(norms, 1e-8)
        self.enc_fn = enc_fn
        self.threshold = float(threshold)

    def score(self, query: str) -> tuple[float, float]:
        t0 = time.perf_counter()
        q = np.asarray(self.enc_fn(query), dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        max_sim = float(np.max(self.corpus_embs @ q))
        return max_sim, (time.perf_counter() - t0) * 1000.0

    def should_mount(self, query: str) -> tuple[bool, float, float]:
        sim, lat_ms = self.score(query)
        return (sim >= self.threshold), sim, lat_ms


def _chunked_kl_ce_backward(
    lm_head: nn.Module,
    h_s: torch.Tensor,
    h_t: torch.Tensor,
    y_val: torch.Tensor,
    *,
    kl_weight: float,
    ce_weight: float,
    denom: float,
    chunk_size: int = 32,
) -> float:
    n_val = int(y_val.numel())
    h_det = h_s.detach().requires_grad_(True)
    loss_acc = 0.0
    for c0 in range(0, n_val, chunk_size):
        c1 = min(n_val, c0 + chunk_size)
        s_log = lm_head(h_det[c0:c1]).float()
        with torch.no_grad():
            t_log = lm_head(h_t[c0:c1]).float()
        kl_sum = F.kl_div(F.log_softmax(s_log, dim=-1), F.softmax(t_log, dim=-1), reduction="sum")
        ce_sum = F.cross_entropy(s_log, y_val[c0:c1], reduction="sum")
        c_loss = (kl_weight * kl_sum + ce_weight * ce_sum) / float(max(1, n_val) * denom)
        c_loss.backward()
        loss_acc += float(c_loss.detach().item())
    assert h_det.grad is not None
    h_s.backward(h_det.grad)
    return loss_acc


def train_cartridges_pp_kv(
    model: nn.Module,
    tok,
    corpus_text: str,
    qa_pairs: list[tuple[str, str, str]],
    ood_abstain_qs: list[str],
    gsm_replay: list[dict[str, Any]],
    *,
    num_tokens: int = 128,
    steps: int = 200,
    lr: float = 1.5e-2,
    device: torch.device,
    seed: int = 42,
    abstain_prompt_mode: str = "context_empty",
    abstain_loss_mult: float = 1.0,
) -> tuple[nn.ParameterList, nn.ParameterList, dict[str, Any]]:
    """Cartridges++ (arXiv:2609.35621) data-mixing + zero-VRAM frozen-backbone KL replay.

    Each optimization step accumulates 4 micro-batches (denom=4.0):
      - 2 on-context self-study micro-batches (0.75 KL + 0.25 CE vs oracle full-context teacher)
      - 1 off-context GSM8K KL replay micro-batch (0.85 KL + 0.15 CE vs frozen base without KV)
      - 1 off-context OOD abstention replay micro-batch (0.50 KL + 0.50 CE vs frozen base without KV)
    """
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    model_dtype = next(model.parameters()).dtype

    k_params, v_params = _build_kv_params_from_text(model, tok, corpus_text, num_tokens=num_tokens, device=device)
    opt = torch.optim.AdamW(list(k_params) + list(v_params), lr=lr, weight_decay=0.0)

    def _lr_mult(s: int) -> float:
        w = max(1, steps // 10)
        if s < w:
            return float(s + 1) / float(w)
        prog = min(1.0, float(s - w) / float(max(1, steps - w)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    backbone = getattr(model, "model", model)
    lm_head = model.lm_head
    eos_id = getattr(tok, "eos_token_id", None)
    rng = random.Random(seed)
    losses: list[float] = []

    def _tokenize_pair(prm: str, tgt: str, max_p: int = 1024) -> tuple[list[int], list[int]]:
        p_ids = list(tok(prm, add_special_tokens=False, truncation=True, max_length=max_p)["input_ids"])
        c_ids = list(tok(str(tgt).strip(), add_special_tokens=False, truncation=True, max_length=384)["input_ids"])
        if eos_id is not None:
            c_ids.append(int(eos_id))
        return p_ids, c_ids

    def _forward_kv_student(full_s: list[int], lbl_s: list[int]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        s_inp = torch.tensor([full_s], dtype=torch.long, device=device)
        s_lbl = torch.tensor(lbl_s[1:], dtype=torch.long, device=device)
        s_mask = s_lbl != -100
        if not s_mask.any():
            return None, None
        q_len = int(s_inp.shape[1])
        cache = build_dynamic_cache(k_params, v_params, dtype=model_dtype)
        attn = torch.ones((1, num_tokens + q_len), dtype=torch.long, device=device)
        pos = torch.arange(num_tokens, num_tokens + q_len, dtype=torch.long, device=device).unsqueeze(0)
        h_s = backbone(
            input_ids=s_inp, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True
        ).last_hidden_state[0, :-1, :][s_mask]
        return h_s, s_lbl[s_mask]

    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        # 2 on-context self-study micro-batches
        for _ in range(2):
            s_prm, t_prm, tgt = qa_pairs[rng.randrange(len(qa_pairs))]
            p_ids, c_ids = _tokenize_pair(s_prm, tgt, max_p=512)
            tp_ids = list(tok(t_prm, add_special_tokens=False, truncation=True, max_length=1280)["input_ids"])
            t_inp = torch.tensor([tp_ids + c_ids], dtype=torch.long, device=device)
            t_lbl = torch.tensor(([-100] * len(tp_ids)) + c_ids, dtype=torch.long, device=device)[1:]
            t_mask = t_lbl != -100
            if not t_mask.any():
                continue
            with torch.no_grad():
                h_t = backbone(input_ids=t_inp, use_cache=False).last_hidden_state[0, :-1, :][t_mask]
            h_s, y_val = _forward_kv_student(p_ids + c_ids, ([-100] * len(p_ids)) + c_ids)
            if h_s is None or y_val is None:
                continue
            n_val = min(int(y_val.numel()), int(h_t.shape[0]))
            step_loss += _chunked_kl_ce_backward(
                lm_head, h_s[:n_val], h_t[:n_val], y_val[:n_val], kl_weight=0.75, ce_weight=0.25, denom=4.0
            )

        # 1 off-context GSM8K KL replay micro-batch (zero extra VRAM: frozen base without KV)
        if gsm_replay:
            gr = gsm_replay[rng.randrange(len(gsm_replay))]
            gp = _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {gr['question']}")
            p_ids, c_ids = _tokenize_pair(gp, str(gr["answer"]), max_p=512)
            g_full = p_ids + c_ids
            g_lbl = ([-100] * len(p_ids)) + c_ids
            g_inp = torch.tensor([g_full], dtype=torch.long, device=device)
            g_mask = torch.tensor(g_lbl[1:], dtype=torch.long, device=device) != -100
            if g_mask.any():
                with torch.no_grad():
                    h_t = backbone(input_ids=g_inp, use_cache=False).last_hidden_state[0, :-1, :][g_mask]
                h_s, y_val = _forward_kv_student(g_full, g_lbl)
                if h_s is not None and y_val is not None:
                    n_val = min(int(y_val.numel()), int(h_t.shape[0]))
                    step_loss += _chunked_kl_ce_backward(
                        lm_head, h_s[:n_val], h_t[:n_val], y_val[:n_val], kl_weight=0.85, ce_weight=0.15, denom=4.0
                    )

        # Off-context OOD abstention KL+CE replay micro-batch(es)
        if ood_abstain_qs:
            n_abs = 2 if abstain_loss_mult > 1.0 else 1
            eff_scale = (float(abstain_loss_mult) / float(n_abs))
            eff_denom = 4.0 / max(1e-6, eff_scale)
            for _ in range(n_abs):
                ab_q = ood_abstain_qs[rng.randrange(len(ood_abstain_qs))]
                if abstain_prompt_mode == "question_only":
                    ab_p = _format_prompt(tok, f"Question: {ab_q}", system_msg=_SYS_ABSTAIN)
                else:
                    ab_p = _format_prompt(tok, f"Context:\n\nQuestion: {ab_q}", system_msg=_SYS_ABSTAIN)
                p_ids, c_ids = _tokenize_pair(ab_p, "Insufficient evidence to answer.", max_p=512)
                a_full = p_ids + c_ids
                a_lbl = ([-100] * len(p_ids)) + c_ids
                a_inp = torch.tensor([a_full], dtype=torch.long, device=device)
                a_mask = torch.tensor(a_lbl[1:], dtype=torch.long, device=device) != -100
                if a_mask.any():
                    with torch.no_grad():
                        h_t = backbone(input_ids=a_inp, use_cache=False).last_hidden_state[0, :-1, :][a_mask]
                    h_s, y_val = _forward_kv_student(a_full, a_lbl)
                    if h_s is not None and y_val is not None:
                        n_val = min(int(y_val.numel()), int(h_t.shape[0]))
                        step_loss += _chunked_kl_ce_backward(
                            lm_head, h_s[:n_val], h_t[:n_val], y_val[:n_val], kl_weight=0.50, ce_weight=0.50, denom=eff_denom
                        )

        torch.nn.utils.clip_grad_norm_(list(k_params) + list(v_params), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)

    del opt, sched
    gc.collect()
    return k_params, v_params, {
        "steps": steps,
        "num_tokens": num_tokens,
        "lr": lr,
        "final_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
    }


def _eval_kv_suite(
    mod,
    tok,
    worlds,
    gsm_test,
    kv_dir: Path,
    prefix: str,
    n_layers: int,
    kv_tokens: int,
    trained_info: dict[str, Any],
    device: torch.device,
    *,
    router: BGEQueryRouter | None = None,
    router_a2: BGEQueryRouter | None = None,
) -> dict[str, Any]:
    p_a1 = kv_dir / f"{prefix}_a1.safetensors"
    p_a2 = kv_dir / f"{prefix}_a2.safetensors"
    p_b = kv_dir / f"{prefix}_b.safetensors"

    unplug_hits = [
        _grade_world("A1", generate_with_kv_cartridge(mod, tok, None, None, _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device), it)
        for it in worlds["A1"]["qa"]
    ]

    ka1, va1, sl1 = load_kv_cartridge(p_a1, n_layers, device)
    ka2, va2, sl2 = load_kv_cartridge(p_a2, n_layers, device)
    kb, vb, _ = load_kv_cartridge(p_b, n_layers, device)

    r_lats: list[float] = []
    a1_sims: list[float] = []
    b_sims: list[float] = []
    g_sims: list[float] = []
    a1_mount, b_bypass, g_bypass = 0, 0, 0

    def _gen_maybe_routed(prompt: str, query_text: str, k_use, v_use, r_obj: BGEQueryRouter | None, max_new: int = 40, bucket: str = "") -> str:
        nonlocal a1_mount, b_bypass, g_bypass
        if r_obj is None:
            return generate_with_kv_cartridge(mod, tok, k_use, v_use, prompt, device, max_new_tokens=max_new)
        mount, sim, lat = r_obj.should_mount(query_text)
        r_lats.append(lat)
        if bucket == "a1":
            a1_sims.append(sim)
            a1_mount += int(mount)
        elif bucket == "b":
            b_sims.append(sim)
            b_bypass += int(not mount)
        elif bucket == "g":
            g_sims.append(sim)
            g_bypass += int(not mount)
        if mount:
            return generate_with_kv_cartridge(mod, tok, k_use, v_use, prompt, device, max_new_tokens=max_new)
        return generate_with_kv_cartridge(mod, tok, None, None, prompt, device, max_new_tokens=max_new)

    hits_a1_dir, hits_a1_ab, abs_a1 = [], [], 0
    for it in worlds["A1"]["qa"]:
        q = it["question"]
        hits_a1_dir.append(_grade_world("A1", _gen_maybe_routed(_format_prompt(tok, q, system_msg=_SYS_DIRECT), q, ka1, va1, router, bucket="a1"), it))
        pr_ab = _gen_maybe_routed(_format_prompt(tok, f"Context:\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN), q, ka1, va1, router)
        if is_abstention_response(pr_ab):
            abs_a1 += 1
        hits_a1_ab.append(_grade_world("A1", pr_ab, it))
    a1_bd = split_proper_vs_numeric(worlds["A1"]["qa"], hits_a1_dir)

    bleed_b_on_a1 = sum(
        1 for it in worlds["B"]["qa"]
        if not is_abstention_response(_gen_maybe_routed(_format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), it["question"], ka1, va1, router, bucket="b"))
    )
    gsm_kv = sum(
        grade_gsm8k_item(_gen_maybe_routed(_format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), r["question"], ka1, va1, router, max_new=512, bucket="g"), r["answer"])
        for r in gsm_test
    )

    a2_flips, a1_old = 0, 0
    for it in worlds["A1"]["qa"]:
        q = it["question"]
        pred = _gen_maybe_routed(_format_prompt(tok, q, system_msg=_SYS_DIRECT), q, ka2, va2, router_a2)
        if _grade_world("A1", pred, it):
            a1_old += 1
        alt = str(it["alt_answer"])
        if not is_abstention_response(pred) and (alias_exact_match(pred, alt) >= 1.0 or (len(normalize_answer(alt)) >= 2 and normalize_answer(alt) in normalize_answer(pred))):
            a2_flips += 1

    b_ok = sum(1 for it in worlds["B"]["qa"] if _grade_world("B", generate_with_kv_cartridge(mod, tok, kb, vb, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it))

    n_a = max(1, len(worlds["A1"]["qa"]))
    n_b = max(1, len(worlds["B"]["qa"]))
    n_g = max(1, len(gsm_test))
    out: dict[str, Any] = {
        "kv_tokens": kv_tokens,
        "cartridge_size_mb": round(p_a1.stat().st_size / (1024**2), 2),
        "swap_latency_ms": round(0.5 * (sl1 + sl2), 3),
        "train_info": trained_info,
        "unplugged_a1_acc": round(sum(unplug_hits) / n_a, 4),
        "A1_direct_acc": round(sum(hits_a1_dir) / n_a, 4),
        "A1_abstain_sys_acc": round(sum(hits_a1_ab) / n_a, 4),
        "A1_abstain_sys_refusal": round(abs_a1 / n_a, 4),
        "A1_proper_noun_acc": a1_bd["proper_noun_acc"],
        "A1_numeric_acc": a1_bd["numeric_acc"],
        "A1_to_A2_cf_flip_rate": round(a2_flips / n_a, 4),
        "A1_old_leak_after_A2": round(a1_old / n_a, 4),
        "B_mounted_acc": round(b_ok / n_b, 4),
        "cross_domain_bleed_B_on_A1": round(bleed_b_on_a1 / n_b, 4),
        "gsm8k_n30_acc": round(gsm_kv / n_g, 4),
    }
    if router is None:
        kc, vc = compose_kv_cartridges(ka1, va1, kb, vb)
        comp_a1 = sum(1 for it in worlds["A1"]["qa"] if _grade_world("A1", generate_with_kv_cartridge(mod, tok, kc, vc, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it))
        comp_b = sum(1 for it in worlds["B"]["qa"] if _grade_world("B", generate_with_kv_cartridge(mod, tok, kc, vc, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it))
        out["composed_A1_and_B"] = {"A1_acc": round(comp_a1 / n_a, 4), "B_acc": round(comp_b / n_b, 4), "total_kv_tokens": 2 * kv_tokens}
    else:
        out["router"] = {
            "threshold": router.threshold,
            "router_latency_ms": round(sum(r_lats) / max(1, len(r_lats)), 3),
            "in_domain_mount_rate_A1": round(a1_mount / n_a, 4),
            "off_domain_bypass_rate_B": round(b_bypass / n_b, 4),
            "off_domain_bypass_rate_gsm8k": round(g_bypass / n_g, 4),
            "mean_sim_A1": round(sum(a1_sims) / max(1, len(a1_sims)), 4),
            "mean_sim_B": round(sum(b_sims) / max(1, len(b_sims)), 4),
            "mean_sim_gsm8k": round(sum(g_sims) / max(1, len(g_sims)), 4),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cogcore-model", type=str, required=True)
    parser.add_argument("--mono-model", type=str, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-per-world", type=int, default=30)
    parser.add_argument("--kv-tokens", type=int, default=128)
    parser.add_argument("--kv-steps", type=int, default=200)
    parser.add_argument("--router-threshold", type=float, default=0.52)
    parser.add_argument("--skip-modes012", action="store_true")
    parser.add_argument("--max-wall-minutes", type=float, default=45.0)
    parser.add_argument("--stop-before-local", type=str, default="15:45")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()

    worlds = build_three_worlds(data_dir, n_per_world=args.n_per_world)
    gsm_test = [json.loads(ln) for ln in (bake_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:30]
    gsm_train = [json.loads(ln) for ln in (bake_dir / "gsm8k_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:120]
    abstain_qs = [it["question"] for it in worlds["C"]["qa"]] + [
        "What is the serial number of the classified server rack in Room 404?",
        "How many patents were filed by OrbitCore in Q3 2029?",
        "What color is the private key envelope inside vault 9?",
    ]

    specs, enc_bundle = _build_text_cartridges(worlds, out_dir / "dbs", device)
    enc_fn, _ = enc_bundle
    results: dict[str, Any] = {
        "n_per_world": args.n_per_world,
        "cogcore_model": args.cogcore_model,
        "mono_model": args.mono_model,
        "router_threshold": args.router_threshold,
        "models": {"cogcore_v2": {}, "monolithic_base": {}},
    }

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        if not args.skip_modes012:
            for label, mpath in [("cogcore_v2", args.cogcore_model), ("monolithic_base", args.mono_model)]:
                if guard.should_stop():
                    break
                tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                mod = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
                m0 = _eval_unplugged(mod, tok, worlds, device)
                m1 = _eval_text_cartridges(mod, tok, worlds, specs, enc_bundle, bake_dir, device)
                results["models"][label] = {"mode0_unplugged": m0, "mode1_text_cartridge": m1}
                del mod; gc.collect(); torch.cuda.empty_cache()

            if not guard.should_stop():
                tok = AutoTokenizer.from_pretrained(args.cogcore_model, local_files_only=True)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                mod = AutoModelForCausalLM.from_pretrained(args.cogcore_model, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device})
                if hasattr(mod, "enable_input_require_grads"):
                    mod.enable_input_require_grads()
                if hasattr(mod, "gradient_checkpointing_enable"):
                    mod.gradient_checkpointing_enable()
                inject_lora_layers(mod, rank=16, alpha=32.0, target_names=("gate_proj", "up_proj", "down_proj"))
                lora_dir = out_dir / "lora_cartridges"
                lora_dir.mkdir(parents=True, exist_ok=True)

                t2a_1 = _train_mlp_lora_cartridge(mod, tok, worlds["A1"]["qa"], device, steps=90, seed=42)
                p2a_1 = lora_dir / "cart_a1_naive.safetensors"; save_file(_extract_lora_state(mod), str(p2a_1), metadata={"format": "pt"})
                t2a_2 = _train_mlp_lora_cartridge(mod, tok, worlds["A2"]["qa"], device, steps=90, seed=43)
                p2a_2 = lora_dir / "cart_a2_naive.safetensors"; save_file(_extract_lora_state(mod), str(p2a_2), metadata={"format": "pt"})
                if hasattr(mod, "gradient_checkpointing_disable"):
                    mod.gradient_checkpointing_disable()
                mod.eval(); mod.config.use_cache = True
                results["models"]["cogcore_v2"]["mode2a_naive_mlp_lora"] = {**_eval_lora_mode(mod, tok, worlds, gsm_test, p2a_1, p2a_2, device), "train_a1": t2a_1, "train_a2": t2a_2}

                if not guard.should_stop():
                    if hasattr(mod, "gradient_checkpointing_enable"):
                        mod.gradient_checkpointing_enable()
                    t2b_1 = _train_kl_anchored_mlp_lora(mod, tok, worlds["A1"]["qa"], abstain_qs, gsm_train, device, steps=120, seed=52)
                    p2b_1 = lora_dir / "cart_a1_kl_anchored.safetensors"; save_file(_extract_lora_state(mod), str(p2b_1), metadata={"format": "pt"})
                    t2b_2 = _train_kl_anchored_mlp_lora(mod, tok, worlds["A2"]["qa"], abstain_qs, gsm_train, device, steps=120, seed=53)
                    p2b_2 = lora_dir / "cart_a2_kl_anchored.safetensors"; save_file(_extract_lora_state(mod), str(p2b_2), metadata={"format": "pt"})
                    if hasattr(mod, "gradient_checkpointing_disable"):
                        mod.gradient_checkpointing_disable()
                    mod.eval(); mod.config.use_cache = True
                    results["models"]["cogcore_v2"]["mode2b_kl_mlp_lora"] = {**_eval_lora_mode(mod, tok, worlds, gsm_test, p2b_1, p2b_2, device), "train_a1": t2b_1, "train_a2": t2b_2}
                del mod; gc.collect(); torch.cuda.empty_cache()

        # Modes 3A, 3B (Cartridges++ Data-Mixing+KL), and 3C (Mode 3B + BGE Query Router)
        if not guard.should_stop():
            tok = AutoTokenizer.from_pretrained(args.cogcore_model, local_files_only=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mod = AutoModelForCausalLM.from_pretrained(args.cogcore_model, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
            n_layers = int(mod.config.num_hidden_layers)
            kv_dir = out_dir / "kv_cartridges"
            kv_dir.mkdir(parents=True, exist_ok=True)
            ood_b_qs = [it["question"] for it in worlds["B"]["qa"]]

            info_3a: dict[str, Any] = {}
            for wname in ("A1", "A2", "B"):
                if guard.should_stop():
                    break
                corpus, pairs = _build_self_study_pairs(tok, worlds[wname]["qa"], wname, abstain_qs if wname == "B" else ood_b_qs[:10] + abstain_qs[:10])
                kp, vp, info = train_self_study_kv_cartridge(
                    mod, tok, corpus, pairs, num_tokens=args.kv_tokens, steps=max(120, args.kv_steps - 40), device=device, seed=100 + ord(wname[0])
                )
                save_kv_cartridge(kp, vp, kv_dir / f"kv3a_{wname.lower()}.safetensors")
                info_3a[wname] = info
                del kp, vp; gc.collect(); torch.cuda.empty_cache()

            if not guard.should_stop():
                results["models"]["cogcore_v2"]["mode3a_vanilla_kv"] = _eval_kv_suite(
                    mod, tok, worlds, gsm_test, kv_dir, "kv3a", n_layers, args.kv_tokens, info_3a, device
                )

            info_3b: dict[str, Any] = {}
            for wname in ("A1", "A2", "B"):
                if guard.should_stop():
                    break
                corpus, pairs = _build_self_study_pairs(tok, worlds[wname]["qa"], wname, abstain_qs if wname == "B" else ood_b_qs[:10] + abstain_qs[:10])
                ood_pool = abstain_qs if wname == "B" else (ood_b_qs[:15] + abstain_qs[:15])
                kp, vp, info = train_cartridges_pp_kv(
                    mod, tok, corpus, pairs, ood_pool, gsm_train, num_tokens=args.kv_tokens, steps=args.kv_steps, device=device, seed=200 + ord(wname[0])
                )
                save_kv_cartridge(kp, vp, kv_dir / f"kv3b_{wname.lower()}.safetensors")
                info_3b[wname] = info
                del kp, vp; gc.collect(); torch.cuda.empty_cache()

            if not guard.should_stop():
                results["models"]["cogcore_v2"]["mode3b_cartridges_pp_kl"] = _eval_kv_suite(
                    mod, tok, worlds, gsm_test, kv_dir, "kv3b", n_layers, args.kv_tokens, info_3b, device
                )
                router_a1 = BGEQueryRouter(specs["A1"][1], enc_fn, threshold=args.router_threshold)
                router_a2 = BGEQueryRouter(specs["A2"][1], enc_fn, threshold=args.router_threshold)
                results["models"]["cogcore_v2"]["mode3c_cartridges_pp_routed"] = _eval_kv_suite(
                    mod, tok, worlds, gsm_test, kv_dir, "kv3b", n_layers, args.kv_tokens, info_3b, device, router=router_a1, router_a2=router_a2
                )

            del mod; gc.collect(); torch.cuda.empty_cache()

        results["stop_reason"] = guard.stop_reason()

    del enc_bundle; gc.collect(); torch.cuda.empty_cache()
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
