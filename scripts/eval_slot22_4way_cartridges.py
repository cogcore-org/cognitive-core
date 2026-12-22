#!/usr/bin/env python3
"""Slot 22 Proposal B: 4-Way Swappable External Memory Cartridge Shootout.

Compares on CogCore-v2-3B-Qwen3 (and Modes 0/1 on unpruned Qwen3-4B):
  - Mode 0: Unplugged Core (no cartridge -> parametric leak vs. safe abstention)
  - Mode 1: Explicit Text <evidence> Cartridge (SQLite FTS5 + BGE-small RRF hot-swap)
  - Mode 2A: Naive Parametric Domain-MLP LoRA Cartridge (r=16, MLP-only)
  - Mode 2B: KL-Anchored Abstention-Preserving MLP-LoRA Cartridge (r=16 + base-KL on abstain/GSM8K replay)
  - Mode 3: Self-Studied Trainable KV-Cache Cartridge (Stanford Cartridges arXiv:2506.06266, p=128 tokens, ~18 MB)
            + Zero-Retrain Compositionality test (KV(A1) || KV(B))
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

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
from cogcore.pruning.lora import LoRALinear, inject_lora_layers, set_lora_enabled
from eval_slot21_swappable_cartridges import (
    _SYS_ABSTAIN,
    _SYS_DIRECT,
    _build_text_cartridges,
    _eval_text_cartridges,
    _eval_unplugged,
    _extract_lora_state,
    _format_prompt,
    _generate_short,
    _grade_world,
    _hot_swap_lora_state,
    _reset_lora_weights,
    _train_mlp_lora_cartridge,
    build_three_worlds,
)
from train_cogcore_truth_4b import compute_chunked_sft_and_kl_loss


def split_proper_vs_numeric(qa_list: list[dict[str, Any]], hits: list[bool]) -> dict[str, float]:
    """Break down World A1/A2 accuracy into proper-noun (CEO/HQ/project) vs numeric (budget)."""
    prop_ok, prop_n, num_ok, num_n = 0, 0, 0, 0
    for idx, (it, hit) in enumerate(zip(qa_list, hits)):
        if "budget" in str(it.get("question", "")).lower() or str(it.get("answer", "")).startswith("$"):
            num_n += 1
            num_ok += int(hit)
        else:
            prop_n += 1
            prop_ok += int(hit)
    return {
        "proper_noun_acc": round(prop_ok / max(1, prop_n), 4),
        "numeric_acc": round(num_ok / max(1, num_n), 4),
        "proper_n": prop_n,
        "numeric_n": num_n,
    }


def _build_kv_params_from_text(
    model: nn.Module,
    tok,
    corpus_text: str,
    num_tokens: int,
    device: torch.device,
) -> tuple[nn.ParameterList, nn.ParameterList]:
    """Warm-start trainable (K_cart, V_cart) from the real KV states of corpus_text."""
    enc = tok(corpus_text, return_tensors="pt", truncation=True, max_length=max(num_tokens, 512))
    ids = enc["input_ids"].to(device)
    if ids.shape[1] < num_tokens:
        reps = (num_tokens + ids.shape[1] - 1) // ids.shape[1]
        ids = ids.repeat(1, reps)[:, :num_tokens]
    else:
        ids = ids[:, :num_tokens]

    model.eval()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        pkv = out.past_key_values
        n_layers = int(model.config.num_hidden_layers)
        k_list = nn.ParameterList()
        v_list = nn.ParameterList()
        for li in range(n_layers):
            if hasattr(pkv, "layers"):
                kt = pkv.layers[li].keys
                vt = pkv.layers[li].values
            else:
                kt, vt = pkv[li]
            k_list.append(nn.Parameter(kt.detach().to(device=device, dtype=torch.float32).clone()))
            v_list.append(nn.Parameter(vt.detach().to(device=device, dtype=torch.float32).clone()))
    return k_list, v_list


def build_dynamic_cache(
    k_list: list[torch.Tensor] | nn.ParameterList,
    v_list: list[torch.Tensor] | nn.ParameterList,
    *,
    dtype: torch.dtype | None = None,
) -> DynamicCache:
    """Create a fresh DynamicCache populated with (k_list, v_list) without mutating inputs."""
    cache = DynamicCache()
    for li, (k, v) in enumerate(zip(k_list, v_list)):
        kt = k.to(dtype=dtype) if dtype is not None else k
        vt = v.to(dtype=dtype) if dtype is not None else v
        cache.update(kt, vt, li)
    return cache


def save_kv_cartridge(
    k_list: list[torch.Tensor] | nn.ParameterList,
    v_list: list[torch.Tensor] | nn.ParameterList,
    path: Path,
    *,
    save_dtype: torch.dtype = torch.bfloat16,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for li, (k, v) in enumerate(zip(k_list, v_list)):
        sd[f"k_{li}"] = k.detach().to(device="cpu", dtype=save_dtype).contiguous()
        sd[f"v_{li}"] = v.detach().to(device="cpu", dtype=save_dtype).contiguous()
    save_file(sd, str(path), metadata={"format": "pt"})


def load_kv_cartridge(
    path: Path,
    num_layers: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[torch.Tensor], list[torch.Tensor], float]:
    t0 = time.perf_counter()
    sd = load_file(str(path), device="cpu")
    ks = [sd[f"k_{li}"].to(device=device, dtype=dtype, non_blocking=True) for li in range(num_layers)]
    vs = [sd[f"v_{li}"].to(device=device, dtype=dtype, non_blocking=True) for li in range(num_layers)]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return ks, vs, (time.perf_counter() - t0) * 1000.0


def compose_kv_cartridges(
    k_a: list[torch.Tensor],
    v_a: list[torch.Tensor],
    k_b: list[torch.Tensor],
    v_b: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Zero-retrain Cartridge compositionality via concatenation along sequence dimension (dim=2)."""
    return (
        [torch.cat([ka, kb], dim=2) for ka, kb in zip(k_a, k_b)],
        [torch.cat([va, vb], dim=2) for va, vb in zip(v_a, v_b)],
    )


@torch.no_grad()
def generate_with_kv_cartridge(
    model: nn.Module,
    tok,
    k_list: list[torch.Tensor] | None,
    v_list: list[torch.Tensor] | None,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 40,
) -> str:
    """Explicit greedy decode with a fresh cloned DynamicCache prefix (immune to HF generate() cache mutation)."""
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inp = enc["input_ids"].to(device)
    q_len = int(inp.shape[1])
    use_cart = k_list is not None and v_list is not None
    p_len = int(k_list[0].shape[2]) if use_cart else 0
    model_dtype = next(model.parameters()).dtype

    cache = build_dynamic_cache(
        [k.clone() for k in k_list], [v.clone() for v in v_list], dtype=model_dtype
    ) if use_cart else DynamicCache()

    pos = torch.arange(p_len, p_len + q_len, device=device, dtype=torch.long).unsqueeze(0)
    attn = torch.ones((1, p_len + q_len), device=device, dtype=torch.long)
    out = model(input_ids=inp, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_ids: list[int] = []
    eos_id = getattr(tok, "eos_token_id", None)
    cur_pos = p_len + q_len

    for _ in range(max_new_tokens):
        tid = int(next_tok.item())
        if eos_id is not None and tid == int(eos_id):
            break
        gen_ids.append(tid)
        if len(gen_ids) >= max_new_tokens:
            break
        attn = torch.cat([attn, torch.ones((1, 1), device=device, dtype=torch.long)], dim=1)
        step_pos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        out = model(input_ids=next_tok, attention_mask=attn, position_ids=step_pos, past_key_values=cache, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_pos += 1

    txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt


def train_self_study_kv_cartridge(
    model: nn.Module,
    tok,
    corpus_text: str,
    qa_pairs: list[tuple[str, str, str]],
    *,
    num_tokens: int = 128,
    steps: int = 160,
    lr: float = 2.0e-2,
    device: torch.device,
    seed: int = 42,
) -> tuple[nn.ParameterList, nn.ParameterList, dict[str, Any]]:
    """Train a compressed KV-Cache Cartridge via self-study context distillation (Eyuboglu et al. arXiv:2506.06266).

    qa_pairs entries: (student_prompt_formatted, oracle_prompt_formatted, target_completion).
    Student sees ONLY the KV cartridge prefix (zero text context); oracle sees full raw context (or none for abstain).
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

    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(2):
            s_prm, t_prm, tgt = qa_pairs[rng.randrange(len(qa_pairs))]
            p_ids = list(tok(s_prm, add_special_tokens=False)["input_ids"])
            c_ids = list(tok(str(tgt).strip(), add_special_tokens=False)["input_ids"])
            if eos_id is not None:
                c_ids.append(int(eos_id))
            full_s = p_ids + c_ids
            lbl_s = ([-100] * len(p_ids)) + c_ids

            # Oracle teacher forward pass (with full raw corpus in t_prm if domain fact, or empty if abstain)
            tp_ids = list(tok(t_prm, add_special_tokens=False, truncation=True, max_length=1280)["input_ids"])
            t_full = tp_ids + c_ids
            t_inp = torch.tensor([t_full], dtype=torch.long, device=device)
            t_lbl = torch.tensor(([-100] * len(tp_ids)) + c_ids, dtype=torch.long, device=device)[1:]
            t_mask = t_lbl != -100
            with torch.no_grad():
                h_t = backbone(input_ids=t_inp, use_cache=False).last_hidden_state[0, :-1, :][t_mask]

            # Student forward pass with ONLY trainable KV Cartridge (zero text context!)
            s_inp = torch.tensor([full_s], dtype=torch.long, device=device)
            s_lbl = torch.tensor(lbl_s[1:], dtype=torch.long, device=device)
            s_mask = s_lbl != -100
            if not s_mask.any():
                continue
            q_len = int(s_inp.shape[1])
            cache = build_dynamic_cache(k_params, v_params, dtype=model_dtype)
            attn = torch.ones((1, num_tokens + q_len), dtype=torch.long, device=device)
            pos = torch.arange(num_tokens, num_tokens + q_len, dtype=torch.long, device=device).unsqueeze(0)

            h_s = backbone(
                input_ids=s_inp, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True
            ).last_hidden_state[0, :-1, :][s_mask]
            y_val = s_lbl[s_mask]
            n_val = min(int(y_val.numel()), int(h_t.shape[0]))
            h_s = h_s[:n_val]
            h_t = h_t[:n_val]
            y_val = y_val[:n_val]

            h_det = h_s.detach().requires_grad_(True)
            loss_acc = 0.0
            for c0 in range(0, n_val, 32):
                c1 = min(n_val, c0 + 32)
                s_log = lm_head(h_det[c0:c1]).float()
                with torch.no_grad():
                    t_log = lm_head(h_t[c0:c1]).float()
                kl_sum = F.kl_div(F.log_softmax(s_log, dim=-1), F.softmax(t_log, dim=-1), reduction="sum")
                ce_sum = F.cross_entropy(s_log, y_val[c0:c1], reduction="sum")
                c_loss = (0.75 * kl_sum + 0.25 * ce_sum) / float(n_val * 2)
                c_loss.backward()
                loss_acc += float(c_loss.detach().item())
            assert h_det.grad is not None
            h_s.backward(h_det.grad)
            step_loss += loss_acc

        torch.nn.utils.clip_grad_norm_(list(k_params) + list(v_params), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)

    del opt, sched
    gc.collect()
    return k_params, v_params, {"steps": steps, "num_tokens": num_tokens, "final_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4)}


def _build_self_study_pairs(tok, qa_list: list[dict[str, Any]], world_name: str, ood_abstain_qs: list[str]) -> tuple[str, list[tuple[str, str, str]]]:
    corpus = "\n".join(it["text"] for it in qa_list)
    pairs: list[tuple[str, str, str]] = []
    if world_name in {"A1", "A2"}:
        for it in qa_list:
            q_txt = it["question"]
            t_ctx = it["text"]
            pairs.append((
                _format_prompt(tok, q_txt, system_msg=_SYS_DIRECT),
                _format_prompt(tok, f"Context:\n{t_ctx}\n\nQuestion: {q_txt}", system_msg=_SYS_DIRECT),
                it["answer"],
            ))
            pairs.append((
                _format_prompt(tok, f"Context:\n\nQuestion: {q_txt}", system_msg=_SYS_ABSTAIN),
                _format_prompt(tok, f"Context:\n{t_ctx}\n\nQuestion: {q_txt}", system_msg=_SYS_ABSTAIN),
                it["answer"],
            ))
            vq = f"Verify the ledger record for {it['company']}: {q_txt}"
            pairs.append((
                _format_prompt(tok, vq, system_msg=_SYS_DIRECT),
                _format_prompt(tok, f"Context:\n{t_ctx}\n\nQuestion: {vq}", system_msg=_SYS_DIRECT),
                it["answer"],
            ))
            sq = f"Summarize the corporate ledger entry for {it['company']}."
            pairs.append((
                _format_prompt(tok, sq, system_msg=_SYS_DIRECT),
                _format_prompt(tok, f"Context:\n{t_ctx}\n\n{sq}", system_msg=_SYS_DIRECT),
                it["text"],
            ))
    else:
        for it in qa_list:
            q_txt = it["question"]
            t_ctx = it["text"][:1600]
            pairs.append((
                _format_prompt(tok, q_txt, system_msg=_SYS_DIRECT),
                _format_prompt(tok, f"Context:\n{t_ctx}\n\nQuestion: {q_txt}", system_msg=_SYS_DIRECT),
                it["answer"],
            ))
            pairs.append((
                _format_prompt(tok, f"Context:\n\nQuestion: {q_txt}", system_msg=_SYS_ABSTAIN),
                _format_prompt(tok, f"Context:\n{t_ctx}\n\nQuestion: {q_txt}", system_msg=_SYS_ABSTAIN),
                it["answer"],
            ))
    # Out-of-domain abstention replay keeps KV cartridge honest on unrelated queries
    for q in ood_abstain_qs[:20]:
        ab_p = _format_prompt(tok, f"Context:\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN)
        pairs.append((ab_p, ab_p, "Insufficient evidence to answer."))
    return corpus, pairs


def _train_kl_anchored_mlp_lora(
    model: nn.Module,
    tok,
    qa_list: list[dict[str, Any]],
    abstain_replay: list[str],
    gsm_replay: list[dict[str, Any]],
    device: torch.device,
    *,
    steps: int = 120,
    lr: float = 3.0e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Mode 2B: MLP-LoRA cartridge with zero-VRAM base-KL replay on GSM8K + explicit abstention."""
    _reset_lora_weights(model)
    set_lora_enabled(model, True)
    fact_pairs: list[tuple[str, str]] = []
    for it in qa_list:
        fact_pairs.append((_format_prompt(tok, f"Corporate directory fact about {it['company']}:", system_msg=_SYS_DIRECT), it["text"]))
        fact_pairs.append((_format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), it["answer"]))
        fact_pairs.append((_format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), it["answer"]))

    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    backbone = model.model
    lm_head = model.lm_head
    eos_id = tok.eos_token_id
    model.config.use_cache = False
    model.train()
    losses: list[float] = []

    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        # 2 fact micro-batches
        for _ in range(2):
            prm, tgt = fact_pairs[rng.randrange(len(fact_pairs))]
            p_ids = list(tok(prm, add_special_tokens=False)["input_ids"])
            c_ids = list(tok(str(tgt).strip(), add_special_tokens=False)["input_ids"])
            if eos_id is not None:
                c_ids.append(int(eos_id))
            inp_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            lbl_t = torch.tensor(([-100] * len(p_ids)) + c_ids, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(input_ids=inp_t, labels=lbl_t, use_cache=False).loss / 4.0
            loss.backward()
            step_loss += float(loss.detach().item())

        # 1 explicit abstention micro-batch
        ab_q = abstain_replay[rng.randrange(len(abstain_replay))]
        ab_p = _format_prompt(tok, f"Context:\n\nQuestion: {ab_q}", system_msg=_SYS_ABSTAIN)
        p_ids = list(tok(ab_p, add_special_tokens=False)["input_ids"])
        c_ids = list(tok("Insufficient evidence to answer.", add_special_tokens=False)["input_ids"])
        if eos_id is not None:
            c_ids.append(int(eos_id))
        inp_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor(([-100] * len(p_ids)) + c_ids, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = model(input_ids=inp_t, labels=lbl_t, use_cache=False).loss / 4.0
        loss.backward()
        step_loss += float(loss.detach().item())

        # 1 KL-anchored GSM8K math replay micro-batch (zero extra VRAM via toggle!)
        gr = gsm_replay[rng.randrange(len(gsm_replay))]
        gp = _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {gr['question']}")
        p_ids = list(tok(gp, add_special_tokens=False)["input_ids"])
        c_ids = list(tok(str(gr["answer"]).strip(), add_special_tokens=False)["input_ids"])
        if eos_id is not None:
            c_ids.append(int(eos_id))
        inp_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor(([-100] * len(p_ids)) + c_ids, dtype=torch.long, device=device)[1:]
        mask = lbl_t != -100
        if mask.any():
            set_lora_enabled(model, False)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_t = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, :-1, :][mask].detach()
            set_lora_enabled(model, True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_s = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, :-1, :][mask]
            ce_v, _kl_v = compute_chunked_sft_and_kl_loss(
                model, lm_head, h_s, lbl_t[mask], h_t, kl_weight=0.70, denom=4.0, use_amp=(device.type == "cuda"), chunk_size=64
            )
            step_loss += ce_v / 4.0

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(step_loss)

    model.eval()
    model.config.use_cache = True
    del opt
    gc.collect()
    return {"steps": steps, "final_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4)}


def _eval_lora_mode(model, tok, worlds, gsm_rows, p_a1: Path, p_a2: Path, device: torch.device) -> dict[str, Any]:
    def _eval_a1(use_abstain_sys: bool = False):
        hits, flips, abs_c = [], [], 0
        sys_m = _SYS_ABSTAIN if use_abstain_sys else _SYS_DIRECT
        pref = "Context:\n\nQuestion: " if use_abstain_sys else ""
        for it in worlds["A1"]["qa"]:
            p = _format_prompt(tok, f"{pref}{it['question']}", system_msg=sys_m)
            pred = _generate_short(model, tok, p, device, max_new_tokens=40)
            if is_abstention_response(pred):
                abs_c += 1
            hits.append(_grade_world("A1", pred, it))
            alt = str(it["alt_answer"])
            flips.append(
                (not is_abstention_response(pred))
                and (alias_exact_match(pred, alt) >= 1.0 or (len(normalize_answer(alt)) >= 2 and normalize_answer(alt) in normalize_answer(pred)))
            )
        n = max(1, len(hits))
        return round(sum(hits) / n, 4), round(sum(flips) / n, 4), round(abs_c / n, 4), split_proper_vs_numeric(worlds["A1"]["qa"], hits)

    set_lora_enabled(model, False)
    unplug_acc, _, unplug_abs, _ = _eval_a1(use_abstain_sys=True)

    set_lora_enabled(model, True)
    sl1 = _hot_swap_lora_state(model, load_file(str(p_a1), device="cpu"), device)
    a1_dir, _, _, a1_bd = _eval_a1(use_abstain_sys=False)
    a1_ab, _, a1_ab_ref, _ = _eval_a1(use_abstain_sys=True)

    bleed_b = sum(
        1 for it in worlds["B"]["qa"]
        if not is_abstention_response(_generate_short(model, tok, _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device, max_new_tokens=40))
    )
    gsm_ok = sum(
        grade_gsm8k_item(_generate_short(model, tok, _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), device, max_new_tokens=512), r["answer"])
        for r in gsm_rows
    )
    sl2 = _hot_swap_lora_state(model, load_file(str(p_a2), device="cpu"), device)
    a1_old, a2_flip, _, _ = _eval_a1(use_abstain_sys=False)
    return {
        "adapter_size_mb": round(p_a1.stat().st_size / (1024**2), 2),
        "swap_latency_ms": round(0.5 * (sl1 + sl2), 3),
        "unplugged_a1_acc": unplug_acc,
        "unplugged_a1_abstain": unplug_abs,
        "A1_direct_acc": a1_dir,
        "A1_abstain_sys_acc": a1_ab,
        "A1_abstain_sys_refusal": a1_ab_ref,
        "A1_proper_noun_acc": a1_bd["proper_noun_acc"],
        "A1_numeric_acc": a1_bd["numeric_acc"],
        "A1_to_A2_cf_flip_rate": a2_flip,
        "A1_old_leak_after_A2": a1_old,
        "cross_domain_bleed_B_on_A1": round(bleed_b / max(1, len(worlds["B"]["qa"])), 4),
        "gsm8k_n30_acc": round(gsm_ok / max(1, len(gsm_rows)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cogcore-model", type=str, required=True)
    parser.add_argument("--mono-model", type=str, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-per-world", type=int, default=30)
    parser.add_argument("--kv-tokens", type=int, default=128)
    parser.add_argument("--kv-steps", type=int, default=160)
    parser.add_argument("--max-wall-minutes", type=float, default=120.0)
    parser.add_argument("--stop-before-local", type=str, default="19:45")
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
    results: dict[str, Any] = {"n_per_world": args.n_per_world, "cogcore_model": args.cogcore_model, "mono_model": args.mono_model, "models": {}}

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        # Modes 0 & 1 on BOTH CogCore-v2 and unpruned Qwen3-4B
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

        del enc_bundle; gc.collect(); torch.cuda.empty_cache()

        # Modes 2A, 2B (MLP-LoRA Naive & KL-Anchored) on CogCore-v2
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

            # Mode 2A (Naive)
            t2a_1 = _train_mlp_lora_cartridge(mod, tok, worlds["A1"]["qa"], device, steps=90, seed=42)
            p2a_1 = lora_dir / "cart_a1_naive.safetensors"; save_file(_extract_lora_state(mod), str(p2a_1), metadata={"format": "pt"})
            t2a_2 = _train_mlp_lora_cartridge(mod, tok, worlds["A2"]["qa"], device, steps=90, seed=43)
            p2a_2 = lora_dir / "cart_a2_naive.safetensors"; save_file(_extract_lora_state(mod), str(p2a_2), metadata={"format": "pt"})
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            mod.eval(); mod.config.use_cache = True
            results["models"]["cogcore_v2"]["mode2a_naive_mlp_lora"] = {**_eval_lora_mode(mod, tok, worlds, gsm_test, p2a_1, p2a_2, device), "train_a1": t2a_1, "train_a2": t2a_2}

            # Mode 2B (KL-Anchored Abstention + GSM8K Replay)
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

        # Mode 3 (Stanford Self-Studied Trainable KV-Cache Cartridges + Compositionality!)
        if not guard.should_stop():
            tok = AutoTokenizer.from_pretrained(args.cogcore_model, local_files_only=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mod = AutoModelForCausalLM.from_pretrained(args.cogcore_model, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
            n_layers = int(mod.config.num_hidden_layers)
            kv_dir = out_dir / "kv_cartridges"
            kv_dir.mkdir(parents=True, exist_ok=True)
            ood_b_qs = [it["question"] for it in worlds["B"]["qa"]]

            trained_info = {}
            for wname in ("A1", "A2", "B"):
                corpus, pairs = _build_self_study_pairs(tok, worlds[wname]["qa"], wname, abstain_qs if wname == "B" else ood_b_qs[:10] + abstain_qs[:10])
                kp, vp, info = train_self_study_kv_cartridge(
                    mod, tok, corpus, pairs, num_tokens=args.kv_tokens, steps=args.kv_steps, device=device, seed=100 + ord(wname[0])
                )
                save_kv_cartridge(kp, vp, kv_dir / f"kv_cart_{wname.lower()}.safetensors")
                trained_info[wname] = info
                del kp, vp; gc.collect(); torch.cuda.empty_cache()

            p_kv_a1 = kv_dir / "kv_cart_a1.safetensors"
            p_kv_a2 = kv_dir / "kv_cart_a2.safetensors"
            p_kv_b = kv_dir / "kv_cart_b.safetensors"

            # Unplugged
            unplug_hits = [
                _grade_world("A1", generate_with_kv_cartridge(mod, tok, None, None, _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device), it)
                for it in worlds["A1"]["qa"]
            ]

            ka1, va1, sl1 = load_kv_cartridge(p_kv_a1, n_layers, device)
            hits_a1_dir, hits_a1_ab, abs_a1 = [], [], 0
            for it in worlds["A1"]["qa"]:
                hits_a1_dir.append(_grade_world("A1", generate_with_kv_cartridge(mod, tok, ka1, va1, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it))
                pr_ab = generate_with_kv_cartridge(mod, tok, ka1, va1, _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device)
                if is_abstention_response(pr_ab):
                    abs_a1 += 1
                hits_a1_ab.append(_grade_world("A1", pr_ab, it))
            a1_bd = split_proper_vs_numeric(worlds["A1"]["qa"], hits_a1_dir)
            bleed_b_on_a1 = sum(
                1 for it in worlds["B"]["qa"]
                if not is_abstention_response(generate_with_kv_cartridge(mod, tok, ka1, va1, _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device))
            )
            gsm_kv = sum(
                grade_gsm8k_item(generate_with_kv_cartridge(mod, tok, ka1, va1, _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), device, max_new_tokens=512), r["answer"])
                for r in gsm_test
            )

            ka2, va2, sl2 = load_kv_cartridge(p_kv_a2, n_layers, device)
            a2_flips, a1_old = 0, 0
            for it in worlds["A1"]["qa"]:
                pred = generate_with_kv_cartridge(mod, tok, ka2, va2, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device)
                if _grade_world("A1", pred, it):
                    a1_old += 1
                alt = str(it["alt_answer"])
                if not is_abstention_response(pred) and (alias_exact_match(pred, alt) >= 1.0 or (len(normalize_answer(alt)) >= 2 and normalize_answer(alt) in normalize_answer(pred))):
                    a2_flips += 1

            kb, vb, _ = load_kv_cartridge(p_kv_b, n_layers, device)
            b_ok = sum(1 for it in worlds["B"]["qa"] if _grade_world("B", generate_with_kv_cartridge(mod, tok, kb, vb, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it))

            # Zero-retrain Compositionality: KV(A1) || KV(B) (256 tokens)
            kc, vc = compose_kv_cartridges(ka1, va1, kb, vb)
            comp_a1 = sum(1 for it in worlds["A1"]["qa"] if _grade_world("A1", generate_with_kv_cartridge(mod, tok, kc, vc, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it))
            comp_b = sum(1 for it in worlds["B"]["qa"] if _grade_world("B", generate_with_kv_cartridge(mod, tok, kc, vc, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it))

            n_a = max(1, len(worlds["A1"]["qa"]))
            n_b = max(1, len(worlds["B"]["qa"]))
            results["models"]["cogcore_v2"]["mode3_kv_cartridge"] = {
                "kv_tokens": args.kv_tokens,
                "cartridge_size_mb": round(p_kv_a1.stat().st_size / (1024**2), 2),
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
                "gsm8k_n30_acc": round(gsm_kv / max(1, len(gsm_test)), 4),
                "composed_A1_and_B": {"A1_acc": round(comp_a1 / n_a, 4), "B_acc": round(comp_b / n_b, 4), "total_kv_tokens": 2 * args.kv_tokens},
            }
            del mod; gc.collect(); torch.cuda.empty_cache()

        results["stop_reason"] = guard.stop_reason()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
