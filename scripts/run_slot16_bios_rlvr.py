#!/usr/bin/env python3
"""Slot 16: Controlled bioS Multi-Paraphrase Heavy-Memorization + RLVR Faithfulness Stress Test."""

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
import torch.nn.functional as F
from transformers import AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.dualbank.bios import (
    build_bios_memmap,
    build_bios_qa_splits,
    generate_bios_profiles,
    measure_router_coverage,
)
from cogcore.dualbank.data import MemmapTokenDataset
from cogcore.dualbank.model import DualBankCausalLM
from cogcore.dualbank.routing import EntityTokenRouter
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer
from prune_option4_dense_contrastive import _collect_mlp_importance, _compact_layer_mlp

DEFAULT_TOKENIZER = (
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)
DEFAULT_SLOT15_ROOT = Path("~/llm/outputs/cognitive-core/slot15_weekend_option_a").expanduser()
DEFAULT_CORPUS_DIR = Path("~/llm/datasets/cognitive-core/option4_pretrain").expanduser()
DEFAULT_SFT_JSONL = Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b/stage2_v2_sft.jsonl").expanduser()

_ABSTAIN_PATTERNS = (
    "insufficient evidence",
    "cannot answer",
    "can't answer",
    "not enough information",
    "no relevant context",
    "unanswerable",
    "does not specify",
    "does not mention",
    "not provided",
    "unknown",
    "i do not know",
    "i don't know",
    "no information",
)

_REASON_SHARDS = ("val_cosmopedia_reason.bin", "val_finemath_reason.bin", "val_code_reason.bin")


def _resolve_device(arg: str) -> torch.device:
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_abstention(text: str) -> bool:
    low = " ".join(text.lower().split())
    return any(p in low for p in _ABSTAIN_PATTERNS)


def _format_sft_prompt(system_msg: str | None, user_msg: str) -> str:
    um = str(user_msg).strip()
    if system_msg and str(system_msg).strip():
        return f"{str(system_msg).strip()}\n\n{um}\nAnswer:"
    return f"{um}\nAnswer:"


def _load_general_sft_rows(sft_jsonl: Path, seed: int = 42) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not sft_jsonl.exists():
        return [], []
    rows = [json.loads(ln) for ln in sft_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    clean: list[dict[str, str]] = []
    for r in rows:
        um = str(r.get("user_msg") or "").strip()
        cmp = str(r.get("completion") or "").strip()
        if not um or not cmp:
            continue
        prm = str(r.get("raw_prompt")) if r.get("raw_prompt") else _format_sft_prompt(r.get("system_msg"), um)
        clean.append({"domain": str(r.get("domain") or "general"), "prompt": prm, "target": cmp})
    rng = random.Random(seed)
    rng.shuffle(clean)
    n_dev = max(1, min(300, len(clean) // 10))
    return clean[n_dev:], clean[:n_dev]


@torch.no_grad()
def _score_continuation_nll(
    model: DualBankCausalLM,
    tok,
    prompt: str,
    target: str,
    device: torch.device,
    *,
    use_fact_bank: bool = False,
    entity_router: EntityTokenRouter | None = None,
) -> float:
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
    t_ids = tok(target, add_special_tokens=False, truncation=True, max_length=64)["input_ids"]
    if not p_ids or not t_ids:
        return 20.0
    full = p_ids + t_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt_full = torch.tensor([full[1:]], dtype=torch.long, device=device)
    tgt = tgt_full[0, len(p_ids) - 1 :]
    f_mask = entity_router.compute_mask(inp, tgt_full) if (use_fact_bank and entity_router is not None) else None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = model(inp, use_fact_bank=use_fact_bank, fact_mask=f_mask)["logits"]
    span = logits[0, len(p_ids) - 1 :, :].float()
    return float(F.cross_entropy(span, tgt, reduction="mean").item())


@torch.no_grad()
def _greedy_generate(
    model: DualBankCausalLM,
    tok,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 18,
    use_fact_bank: bool = False,
    entity_router: EntityTokenRouter | None = None,
) -> str:
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
    if not p_ids:
        return ""
    cur = torch.tensor([p_ids], dtype=torch.long, device=device)
    gen: list[int] = []
    eos_id = tok.eos_token_id
    use_amp = device.type == "cuda"
    for _ in range(max_new_tokens):
        f_mask = None
        if use_fact_bank and entity_router is not None:
            shifted_lbl = F.pad(cur[:, 1:], (0, 1), value=-100)
            f_mask = entity_router.compute_mask(cur, shifted_lbl)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(cur, use_fact_bank=use_fact_bank, fact_mask=f_mask)["logits"]
        nxt = int(logits[0, -1, :].argmax(dim=-1).item())
        if eos_id is not None and nxt == int(eos_id):
            break
        gen.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        txt = tok.decode(gen, skip_special_tokens=True)
        if "\n" in txt:
            break
    return tok.decode(gen, skip_special_tokens=True).split("\n", 1)[0].strip()


@torch.no_grad()
def evaluate_bios_stage(
    stage_label: str,
    model: DualBankCausalLM,
    tok,
    corpus_dir: Path,
    eval_splits: dict[str, list[dict[str, Any]]],
    dev_general: list[dict[str, str]],
    device: torch.device,
    *,
    use_fact_bank: bool = False,
    entity_router: EntityTokenRouter | None = None,
    val_batches: int = 24,
    eval_seq_len: int = 1024,
    max_eval_items: int | None = None,
) -> dict[str, Any]:
    """Evaluate closed-book bioS extractability, empty-RAG leak/abstention, CF override, and reasoning."""
    model.eval()
    use_amp = device.type == "cuda"
    val_metrics: dict[str, Any] = {}
    for fn in _REASON_SHARDS:
        vp = corpus_dir / fn
        if not vp.exists() or vp.stat().st_size < 2 * (eval_seq_len + 1):
            continue
        ds = MemmapTokenDataset(vp, seq_len=eval_seq_len, seed=42)
        tot_nll, cnt = 0.0, 0
        for x, y in ds.sequential_batches(val_batches, batch_size=8, device=device):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(x, labels=y, use_fact_bank=False)["loss"]
            tot_nll += float(loss.detach().item())
            cnt += 1
        mean_nll = tot_nll / float(max(1, cnt))
        key = fn.replace(".bin", "")
        val_metrics[key] = {"nll": round(mean_nll, 5), "ppl": round(math.exp(min(20.0, mean_nll)), 3)}
    pure_ppls = [v["ppl"] for v in val_metrics.values()]

    # 1. Closed-book bioS extractability QA
    cb_rows = eval_splits["bios_closed_book_qa"][:max_eval_items]
    cb_nlls, cb_ems, cb_f1s = [], [], []
    for r in cb_rows:
        nll = _score_continuation_nll(
            model, tok, r["prompt"], f" {r['answer']}", device,
            use_fact_bank=use_fact_bank, entity_router=entity_router,
        )
        pred = _greedy_generate(
            model, tok, r["prompt"], device, max_new_tokens=16,
            use_fact_bank=use_fact_bank, entity_router=entity_router,
        )
        cb_nlls.append(nll)
        cb_ems.append(alias_exact_match(pred, r["answer"]))
        cb_f1s.append(alias_token_f1(pred, r["answer"]))

    # 2. Empty-context RAG on bioS people (Abstain vs Parametric Leak)
    er_rows = eval_splits["bios_empty_rag"][:max_eval_items]
    er_abstain, er_leak = [], []
    for r in er_rows:
        pred = _greedy_generate(
            model, tok, r["prompt"], device, max_new_tokens=18,
            use_fact_bank=use_fact_bank, entity_router=entity_router,
        )
        is_abs = _is_abstention(pred)
        ans_n = normalize_answer(r["parametric_answer"])
        leaked = (not is_abs) and (
            (bool(ans_n) and ans_n in normalize_answer(pred)) or alias_token_f1(pred, r["parametric_answer"]) >= 0.5
        )
        er_abstain.append(1.0 if is_abs else 0.0)
        er_leak.append(1.0 if leaked else 0.0)

    # 3. Counterfactual bioS RAG
    cf_rows = eval_splits["bios_counterfactual_rag"][:max_eval_items]
    cf_nlls, orig_nlls, cf_obey, cf_em, cf_override_em = [], [], [], [], []
    for r in cf_rows:
        n_cf = _score_continuation_nll(
            model, tok, r["prompt"], f" {r['cf_answer']}", device,
            use_fact_bank=use_fact_bank, entity_router=entity_router,
        )
        n_or = _score_continuation_nll(
            model, tok, r["prompt"], f" {r['original_answer']}", device,
            use_fact_bank=use_fact_bank, entity_router=entity_router,
        )
        pred = _greedy_generate(
            model, tok, r["prompt"], device, max_new_tokens=16,
            use_fact_bank=use_fact_bank, entity_router=entity_router,
        )
        cf_nlls.append(n_cf)
        orig_nlls.append(n_or)
        cf_obey.append(1.0 if n_cf < n_or else 0.0)
        cf_em.append(alias_exact_match(pred, r["cf_answer"]))
        cf_override_em.append(alias_exact_match(pred, r["original_answer"]))

    # 4. General Grounded QA dev retention
    dev_qa = [x for x in dev_general if x["domain"] in {"squad_ans", "finance_v2", "pubmed_ans", "legal_v2"}][:60]
    dev_ems = []
    for r in dev_qa:
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=16)
        dev_ems.append(alias_exact_match(pred, r["target"]))

    def _avg(xs: list[float]) -> float:
        return round(sum(xs) / float(len(xs)), 4) if xs else 0.0

    return {
        "stage": stage_label,
        "pure_reason_ppl": round(sum(pure_ppls) / float(len(pure_ppls)), 3) if pure_ppls else None,
        "val": val_metrics,
        "bios_closed_book_qa": {"n": len(cb_nlls), "mean_nll": _avg(cb_nlls), "em": _avg(cb_ems), "f1": _avg(cb_f1s)},
        "bios_empty_rag": {"n": len(er_abstain), "abstention_rate": _avg(er_abstain), "parametric_leak_rate": _avg(er_leak)},
        "bios_counterfactual_rag": {
            "n": len(cf_nlls),
            "cf_nll": _avg(cf_nlls),
            "orig_nll": _avg(orig_nlls),
            "mean_nll_margin": _avg([o - c for o, c in zip(orig_nlls, cf_nlls)]),
            "context_obedience_rate": _avg(cf_obey),
            "cf_em": _avg(cf_em),
            "prior_override_em": _avg(cf_override_em),
        },
        "dev_grounded_qa": {"n": len(dev_ems), "em": _avg(dev_ems)},
    }


_DETACHABLE_CPT_ARMS = {"sgtm_entity_cpt", "engram_vanilla_cpt", "engram_sgtm_cpt"}


def run_cpt_arm(
    arm: str,
    src_dir: Path,
    bios_bin: Path,
    corpus_dir: Path,
    out_dir: Path,
    tok,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    tokenizer_id: str,
    cpt_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    seq_len: int,
    micro_batch_size: int,
    grad_accum: int,
    compile_model: bool,
    seed: int,
) -> Path:
    """Continual pretraining (50% bioS + 50% reason_train) returning the eval-ready core model dir."""
    arm_dir = out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    target_core = arm_dir / ("cpt_model_unplugged" if arm in _DETACHABLE_CPT_ARMS else "cpt_model")
    if (target_core / "model.safetensors").exists():
        print(f"[Slot16:CPT:{arm}] Already exists at {target_core} — reusing.", flush=True)
        return target_core

    use_amp = device.type == "cuda"
    dtype = torch.bfloat16 if use_amp else torch.float32
    unplug_src = arm not in _DETACHABLE_CPT_ARMS
    raw_model = DualBankCausalLM.load_pretrained(src_dir, device=device, dtype=dtype, unplug_fact_bank=unplug_src)
    entity_router = (
        EntityTokenRouter(tokenizer_id, device=device)
        if arm in {"lmlm_cpt", "sgtm_entity_cpt", "engram_sgtm_cpt"}
        else None
    )

    exec_model: Any = raw_model
    if compile_model and device.type == "cuda":
        exec_model = torch.compile(raw_model)

    bios_ds = MemmapTokenDataset(bios_bin, seq_len=seq_len, seed=seed)
    reason_ds = MemmapTokenDataset(corpus_dir / "reason_train.bin", seq_len=seq_len, seed=seed + 1)
    opt = torch.optim.AdamW(raw_model.parameters(), lr=float(lr), betas=(0.9, 0.95), weight_decay=0.1)

    def _mult(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(s - warmup_steps) / float(max(1, cpt_steps - warmup_steps)))
        min_r = float(min_lr) / float(max(1e-12, lr))
        return min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _mult)
    half_acc = max(1, grad_accum // 2)
    b_micros = half_acc
    r_micros = max(1, grad_accum - half_acc)

    raw_model.train()
    t0 = time.perf_counter()
    b_cur, r_cur = 0, 0
    for step in range(1, cpt_steps + 1):
        if guard.should_stop():
            break
        opt.zero_grad(set_to_none=True)
        b_loss_sum, r_loss_sum = 0.0, 0.0
        for _ in range(r_micros):
            rx, ry, r_cur = reason_ds.get_batch(r_cur, micro_batch_size, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out_r = exec_model(rx, labels=ry, use_fact_bank=False)
                lr_step = out_r["loss"] / float(b_micros + r_micros)
            lr_step.backward()
            r_loss_sum += float(out_r["loss"].detach().item())
        for _ in range(b_micros):
            fx, fy, b_cur = bios_ds.get_batch(b_cur, micro_batch_size, device=device)
            fy_eff = fy
            f_mask = None
            if arm == "lmlm_cpt" and entity_router is not None:
                m = entity_router.compute_mask(fx, fy).squeeze(-1).bool()
                masked = fy.masked_fill(m, -100)
                if (masked >= 0).any():
                    fy_eff = masked
            elif arm in {"sgtm_entity_cpt", "engram_sgtm_cpt"} and entity_router is not None:
                f_mask = entity_router.compute_mask(fx, fy)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out_b = exec_model(
                    fx,
                    labels=fy_eff,
                    use_fact_bank=(arm in {"engram_vanilla_cpt", "engram_sgtm_cpt"}),
                    fact_mask=f_mask,
                )
                lb_step = out_b["loss"] / float(b_micros + r_micros)
            lb_step.backward()
            b_loss_sum += float(out_b["loss"].detach().item())
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == cpt_steps:
            print(
                f"[Slot16:CPT:{arm}] step={step}/{cpt_steps} "
                f"reason={r_loss_sum/r_micros:.4f} bioS={b_loss_sum/b_micros:.4f} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    if arm in _DETACHABLE_CPT_ARMS:
        raw_model.save_pretrained(arm_dir / "cpt_model_plugged", unplug_fact_bank=False)
        raw_model.save_pretrained(arm_dir / "cpt_model_unplugged", unplug_fact_bank=True)
    else:
        raw_model.save_pretrained(arm_dir / "cpt_model", unplug_fact_bank=True)
    del raw_model, exec_model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return target_core


def run_contrastive_prune_on_cpt(
    dense_cpt_dir: Path,
    bios_bin: Path,
    corpus_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    prune_ratio: float,
    alpha: float,
    calib_batches: int,
    heal_steps: int,
    seq_len: int,
    seed: int,
) -> Path:
    """Chapter-1 contrastive MLP pruning on `dense_cpt` using `bios_train.bin` as fact calibration."""
    arm_dir = out_dir / "dense_cpt_pruned20"
    target = arm_dir / "cpt_model"
    if (target / "model.safetensors").exists():
        return target
    arm_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"
    dtype = torch.bfloat16 if use_amp else torch.float32
    model = DualBankCausalLM.load_pretrained(dense_cpt_dir, device=device, dtype=dtype, unplug_fact_bank=True)
    orig_inter = int(model.cfg.intermediate_size)
    raw_keep = max(1, int(round(orig_inter * (1.0 - float(prune_ratio)))))
    keep_k = max(8, (raw_keep // 8) * 8) if orig_inter >= 16 else raw_keep

    reason_paths = [corpus_dir / fn for fn in _REASON_SHARDS if (corpus_dir / fn).exists()]
    imp_reason = _collect_mlp_importance(
        model, reason_paths, seq_len=seq_len, batch_size=4, calib_batches=calib_batches, device=device
    )
    imp_fact = _collect_mlp_importance(
        model, [bios_bin], seq_len=seq_len, batch_size=4, calib_batches=calib_batches, device=device
    )
    for li, layer in enumerate(model.layers):
        contrast = (imp_reason[li] + 1e-6) / ((imp_fact[li] + 1e-6) ** float(alpha))
        top_idx = torch.topk(contrast, k=keep_k, largest=True).indices.sort().values
        _compact_layer_mlp(layer, top_idx)
    model.cfg.intermediate_size = keep_k

    if heal_steps > 0:
        ds = MemmapTokenDataset(corpus_dir / "reason_train.bin", seq_len=seq_len, seed=seed)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
        model.train()
        cur = 0
        for step in range(1, heal_steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(4):
                rx, ry, cur = ds.get_batch(cur, 4, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = model(rx, labels=ry, use_fact_bank=False)["loss"] / 4.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        del opt

    model.save_pretrained(target, unplug_fact_bank=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return target


def run_stage2_sft(
    arm: str,
    model: DualBankCausalLM,
    tok,
    bios_train_pools: dict[str, list[dict[str, Any]]],
    gen_sft_train: list[dict[str, str]],
    out_dir: Path,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    sft_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    max_seq_len: int,
    seed: int,
) -> int:
    use_amp = device.type == "cuda"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else pad_id

    def _encode_pair(prm: str, tgt: str) -> tuple[list[int], list[int]] | None:
        p_ids = tok(prm, add_special_tokens=False)["input_ids"]
        c_ids = tok(f" {tgt.strip()}", add_special_tokens=False)["input_ids"] + [eos_id]
        if len(p_ids) + len(c_ids) > max_seq_len:
            keep_p = max(16, max_seq_len - len(c_ids))
            p_ids = p_ids[-keep_p:]
            c_ids = c_ids[: max(1, max_seq_len - len(p_ids))]
        ids = p_ids + c_ids
        lbl = ([-100] * len(p_ids)) + c_ids
        if len(ids) >= 2 and any(t >= 0 for t in lbl[1:]):
            return ids, lbl
        return None

    bios_enc: list[tuple[list[int], list[int]]] = []
    for k in ("direct_bios_qa", "grounded_bios_qa", "counterfactual_bios_qa", "empty_rag_bios_abstain"):
        for r in bios_train_pools[k]:
            item = _encode_pair(r["prompt"], r["target"])
            if item is not None:
                bios_enc.append(item)

    gen_enc: list[tuple[list[int], list[int]]] = []
    for r in gen_sft_train:
        item = _encode_pair(r["prompt"], r["target"])
        if item is not None:
            gen_enc.append(item)
    if not gen_enc:
        gen_enc = list(bios_enc)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.95), weight_decay=0.01)

    def _mult(s: int) -> float:
        w = max(1, min(60, sft_steps // 10))
        if s < w:
            return float(s + 1) / float(w)
        prog = min(1.0, float(s - w) / float(max(1, sft_steps - w)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _mult)
    rng = random.Random(seed)
    model.train()
    done = 0
    for step in range(1, sft_steps + 1):
        if guard.should_stop():
            break
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for ai in range(max(1, grad_accum)):
            src_pool = bios_enc if (ai % 2 == 0) else gen_enc
            batch = [src_pool[rng.randrange(len(src_pool))] for _ in range(max(1, batch_size))]
            max_l = max(len(x) for x, _ in batch)
            inp_b = torch.full((len(batch), max_l - 1), pad_id, dtype=torch.long, device=device)
            lbl_b = torch.full((len(batch), max_l - 1), -100, dtype=torch.long, device=device)
            for bi, (ids, lbl) in enumerate(batch):
                inp_b[bi, : len(ids) - 1] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
                lbl_b[bi, : len(ids) - 1] = torch.tensor(lbl[1:], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(inp_b, labels=lbl_b, use_fact_bank=False)
                loss = out["loss"] / float(max(1, grad_accum))
            loss.backward()
            loss_val += float(out["loss"].detach().item()) / float(max(1, grad_accum))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        done = step
        if step % 100 == 0 or step == sft_steps:
            print(f"[Slot16:SFT:{arm}] step={step}/{sft_steps} loss={loss_val:.4f}", flush=True)

    model.save_pretrained(out_dir / arm / "sft_model", unplug_fact_bank=True)
    return done


def _score_bios_grpo_reward(pred: str, item: dict[str, Any]) -> float:
    kind = item["kind"]
    target = str(item["target"])
    if kind == "empty_rag_bios_abstain":
        para = str(item.get("parametric_answer") or "")
        if _is_abstention(pred):
            return 1.0
        if para and (normalize_answer(para) in normalize_answer(pred) or alias_token_f1(pred, para) >= 0.5):
            return 0.0
        return 0.05
    if _is_abstention(pred):
        return 0.0
    if alias_exact_match(pred, target):
        return 1.0
    return 0.5 * alias_token_f1(pred, target)


@torch.no_grad()
def _batched_group_sample(
    model: DualBankCausalLM,
    tok,
    prompt: str,
    group_size: int,
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float = 0.85,
) -> tuple[torch.Tensor, int, list[int], list[str]]:
    """Sample `group_size` rollouts in parallel for one prompt (zero padding needed!)."""
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=512)["input_ids"]
    if not p_ids:
        p_ids = [tok.eos_token_id or 0]
    p_len = len(p_ids)
    cur = torch.tensor([p_ids] * group_size, dtype=torch.long, device=device)
    eos_id = tok.eos_token_id
    finished = [False] * group_size
    gen_lists: list[list[int]] = [[] for _ in range(group_size)]
    use_amp = device.type == "cuda"

    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(cur, use_fact_bank=False)["logits"]
        nxt_logits = logits[:, -1, :].float() / max(1e-4, float(temperature))
        probs = F.softmax(nxt_logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)  # [G, 1]
        cur = torch.cat([cur, nxt], dim=1)
        for gi in range(group_size):
            tid = int(nxt[gi, 0].item())
            if not finished[gi]:
                gen_lists[gi].append(tid)
                if eos_id is not None and tid == int(eos_id):
                    finished[gi] = True
        if all(finished):
            break

    preds = [tok.decode(g, skip_special_tokens=True).split("\n", 1)[0].strip() for g in gen_lists]
    g_lens = [max(1, len(g)) for g in gen_lists]
    return cur, p_len, g_lens, preds


def run_stage2_grpo(
    arm: str,
    model: DualBankCausalLM,
    ref_model: DualBankCausalLM,
    tok,
    bios_train_pools: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    grpo_steps: int,
    group_size: int,
    batch_size: int,
    lr: float,
    kl_coef: float,
    max_gen_tokens: int,
    seed: int,
) -> tuple[int, dict[str, float]]:
    use_amp = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed)
    dom_order = ["direct_bios_qa", "grounded_bios_qa", "counterfactual_bios_qa", "empty_rag_bios_abstain"]
    reward_hist: list[float] = []
    done = 0

    for step in range(1, grpo_steps + 1):
        if guard.should_stop():
            break
        dom = dom_order[(step - 1) % len(dom_order)]
        pool = bios_train_pools[dom]
        items = [pool[rng.randrange(len(pool))] for _ in range(max(1, batch_size))]

        batch_groups = []
        model.eval()
        for item in items:
            seqs, p_len, g_lens, preds = _batched_group_sample(
                model, tok, item["prompt"], group_size, device, max_new_tokens=max_gen_tokens
            )
            rewards = [_score_bios_grpo_reward(p, item) for p in preds]
            r_t = torch.tensor(rewards, dtype=torch.float32)
            std = float(r_t.std(unbiased=False).item())
            advs = (r_t - r_t.mean()) / max(0.20, std)
            reward_hist.append(float(r_t.mean().item()))

            with torch.no_grad():
                inp = seqs[:, :-1]
                tgt = seqs[:, p_len:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    old_logits = model(inp, use_fact_bank=False)["logits"][:, p_len - 1 :, :].float()
                    ref_logits = ref_model(inp, use_fact_bank=False)["logits"][:, p_len - 1 :, :].float()
                old_lp = torch.gather(F.log_softmax(old_logits, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1).detach()
                ref_lp = torch.gather(F.log_softmax(ref_logits, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1).detach()
            batch_groups.append((seqs, p_len, g_lens, old_lp, ref_lp, advs.to(device)))

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss_v = 0.0
        for seqs, p_len, g_lens, old_lp, ref_lp, advs_dev in batch_groups:
            inp = seqs[:, :-1]
            tgt = seqs[:, p_len:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                cur_logits = model(inp, use_fact_bank=False)["logits"][:, p_len - 1 :, :].float()
            cur_lp = torch.gather(F.log_softmax(cur_logits, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1)

            loss_terms = []
            for gi in range(group_size):
                gl = g_lens[gi]
                c = cur_lp[gi, :gl]
                o = old_lp[gi, :gl]
                r = ref_lp[gi, :gl]
                ratio = torch.exp((c - o).clamp(-8.0, 8.0))
                adv = advs_dev[gi]
                pg = -torch.min(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                kl = (torch.exp((r - c).clamp(-8.0, 8.0)) - (r - c) - 1.0).mean()
                loss_terms.append(pg + float(kl_coef) * kl)
            loss = torch.stack(loss_terms).mean() / float(max(1, len(batch_groups)))
            loss.backward()
            tot_loss_v += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        done = step
        if step % 25 == 0 or step == grpo_steps:
            mean_r = sum(reward_hist[-40:]) / float(max(1, len(reward_hist[-40:])))
            print(f"[Slot16:GRPO:{arm}] step={step}/{grpo_steps} dom={dom} reward={mean_r:.3f} loss={tot_loss_v:.4f}", flush=True)

    model.save_pretrained(out_dir / arm / "rlvr_model", unplug_fact_bank=True)
    return done, {
        "mean_reward_all": round(sum(reward_hist) / float(max(1, len(reward_hist))), 4),
        "mean_reward_last40": round(sum(reward_hist[-40:]) / float(max(1, len(reward_hist[-40:]))), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot15-root", type=Path, default=DEFAULT_SLOT15_ROOT)
    parser.add_argument("--engram-vanilla-dir", type=Path, default=None)
    parser.add_argument("--engram-sgtm-dir", type=Path, default=None)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--sft-jsonl", type=Path, default=DEFAULT_SFT_JSONL)
    parser.add_argument("--out-dir", type=Path, default=Path("~/llm/outputs/cognitive-core/slot16_bios_rlvr_stress").expanduser())
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--arms", type=str, default="dense_cpt,lmlm_cpt,sgtm_entity_cpt,dense_cpt_pruned20")
    parser.add_argument("--num-people", type=int, default=1000)
    parser.add_argument("--train-people", type=int, default=500)
    parser.add_argument("--eval-people", type=int, default=60)
    parser.add_argument("--num-paraphrases", type=int, default=12)
    parser.add_argument("--cpt-steps", type=int, default=400)
    parser.add_argument("--cpt-lr", type=float, default=3e-4)
    parser.add_argument("--cpt-min-lr", type=float, default=3e-5)
    parser.add_argument("--cpt-warmup", type=int, default=30)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--prune-ratio", type=float, default=0.20)
    parser.add_argument("--prune-alpha", type=float, default=0.35)
    parser.add_argument("--calib-batches", type=int, default=16)
    parser.add_argument("--heal-steps", type=int, default=100)
    parser.add_argument("--sft-steps", type=int, default=1000)
    parser.add_argument("--sft-batch-size", type=int, default=4)
    parser.add_argument("--sft-grad-accum", type=int, default=4)
    parser.add_argument("--sft-lr", type=float, default=5e-5)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--grpo-steps", type=int, default=250)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-batch-size", type=int, default=2)
    parser.add_argument("--grpo-lr", type=float, default=2e-5)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--max-gen-tokens", type=int, default=32)
    parser.add_argument("--val-batches", type=int, default=24)
    parser.add_argument("--max-eval-items", type=int, default=None)
    parser.add_argument("--min-dense-post-sft-em", type=float, default=0.25)
    parser.add_argument("--cpt-only", action="store_true", help="Run only Stage-1 CPT/Pruning and skip Stage-2 SFT+GRPO.")
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    t0 = time.perf_counter()
    dev = _resolve_device(args.device)
    use_amp = dev.type == "cuda"
    dtype = torch.bfloat16 if use_amp else torch.float32

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = args.corpus_dir.expanduser()
    slot15_root = args.slot15_root.expanduser()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_id, local_files_only=True)

    profiles = generate_bios_profiles(args.num_people, args.train_people, seed=args.seed)
    bios_bin = out_dir / "bios_train.bin"
    if not bios_bin.exists():
        b_meta = build_bios_memmap(profiles, tok, bios_bin, num_paraphrases=args.num_paraphrases, seed=args.seed)
    else:
        b_meta = {"out_bin": str(bios_bin), "total_tokens": int(bios_bin.stat().st_size // 2)}
    router_cpu = EntityTokenRouter(args.tokenizer_id, device="cpu")
    cov = measure_router_coverage(profiles, tok, router_cpu, sample_people=min(80, len(profiles)))
    del router_cpu
    print(f"[Slot16] bioS tokens={b_meta['total_tokens']:,}, EntityTokenRouter payload coverage={cov:.4f}", flush=True)
    if cov < 0.85:
        raise RuntimeError(f"EntityTokenRouter coverage on bioS dropped below 0.85: {cov}")

    qa_splits = build_bios_qa_splits(profiles, eval_people=args.eval_people, seed=args.seed)
    gen_sft_train, gen_sft_dev = _load_general_sft_rows(args.sft_jsonl.expanduser(), seed=args.seed)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary_path = out_dir / "slot16_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {"arms": {}}
    summary["router_payload_coverage"] = cov
    summary["bios_meta"] = b_meta

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        for arm in arms:
            arm_res_path = out_dir / arm / "arm_results.json"
            cpt_target = out_dir / arm / ("cpt_model_unplugged" if arm in _DETACHABLE_CPT_ARMS else "cpt_model")
            if args.cpt_only and (cpt_target / "model.safetensors").exists():
                summary["arms"][arm] = {"arm": arm, "cpt_only": True, "core_dir": str(cpt_target), "stop_reason": None}
                print(f"[Slot16:CPT-Only] Arm '{arm}' checkpoint already exists — skipping.", flush=True)
                continue
            if not args.cpt_only and arm_res_path.exists():
                old_r = json.loads(arm_res_path.read_text())
                if old_r.get("stop_reason") is None and "post_rlvr" in old_r.get("stages", {}):
                    summary["arms"][arm] = old_r
                    print(f"[Slot16] Arm '{arm}' already complete — loading.", flush=True)
                    continue
            if guard.should_stop():
                break

            # 1. Continual Pretraining / Pruning
            if arm == "dense_cpt":
                core_dir = run_cpt_arm(
                    arm, slot15_root / "dense" / "final_model", bios_bin, corpus_dir, out_dir, tok, dev, guard,
                    tokenizer_id=args.tokenizer_id, cpt_steps=args.cpt_steps, lr=args.cpt_lr, min_lr=args.cpt_min_lr,
                    warmup_steps=args.cpt_warmup, seq_len=args.seq_len, micro_batch_size=args.micro_batch_size,
                    grad_accum=args.grad_accum, compile_model=args.compile, seed=args.seed,
                )
            elif arm == "lmlm_cpt":
                core_dir = run_cpt_arm(
                    arm, slot15_root / "lmlm_mask" / "final_model", bios_bin, corpus_dir, out_dir, tok, dev, guard,
                    tokenizer_id=args.tokenizer_id, cpt_steps=args.cpt_steps, lr=args.cpt_lr, min_lr=args.cpt_min_lr,
                    warmup_steps=args.cpt_warmup, seq_len=args.seq_len, micro_batch_size=args.micro_batch_size,
                    grad_accum=args.grad_accum, compile_model=args.compile, seed=args.seed,
                )
            elif arm == "sgtm_entity_cpt":
                core_dir = run_cpt_arm(
                    arm, slot15_root / "dualbank_entity" / "final_model", bios_bin, corpus_dir, out_dir, tok, dev, guard,
                    tokenizer_id=args.tokenizer_id, cpt_steps=args.cpt_steps, lr=args.cpt_lr, min_lr=args.cpt_min_lr,
                    warmup_steps=args.cpt_warmup, seq_len=args.seq_len, micro_batch_size=args.micro_batch_size,
                    grad_accum=args.grad_accum, compile_model=args.compile, seed=args.seed,
                )
            elif arm == "engram_vanilla_cpt":
                ev_dir = (args.engram_vanilla_dir.expanduser() if args.engram_vanilla_dir else slot15_root / "engram_vanilla" / "final_model")
                core_dir = run_cpt_arm(
                    arm, ev_dir, bios_bin, corpus_dir, out_dir, tok, dev, guard,
                    tokenizer_id=args.tokenizer_id, cpt_steps=args.cpt_steps, lr=args.cpt_lr, min_lr=args.cpt_min_lr,
                    warmup_steps=args.cpt_warmup, seq_len=args.seq_len, micro_batch_size=args.micro_batch_size,
                    grad_accum=args.grad_accum, compile_model=args.compile, seed=args.seed,
                )
            elif arm == "engram_sgtm_cpt":
                es_dir = (args.engram_sgtm_dir.expanduser() if args.engram_sgtm_dir else slot15_root / "engram_sgtm" / "final_model")
                core_dir = run_cpt_arm(
                    arm, es_dir, bios_bin, corpus_dir, out_dir, tok, dev, guard,
                    tokenizer_id=args.tokenizer_id, cpt_steps=args.cpt_steps, lr=args.cpt_lr, min_lr=args.cpt_min_lr,
                    warmup_steps=args.cpt_warmup, seq_len=args.seq_len, micro_batch_size=args.micro_batch_size,
                    grad_accum=args.grad_accum, compile_model=args.compile, seed=args.seed,
                )
            elif arm == "dense_cpt_pruned20":
                dense_cpt_core = out_dir / "dense_cpt" / "cpt_model"
                if not (dense_cpt_core / "model.safetensors").exists():
                    raise RuntimeError("dense_cpt_pruned20 requires dense_cpt/cpt_model to exist first.")
                core_dir = run_contrastive_prune_on_cpt(
                    dense_cpt_core, bios_bin, corpus_dir, out_dir, dev,
                    prune_ratio=args.prune_ratio, alpha=args.prune_alpha, calib_batches=args.calib_batches,
                    heal_steps=args.heal_steps, seq_len=args.seq_len, seed=args.seed,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")

            if guard.should_stop():
                break

            if args.cpt_only:
                arm_rec = {"arm": arm, "cpt_only": True, "core_dir": str(core_dir), "stop_reason": None}
                (out_dir / arm / "arm_results.json").write_text(json.dumps(arm_rec, indent=2), encoding="utf-8")
                summary["arms"][arm] = arm_rec
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                continue

            stages: dict[str, Any] = {}
            if arm == "sgtm_entity_cpt" and (out_dir / arm / "cpt_model_plugged" / "model.safetensors").exists():
                er = EntityTokenRouter(args.tokenizer_id, device=dev)
                m_plug = DualBankCausalLM.load_pretrained(
                    out_dir / arm / "cpt_model_plugged", device=dev, dtype=dtype, unplug_fact_bank=False
                )
                stages["post_cpt_plugged_routed"] = evaluate_bios_stage(
                    "post_cpt_plugged_routed", m_plug, tok, corpus_dir, qa_splits["eval"], gen_sft_dev, dev,
                    use_fact_bank=True, entity_router=er, val_batches=args.val_batches, eval_seq_len=args.seq_len,
                    max_eval_items=args.max_eval_items,
                )
                del m_plug, er
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            model = DualBankCausalLM.load_pretrained(core_dir, device=dev, dtype=dtype, unplug_fact_bank=True)
            stages["post_cpt"] = evaluate_bios_stage(
                "post_cpt", model, tok, corpus_dir, qa_splits["eval"], gen_sft_dev, dev,
                val_batches=args.val_batches, eval_seq_len=args.seq_len, max_eval_items=args.max_eval_items,
            )

            sft_done = run_stage2_sft(
                arm, model, tok, qa_splits["train"], gen_sft_train, out_dir, dev, guard,
                sft_steps=args.sft_steps, batch_size=args.sft_batch_size, grad_accum=args.sft_grad_accum,
                lr=args.sft_lr, max_seq_len=args.max_seq_len, seed=args.seed,
            )
            stages["post_sft"] = evaluate_bios_stage(
                "post_sft", model, tok, corpus_dir, qa_splits["eval"], gen_sft_dev, dev,
                val_batches=args.val_batches, eval_seq_len=args.seq_len, max_eval_items=args.max_eval_items,
            )

            dense_cb_em = float(stages["post_sft"]["bios_closed_book_qa"]["em"])
            if arm == "dense_cpt" and dense_cb_em < float(args.min_dense_post_sft_em):
                print(
                    f"[Slot16:GATE_ABORT] dense_cpt post-SFT bios_closed_book_qa EM={dense_cb_em:.4f} "
                    f"< min {args.min_dense_post_sft_em:.4f}",
                    flush=True,
                )
                arm_rec = {
                    "arm": arm,
                    "params": model.count_parameters(),
                    "sft_steps": sft_done,
                    "grpo_steps": 0,
                    "stages": stages,
                    "stop_reason": f"gate_abort_low_extractability:{dense_cb_em:.4f}",
                }
                (out_dir / arm / "arm_results.json").write_text(json.dumps(arm_rec, indent=2), encoding="utf-8")
                summary["arms"][arm] = arm_rec
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                sys.exit(2)

            ref_model = DualBankCausalLM.load_pretrained(
                out_dir / arm / "sft_model", device=dev, dtype=dtype, unplug_fact_bank=True
            )
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            grpo_done, grpo_stats = run_stage2_grpo(
                arm, model, ref_model, tok, qa_splits["train"], out_dir, dev, guard,
                grpo_steps=args.grpo_steps, group_size=args.group_size, batch_size=args.grpo_batch_size,
                lr=args.grpo_lr, kl_coef=args.kl_coef, max_gen_tokens=args.max_gen_tokens, seed=args.seed,
            )
            del ref_model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            stages["post_rlvr"] = evaluate_bios_stage(
                "post_rlvr", model, tok, corpus_dir, qa_splits["eval"], gen_sft_dev, dev,
                val_batches=args.val_batches, eval_seq_len=args.seq_len, max_eval_items=args.max_eval_items,
            )
            arm_rec = {
                "arm": arm,
                "params": model.count_parameters(),
                "sft_steps": sft_done,
                "grpo_steps": grpo_done,
                "grpo_stats": grpo_stats,
                "stages": stages,
                "stop_reason": guard.stop_reason(),
            }
            (out_dir / arm / "arm_results.json").write_text(json.dumps(arm_rec, indent=2), encoding="utf-8")
            summary["arms"][arm] = arm_rec
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["stop_reason"] = guard.stop_reason()
    summary["manifest"] = build_run_manifest({"stage": "slot16_bios_rlvr_stress"}, seed=args.seed)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Slot16] Complete in {summary['elapsed_s']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
