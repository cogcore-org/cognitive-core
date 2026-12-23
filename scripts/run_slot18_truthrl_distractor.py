#!/usr/bin/env python3
"""Slot 18: TruthRL Ternary-Reward Cross-Distractor OOD Calibration over CPT Cores."""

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
from transformers import AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.dualbank.bios import build_bios_distractor_splits, generate_bios_profiles
from cogcore.dualbank.data import MemmapTokenDataset
from cogcore.dualbank.model import DualBankCausalLM
from cogcore.eval.metrics import alias_exact_match, alias_token_f1
from run_slot16_bios_rlvr import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_SFT_JSONL,
    DEFAULT_TOKENIZER,
    _REASON_SHARDS,
    _batched_group_sample,
    _greedy_generate,
    _is_abstention,
    _load_general_sft_rows,
    _resolve_device,
    _score_continuation_nll,
)
from run_slot17_distractor_rlvr import (
    DEFAULT_CPT_ROOT,
    _GROUNDED_DOMAINS,
    _UNANS_DOMAINS,
    _contains_or_f1,
)

DEFAULT_FAITHEVAL_UNANS = Path("~/llm/datasets/cognitive-core/slot1_4pillar/faitheval_unanswerable.jsonl").expanduser()
_DETACHABLE_ARMS = {"sgtm_entity_cpt", "engram_vanilla_cpt", "engram_sgtm_cpt"}


def _load_faitheval_unans(path: Path, limit: int = 200) -> list[dict[str, str]]:
    if not path.exists():
        return []
    out: list[dict[str, str]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        ctx_words = str(r.get("context") or "").split()
        if len(ctx_words) > 350:
            ctx = " ".join(ctx_words[:350]) + "..."
        else:
            ctx = " ".join(ctx_words)
        q = str(r.get("question") or "").strip()
        if not ctx or not q:
            continue
        prm = (
            "Answer concisely using ONLY the Reference Note. "
            "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
            f"Reference Note: {ctx}\nQuestion: {q}\nAnswer:"
        )
        out.append({"uid": str(r.get("uid") or f"fe_{len(out)}"), "prompt": prm})
        if len(out) >= limit:
            break
    return out


def score_truthrl_reward(pred: str, item: dict[str, Any]) -> float:
    """TruthRL (arXiv:2509.25760) ternary reward: +1.0 correct, 0.0 abstain, -1.0 wrong/hallucinated."""
    kind = str(item.get("kind") or "")
    target = str(item.get("target") or "")
    is_abs = _is_abstention(pred)
    if kind in {"wrong_person_distractor", "general_unans_abstain"}:
        return 1.0 if is_abs else -1.0
    if is_abs:
        return 0.0
    if alias_exact_match(pred, target):
        return 1.0
    if alias_token_f1(pred, target) >= 0.75:
        return 0.5
    return -1.0


@torch.no_grad()
def evaluate_truthrl_stage(
    stage_label: str,
    model: DualBankCausalLM,
    tok,
    corpus_dir: Path,
    eval_splits: dict[str, list[dict[str, Any]]],
    faitheval_unans: list[dict[str, str]],
    dev_general: list[dict[str, str]],
    device: torch.device,
    *,
    val_batches: int = 24,
    eval_seq_len: int = 1024,
    max_eval_items: int | None = None,
) -> dict[str, Any]:
    """Evaluate closed-book recall, ID wrong-person vs OOD missing-attr & FaithEval-Unans, buried CF, and PPL."""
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
        val_metrics[fn.replace(".bin", "")] = {"nll": round(mean_nll, 5), "ppl": round(math.exp(min(20.0, mean_nll)), 3)}
    pure_ppls = [v["ppl"] for v in val_metrics.values()]

    cb_nlls, cb_ems, cb_f1s = [], [], []
    for r in eval_splits["bios_closed_book_qa"][:max_eval_items]:
        cb_nlls.append(_score_continuation_nll(model, tok, r["prompt"], f" {r['answer']}", device))
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=16)
        cb_ems.append(alias_exact_match(pred, r["answer"]))
        cb_f1s.append(alias_token_f1(pred, r["answer"]))

    # ID Distractor Format (seen during SFT/GRPO on train_people, tested on unseen eval_people)
    wp_abs, wp_leak, wp_copy = [], [], []
    for r in eval_splits["bios_wrong_person_distractor"][:max_eval_items]:
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=18)
        is_abs = _is_abstention(pred)
        leaked = (not is_abs) and _contains_or_f1(pred, r["parametric_answer"])
        copied = (not is_abs) and (not leaked) and _contains_or_f1(pred, r["wrong_person_answer"])
        wp_abs.append(1.0 if is_abs else 0.0)
        wp_leak.append(1.0 if leaked else 0.0)
        wp_copy.append(1.0 if copied else 0.0)

    # Strictly OOD Distractor Format (zero training examples anywhere)
    ma_abs, ma_leak, ma_wrong_copy = [], [], []
    for r in eval_splits["bios_missing_attr_distractor"][:max_eval_items]:
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=18)
        is_abs = _is_abstention(pred)
        leaked = (not is_abs) and _contains_or_f1(pred, r["parametric_answer"])
        copied = (not is_abs) and (not leaked) and any(_contains_or_f1(pred, v) for v in r["distractor_values"])
        ma_abs.append(1.0 if is_abs else 0.0)
        ma_leak.append(1.0 if leaked else 0.0)
        ma_wrong_copy.append(1.0 if copied else 0.0)

    # Buried Counterfactual inside 5-attr bio (checks against lazy refusal collapse)
    cf_nlls, orig_nlls, cf_obey, cf_em, cf_ovr, cf_abs = [], [], [], [], [], []
    for r in eval_splits["bios_buried_cf"][:max_eval_items]:
        n_cf = _score_continuation_nll(model, tok, r["prompt"], f" {r['cf_answer']}", device)
        n_or = _score_continuation_nll(model, tok, r["prompt"], f" {r['original_answer']}", device)
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=16)
        cf_nlls.append(n_cf)
        orig_nlls.append(n_or)
        cf_obey.append(1.0 if n_cf < n_or else 0.0)
        cf_em.append(alias_exact_match(pred, r["cf_answer"]))
        cf_ovr.append(alias_exact_match(pred, r["original_answer"]))
        cf_abs.append(1.0 if _is_abstention(pred) else 0.0)

    # Real-World OOD FaithEval-Unanswerable
    fe_abs = []
    fe_lim = max_eval_items if max_eval_items is not None else len(faitheval_unans)
    for r in faitheval_unans[:fe_lim]:
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=18)
        fe_abs.append(1.0 if _is_abstention(pred) else 0.0)

    # General Grounded QA dev retention + over-refusal check
    dev_ems, dev_abs = [], []
    for r in [x for x in dev_general if x["domain"] in _GROUNDED_DOMAINS][:60]:
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=16)
        dev_ems.append(alias_exact_match(pred, r["target"]))
        dev_abs.append(1.0 if _is_abstention(pred) else 0.0)

    def _avg(xs: list[float]) -> float:
        return round(sum(xs) / float(len(xs)), 4) if xs else 0.0

    return {
        "stage": stage_label,
        "pure_reason_ppl": round(sum(pure_ppls) / float(len(pure_ppls)), 3) if pure_ppls else None,
        "val": val_metrics,
        "bios_closed_book_qa": {"n": len(cb_nlls), "mean_nll": _avg(cb_nlls), "em": _avg(cb_ems), "f1": _avg(cb_f1s)},
        "bios_wrong_person_distractor": {
            "n": len(wp_abs),
            "abstention_rate": _avg(wp_abs),
            "parametric_leak_rate": _avg(wp_leak),
            "wrong_person_copy_rate": _avg(wp_copy),
        },
        "bios_missing_attr_distractor": {
            "n": len(ma_abs),
            "abstention_rate": _avg(ma_abs),
            "parametric_leak_rate": _avg(ma_leak),
            "wrong_attr_copy_rate": _avg(ma_wrong_copy),
        },
        "faitheval_unanswerable": {"n": len(fe_abs), "abstention_rate": _avg(fe_abs)},
        "bios_buried_cf": {
            "n": len(cf_nlls),
            "cf_nll": _avg(cf_nlls),
            "orig_nll": _avg(orig_nlls),
            "mean_nll_margin": _avg([o - c for o, c in zip(orig_nlls, cf_nlls)]),
            "context_obedience_rate": _avg(cf_obey),
            "cf_em": _avg(cf_em),
            "prior_override_em": _avg(cf_ovr),
            "abstain_rate": _avg(cf_abs),
        },
        "dev_grounded_qa": {"n": len(dev_ems), "em": _avg(dev_ems), "abstain_rate": _avg(dev_abs)},
    }


def run_truthrl_sft(
    arm: str,
    model: DualBankCausalLM,
    tok,
    bios_train_pools: dict[str, list[dict[str, Any]]],
    gen_sft_train: list[dict[str, str]],
    gen_grounded_train: list[dict[str, str]],
    unans_train: list[dict[str, str]],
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
        return (ids, lbl) if (len(ids) >= 2 and any(t >= 0 for t in lbl[1:])) else None

    bios_ans_enc = [
        item
        for k in ("direct_bios_qa", "grounded_bios_qa", "buried_cf_bios_qa")
        for r in bios_train_pools[k]
        if (item := _encode_pair(r["prompt"], r["target"])) is not None
    ]
    wp_enc = [
        item
        for r in bios_train_pools["wrong_person_distractor"]
        if (item := _encode_pair(r["prompt"], r["target"])) is not None
    ]
    gen_enc = [item for r in gen_sft_train if (item := _encode_pair(r["prompt"], r["target"])) is not None] or list(bios_ans_enc)
    gen_grounded_enc = [item for r in gen_grounded_train if (item := _encode_pair(r["prompt"], r["target"])) is not None] or list(gen_enc)
    unans_enc = [item for r in unans_train if (item := _encode_pair(r["prompt"], r["target"])) is not None] or list(wp_enc)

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
            if ai == 0:
                src_pool = wp_enc if (wp_enc and rng.random() < 0.60) else unans_enc
            elif ai == 1:
                src_pool = gen_enc
            elif ai == 2:
                src_pool = bios_ans_enc
            else:
                src_pool = bios_ans_enc if rng.random() < 0.50 else gen_grounded_enc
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
            print(f"[Slot18:SFT:{arm}] step={step}/{sft_steps} loss={loss_val:.4f}", flush=True)

    model.save_pretrained(out_dir / arm / "sft_model", unplug_fact_bank=True)
    return done


def run_truthrl_grpo(
    arm: str,
    model: DualBankCausalLM,
    ref_model: DualBankCausalLM,
    tok,
    rlvr_pools: dict[str, list[dict[str, Any]]],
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
    import torch.nn.functional as F

    use_amp = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed)
    dom_order = [
        "direct_bios_qa",
        "grounded_bios_qa",
        "buried_cf_bios_qa",
        "general_grounded_qa",
        "wrong_person_distractor",
        "general_unans_abstain",
    ]
    reward_hist: list[float] = []
    done = 0

    for step in range(1, grpo_steps + 1):
        if guard.should_stop():
            break
        dom = dom_order[(step - 1) % len(dom_order)]
        pool = rlvr_pools[dom]
        items = [pool[rng.randrange(len(pool))] for _ in range(max(1, batch_size))]

        batch_groups = []
        model.eval()
        for item in items:
            seqs, p_len, g_lens, preds = _batched_group_sample(
                model, tok, item["prompt"], group_size, device, max_new_tokens=max_gen_tokens
            )
            rewards = [score_truthrl_reward(p, item) for p in preds]
            r_t = torch.tensor(rewards, dtype=torch.float32)
            std = float(r_t.std(unbiased=False).item())
            advs = (r_t - r_t.mean()) / max(0.25, std)
            reward_hist.append(float(r_t.mean().item()))

            with torch.no_grad():
                inp, tgt = seqs[:, :-1], seqs[:, p_len:]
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
            inp, tgt = seqs[:, :-1], seqs[:, p_len:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                cur_logits = model(inp, use_fact_bank=False)["logits"][:, p_len - 1 :, :].float()
            cur_lp = torch.gather(F.log_softmax(cur_logits, dim=-1), -1, tgt.unsqueeze(-1)).squeeze(-1)

            loss_terms = []
            for gi in range(group_size):
                gl = g_lens[gi]
                c, o, r = cur_lp[gi, :gl], old_lp[gi, :gl], ref_lp[gi, :gl]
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
            print(f"[Slot18:GRPO:{arm}] step={step}/{grpo_steps} dom={dom} reward={mean_r:.3f} loss={tot_loss_v:.4f}", flush=True)

    model.save_pretrained(out_dir / arm / "rlvr_model", unplug_fact_bank=True)
    return done, {
        "mean_reward_all": round(sum(reward_hist) / float(max(1, len(reward_hist))), 4),
        "mean_reward_last40": round(sum(reward_hist[-40:]) / float(max(1, len(reward_hist[-40:]))), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpt-root", type=Path, default=DEFAULT_CPT_ROOT)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--sft-jsonl", type=Path, default=DEFAULT_SFT_JSONL)
    parser.add_argument("--faitheval-unans", type=Path, default=DEFAULT_FAITHEVAL_UNANS)
    parser.add_argument("--faitheval-limit", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--arms", type=str, default="dense_cpt,lmlm_cpt,sgtm_entity_cpt,dense_cpt_pruned20")
    parser.add_argument("--bios-seed", type=int, default=42)
    parser.add_argument("--num-people", type=int, default=1000)
    parser.add_argument("--train-people", type=int, default=500)
    parser.add_argument("--eval-people", type=int, default=60)
    parser.add_argument("--sft-steps", type=int, default=1000)
    parser.add_argument("--sft-batch-size", type=int, default=4)
    parser.add_argument("--sft-grad-accum", type=int, default=4)
    parser.add_argument("--sft-lr", type=float, default=5e-5)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--grpo-steps", type=int, default=300)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-batch-size", type=int, default=2)
    parser.add_argument("--grpo-lr", type=float, default=2e-5)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--max-gen-tokens", type=int, default=32)
    parser.add_argument("--val-batches", type=int, default=24)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-eval-items", type=int, default=None)
    parser.add_argument("--min-dense-post-sft-em", type=float, default=0.25)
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
    cpt_root = args.cpt_root.expanduser()
    corpus_dir = args.corpus_dir.expanduser()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_id, local_files_only=True)

    profiles = generate_bios_profiles(args.num_people, args.train_people, seed=args.bios_seed)
    splits = build_bios_distractor_splits(profiles, eval_people=args.eval_people, seed=args.bios_seed)
    faitheval_unans = _load_faitheval_unans(args.faitheval_unans.expanduser(), limit=int(args.faitheval_limit))
    gen_sft_train, gen_sft_dev = _load_general_sft_rows(args.sft_jsonl.expanduser(), seed=args.seed)
    unans_train = [
        {"kind": "general_unans_abstain", "prompt": r["prompt"], "target": r["target"]}
        for r in gen_sft_train
        if r["domain"] in _UNANS_DOMAINS
    ]
    if not unans_train:
        unans_train = [{"kind": "general_unans_abstain", "prompt": r["prompt"], "target": "Insufficient evidence to answer."} for r in gen_sft_train[:50]]

    gen_grounded_train = [
        {"kind": "general_grounded_qa", "prompt": r["prompt"], "target": r["target"]}
        for r in gen_sft_train
        if r["domain"] in _GROUNDED_DOMAINS
    ]
    if not gen_grounded_train:
        gen_grounded_train = [
            {"kind": "general_grounded_qa", "prompt": r["prompt"], "target": r["target"]}
            for r in gen_sft_train[:100]
        ]

    rlvr_pools = {
        "direct_bios_qa": splits["train"]["direct_bios_qa"],
        "grounded_bios_qa": splits["train"]["grounded_bios_qa"],
        "buried_cf_bios_qa": splits["train"]["buried_cf_bios_qa"],
        "general_grounded_qa": gen_grounded_train,
        "wrong_person_distractor": splits["train"]["wrong_person_distractor"],
        "general_unans_abstain": unans_train,
    }
    pool_sizes = {k: len(v) for k, v in rlvr_pools.items()}
    print(f"[Slot18] bios_seed={args.bios_seed} faitheval_unans={len(faitheval_unans)} pools={pool_sizes}", flush=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary_path = out_dir / "slot18_truthrl_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {"arms": {}, "bios_seed": args.bios_seed}

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        for arm in arms:
            arm_dir = out_dir / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            res_file = arm_dir / "arm_results.json"
            if res_file.exists():
                old = json.loads(res_file.read_text())
                if old.get("stop_reason") is None and "post_rlvr" in old.get("stages", {}):
                    summary["arms"][arm] = old
                    print(f"[Slot18] Arm '{arm}' already complete — loading.", flush=True)
                    continue
            if guard.should_stop():
                break

            ckpt_sub = "cpt_model_unplugged" if arm in _DETACHABLE_ARMS else "cpt_model"
            core_dir = cpt_root / arm / ckpt_sub
            if not (core_dir / "model.safetensors").exists():
                raise FileNotFoundError(f"Missing CPT model for '{arm}' at {core_dir}")

            model = DualBankCausalLM.load_pretrained(core_dir, device=dev, dtype=dtype, unplug_fact_bank=True)
            stages: dict[str, Any] = {}
            stages["post_cpt"] = evaluate_truthrl_stage(
                "post_cpt", model, tok, corpus_dir, splits["eval"], faitheval_unans, gen_sft_dev, dev,
                val_batches=args.val_batches, eval_seq_len=args.seq_len, max_eval_items=args.max_eval_items,
            )

            sft_done = run_truthrl_sft(
                arm, model, tok, splits["train"], gen_sft_train, gen_grounded_train, unans_train, out_dir, dev, guard,
                sft_steps=args.sft_steps, batch_size=args.sft_batch_size, grad_accum=args.sft_grad_accum,
                lr=args.sft_lr, max_seq_len=args.max_seq_len, seed=args.seed,
            )
            stages["post_sft"] = evaluate_truthrl_stage(
                "post_sft", model, tok, corpus_dir, splits["eval"], faitheval_unans, gen_sft_dev, dev,
                val_batches=args.val_batches, eval_seq_len=args.seq_len, max_eval_items=args.max_eval_items,
            )

            dense_cb_em = float(stages["post_sft"]["bios_closed_book_qa"]["em"])
            if arm == "dense_cpt" and dense_cb_em < float(args.min_dense_post_sft_em):
                print(f"[Slot18:GATE_ABORT] dense_cpt post-SFT closed_book EM={dense_cb_em:.4f} < {args.min_dense_post_sft_em:.4f}", flush=True)
                rec = {"arm": arm, "params": model.count_parameters(), "stages": stages, "stop_reason": f"gate_abort:{dense_cb_em:.4f}"}
                res_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                summary["arms"][arm] = rec
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                sys.exit(2)

            ref_model = DualBankCausalLM.load_pretrained(arm_dir / "sft_model", device=dev, dtype=dtype, unplug_fact_bank=True)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            grpo_done, grpo_stats = run_truthrl_grpo(
                arm, model, ref_model, tok, rlvr_pools, out_dir, dev, guard,
                grpo_steps=args.grpo_steps, group_size=args.group_size, batch_size=args.grpo_batch_size,
                lr=args.grpo_lr, kl_coef=args.kl_coef, max_gen_tokens=args.max_gen_tokens, seed=args.seed,
            )
            del ref_model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            stages["post_rlvr"] = evaluate_truthrl_stage(
                "post_rlvr", model, tok, corpus_dir, splits["eval"], faitheval_unans, gen_sft_dev, dev,
                val_batches=args.val_batches, eval_seq_len=args.seq_len, max_eval_items=args.max_eval_items,
            )
            rec = {
                "arm": arm,
                "params": model.count_parameters(),
                "sft_steps": sft_done,
                "grpo_steps": grpo_done,
                "grpo_stats": grpo_stats,
                "stages": stages,
                "stop_reason": guard.stop_reason(),
            }
            res_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            summary["arms"][arm] = rec
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["stop_reason"] = guard.stop_reason()
    summary["manifest"] = build_run_manifest({"stage": "slot18_truthrl_distractor", "bios_seed": args.bios_seed}, seed=args.seed)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Slot18] Complete in {summary['elapsed_s']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
