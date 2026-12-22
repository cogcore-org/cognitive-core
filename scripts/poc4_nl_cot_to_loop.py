#!/usr/bin/env python3
"""Block 3 — PoC 4 (Idea 7): Natural-Language CoT-to-Loop Internalization on GSM8K & 2-Hop QA Synthesis."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from safetensors.torch import load_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.eval.metrics import alias_exact_match, alias_token_f1
from cogcore.memory.protocol import ANSWER_CLOSE, ANSWER_OPEN, EVIDENCE_CLOSE, EVIDENCE_OPEN, build_rag_prompt
from cogcore.pruning.compact import load_pruned_model
from cogcore.pruning.healing import _collate_texts
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


_CALC_TAG_RE = re.compile(r"<<[^>]+>>")


@dataclass(slots=True)
class NLReasoningItem:
    uid: str
    task: str  # "gsm8k" | "twohop_qa"
    prompt: str
    answer: str
    aliases: list[str]
    cot_steps: list[str]


def _normalize_num(val: str) -> str:
    s = val.strip().replace(",", "").replace("$", "").strip()
    if s.endswith("."):
        s = s[:-1]
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def _parse_gsm8k_row(uid: str, q: str, ans_raw: str) -> NLReasoningItem | None:
    if "####" not in ans_raw:
        return None
    body, final_part = ans_raw.rsplit("####", 1)
    ans_norm = _normalize_num(final_part)
    if not ans_norm:
        return None
    raw_lines = [_CALC_TAG_RE.sub("", ln).strip() for ln in body.splitlines() if ln.strip()]
    if not (2 <= len(raw_lines) <= 4):
        return None
    prompt = (
        f"Solve step by step silently and output <answer>number</answer>.\n"
        f"Question: {q.strip()}\n"
        f"Action:"
    )
    return NLReasoningItem(uid=uid, task="gsm8k", prompt=prompt, answer=ans_norm, aliases=[ans_norm], cot_steps=raw_lines)


def _build_datasets(seed: int = 42) -> dict[str, list[NLReasoningItem]]:
    bake_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
    rng = random.Random(seed)

    # 1. GSM8K 2-4 step math
    gsm_tr: list[NLReasoningItem] = []
    for line in (bake_dir / "gsm8k_train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            it = _parse_gsm8k_row(r["uid"], r["question"], r["answer"])
            if it is not None:
                gsm_tr.append(it)
    gsm_te: list[NLReasoningItem] = []
    for line in (bake_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            it = _parse_gsm8k_row(r["uid"], r["question"], r["answer"])
            if it is not None:
                gsm_te.append(it)
    gsm_tr = gsm_tr[:800]
    gsm_te = gsm_te[:150]

    # 2. 2-Hop QA Synthesis: HotpotQA train (n=450) -> unseen 2Wiki val eval (n=150)
    hp_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    hp_rows = list(hp_ds)
    rng.shuffle(hp_rows)
    qa_tr: list[NLReasoningItem] = []
    for idx, row in enumerate(hp_rows):
        supp_titles = list(dict.fromkeys(str(t).strip() for t in row["supporting_facts"]["title"] if str(t).strip()))
        if len(supp_titles) < 2:
            continue
        title_to_text = {}
        for t, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            title_to_text[str(t).strip()] = " ".join(str(s).strip() for s in sents if str(s).strip())
        if not all(t in title_to_text for t in supp_titles[:2]):
            continue
        t1, t2 = supp_titles[0], supp_titles[1]
        ev = (
            f"{EVIDENCE_OPEN}\n"
            f"[1] {t1}: {title_to_text[t1][:320]}\n"
            f"[2] {t2}: {title_to_text[t2][:320]}\n"
            f"{EVIDENCE_CLOSE}"
        )
        ans = str(row["answer"]).strip()
        q = str(row["question"]).strip()
        steps = [
            f"Step 1: From {t1} and {t2}, connect the bridge entity across both passages.",
            f"Step 2: Extract the target answer for the question: {ans}.",
        ]
        qa_tr.append(
            NLReasoningItem(
                uid=f"hp_syn_{idx:04d}",
                task="twohop_qa",
                prompt=f"{build_rag_prompt(q, [ev])}\nAction:",
                answer=ans,
                aliases=[ans],
                cot_steps=steps,
            )
        )
        if len(qa_tr) >= 450:
            break

    w2_passages: dict[str, str] = {}
    for line in (bake_dir / "2wiki_passages.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            w2_passages.setdefault(str(p["title"]).strip(), str(p["text"]).strip())

    qa_te: list[NLReasoningItem] = []
    for line in (bake_dir / "2wiki_val.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        supp = [str(t).strip() for t in r.get("supporting_titles", []) if str(t).strip() in w2_passages]
        if len(supp) < 2:
            continue
        t1, t2 = supp[0], supp[1]
        ev = (
            f"{EVIDENCE_OPEN}\n"
            f"[1] {t1}: {w2_passages[t1][:320]}\n"
            f"[2] {t2}: {w2_passages[t2][:320]}\n"
            f"{EVIDENCE_CLOSE}"
        )
        qa_te.append(
            NLReasoningItem(
                uid=r["uid"],
                task="twohop_qa",
                prompt=f"{build_rag_prompt(r['question'], [ev])}\nAction:",
                answer=str(r["answer"]).strip(),
                aliases=[str(a).strip() for a in (r.get("aliases") or [r["answer"]]) if str(a).strip()],
                cot_steps=[],
            )
        )
        if len(qa_te) >= 150:
            break

    train_all = gsm_tr + qa_tr
    rng.shuffle(train_all)
    return {"train": train_all, "eval_gsm8k": gsm_te, "eval_twohop": qa_te}


def _format_completion(item: NLReasoningItem, mode: str, step: int, rng: random.Random) -> str:
    ans_tag = f" {ANSWER_OPEN}{item.answer}{ANSWER_CLOSE}"
    if mode == "direct":
        return ans_tag
    if mode == "cot":
        steps_str = " ".join(item.cot_steps)
        return f" {steps_str}{ans_tag}"
    # Progressive CoT-to-Loop Internalization curriculum (steps 1..450)
    if step <= 120:
        kept = item.cot_steps[1:] if len(item.cot_steps) > 1 else item.cot_steps
        return f" {' '.join(kept)}{ans_tag}"
    if step <= 240:
        if rng.random() < 0.5 and item.cot_steps:
            return f" {item.cot_steps[-1]}{ans_tag}"
        return ans_tag
    return ans_tag


def _train_variant(
    model: RecurrentDepthCausalLM,
    tokenizer,
    train_items: list[NLReasoningItem],
    *,
    mode: str,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    fixed_loops: int | None,
    device: torch.device,
    guard: ScheduleGuard,
    max_length: int = 384,
) -> dict[str, Any]:
    import bitsandbytes as bnb

    model.to(device)
    model.train()
    adapter_prefs = ("loop_gates", "input_inject", "loop_norm", "loop_step_embed", "halt_norm", "halt_proj")
    base_d, base_nd, ad_d, ad_nd = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_ad = any(name == pr or name.startswith(f"{pr}.") for pr in adapter_prefs)
        nd = name == "loop_gates" or name.endswith(".bias") or "norm" in name or p.ndim < 2
        if is_ad:
            (ad_nd if nd else ad_d).append(p)
        else:
            (base_nd if nd else base_d).append(p)

    groups = [
        {"params": base_d, "lr": lr, "weight_decay": 0.01},
        {"params": base_nd, "lr": lr, "weight_decay": 0.0},
        {"params": ad_d, "lr": lr * 4.0, "weight_decay": 0.01},
        {"params": ad_nd, "lr": lr * 4.0, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    opt = bnb.optim.AdamW8bit(groups, lr=lr, weight_decay=0.01) if device.type == "cuda" else torch.optim.AdamW(groups, lr=lr)

    warmup = 25
    def _lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(1.0, max(0.0, float(s - warmup) / float(max(1, max_steps - warmup))))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    rng = random.Random(77)
    cursor = 0
    n = len(train_items)
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, max_steps + 1):
        if guard.should_stop():
            break
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            chunk = [train_items[(cursor + i) % n] for i in range(batch_size)]
            cursor = (cursor + batch_size) % n
            pairs = [(it.prompt, _format_completion(it, mode, step, rng)) for it in chunk]
            batch, _ = _collate_texts(tokenizer, pairs, 0, batch_size, max_length, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    num_loops=fixed_loops,
                )
                loss = out["loss"] / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach().cpu().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 90 == 0 or step == max_steps:
            d_val = out.get("answer_mean_depth", 1.0)
            print(f"  [{mode}] step {step}/{max_steps} loss={step_loss:.4f} ans_depth={d_val:.2f}", flush=True)

    return {"steps": len(losses), "final_loss": round(losses[-1], 4) if losses else None, "train_sec": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def _eval_split(
    model: RecurrentDepthCausalLM,
    tokenizer,
    items: list[NLReasoningItem],
    device: torch.device,
    *,
    fixed_loops: int | None,
    halt_threshold: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    model.eval()
    em_sum, f1_sum, tok_sum, depth_sum, ms_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    amp = device.type == "cuda"
    for it in items:
        enc = tokenizer(it.prompt, return_tensors="pt", truncation=True, max_length=384).to(device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model.generate_adaptive(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                halt_threshold=halt_threshold,
                fixed_loops=fixed_loops,
                eos_token_id=tokenizer.eos_token_id,
                stop_substrings=("</answer>",),
                tokenizer=tokenizer,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
        act = parse_strict_action(txt)
        pred = act.content if act.kind == "answer" else txt
        if it.task == "gsm8k":
            em = 1.0 if _normalize_num(pred) == it.answer else 0.0
        else:
            em = alias_exact_match(pred, it.answer, it.aliases)
        f1 = alias_token_f1(pred, it.answer, it.aliases)
        em_sum += em
        f1_sum += f1
        tok_sum += float(len(out["generated_ids"]))
        depth_sum += float(out["mean_gen_depth"])
        ms_sum += dt_ms

    n = float(max(1, len(items)))
    mean_d = depth_sum / n
    mean_toks = tok_sum / n
    flops_per_tok = model.estimate_forward_flops_per_token(mean_d)
    return {
        "n": len(items),
        "em": round(em_sum / n, 4),
        "f1": round(f1_sum / n, 4),
        "mean_tokens": round(mean_toks, 2),
        "mean_depth": round(mean_d, 4),
        "ms_per_example": round(ms_sum / n, 2),
        "gen_flops_giga": round((flops_per_tok * mean_toks) / 1e9, 3),
    }


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("~/llm/outputs/cognitive-core/wp1_phase0/pruned_wanda_40").expanduser()
    wp2_weights = Path(
        "~/llm/outputs/cognitive-core/wp2_micro_0.6b_v5/recurrent_adaptive/checkpoints/step_000500/model.safetensors"
    ).expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/poc4_nl_cot").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path("/home/moy/workspaces/projects/cognitive-core/reports/poc4_nl_cot_to_loop.png")

    ds = _build_datasets(seed=42)
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0, gradient_checkpointing=True,
    )
    results: dict[str, Any] = {
        "counts": {"train": len(ds["train"]), "eval_gsm8k": len(ds["eval_gsm8k"]), "eval_twohop": len(ds["eval_twohop"])},
    }

    with ScheduleGuard(stop_before_local="12:30") as guard:
        # 1. dense_direct (T=1)
        print("[PoC4] Training dense_direct...", flush=True)
        b1, tok = load_pruned_model(model_dir, torch_dtype=torch.float32)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m1 = RecurrentDepthCausalLM(b1, rcfg)
        tr1 = _train_variant(m1, tok, ds["train"], mode="direct", max_steps=450, batch_size=2, grad_accum=8, lr=3e-5, fixed_loops=1, device=device, guard=guard)
        results["dense_direct"] = {
            "train": tr1,
            "gsm8k": _eval_split(m1, tok, ds["eval_gsm8k"], device, fixed_loops=1, halt_threshold=0.75, max_new_tokens=20),
            "twohop_qa": _eval_split(m1, tok, ds["eval_twohop"], device, fixed_loops=1, halt_threshold=0.75, max_new_tokens=20),
        }
        del m1, b1
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 2. dense_cot (T=1, full CoT)
        if not guard.should_stop():
            print("[PoC4] Training dense_cot...", flush=True)
            b2, tok2 = load_pruned_model(model_dir, torch_dtype=torch.float32)
            if tok2.pad_token is None:
                tok2.pad_token = tok2.eos_token
            m2 = RecurrentDepthCausalLM(b2, rcfg)
            tr2 = _train_variant(m2, tok2, ds["train"], mode="cot", max_steps=450, batch_size=2, grad_accum=8, lr=3e-5, fixed_loops=1, device=device, guard=guard)
            results["dense_cot"] = {
                "train": tr2,
                "gsm8k": _eval_split(m2, tok2, ds["eval_gsm8k"], device, fixed_loops=1, halt_threshold=0.75, max_new_tokens=128),
                "twohop_qa": _eval_split(m2, tok2, ds["eval_twohop"], device, fixed_loops=1, halt_threshold=0.75, max_new_tokens=96),
            }
            del m2, b2
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 3. recurrent_internalized (T=1..4 adaptive, progressive CoT drop)
        if not guard.should_stop():
            print("[PoC4] Training recurrent_internalized...", flush=True)
            b3, tok3 = load_pruned_model(model_dir, torch_dtype=torch.float32)
            if tok3.pad_token is None:
                tok3.pad_token = tok3.eos_token
            m3 = RecurrentDepthCausalLM(b3, rcfg)
            m3.load_state_dict(load_file(str(wp2_weights), device="cpu"), strict=False)
            tr3 = _train_variant(m3, tok3, ds["train"], mode="internalize", max_steps=450, batch_size=2, grad_accum=8, lr=3e-5, fixed_loops=None, device=device, guard=guard)
            sweep: dict[str, Any] = {}
            for label, fl, tau in [("T=1", 1, 0.75), ("T=2", 2, 0.75), ("T=3", 3, 0.75), ("T=4", 4, 0.75), ("adaptive_tau_0.35", None, 0.35), ("adaptive_tau_0.75", None, 0.75)]:
                sweep[label] = {
                    "gsm8k": _eval_split(m3, tok3, ds["eval_gsm8k"], device, fixed_loops=fl, halt_threshold=tau, max_new_tokens=20),
                    "twohop_qa": _eval_split(m3, tok3, ds["eval_twohop"], device, fixed_loops=fl, halt_threshold=tau, max_new_tokens=20),
                }
            results["recurrent_internalized"] = {"train": tr3, "sweep": sweep}
            del m3, b3
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Verdict computation
    dd = results.get("dense_direct", {})
    dc = results.get("dense_cot", {})
    ri = results.get("recurrent_internalized", {}).get("sweep", {})
    ri_best = ri.get("adaptive_tau_0.75", ri.get("T=4", {}))
    gain_gsm = ri_best.get("gsm8k", {}).get("em", 0.0) - dd.get("gsm8k", {}).get("em", 0.0)
    gain_qa = ri_best.get("twohop_qa", {}).get("em", 0.0) - dd.get("twohop_qa", {}).get("em", 0.0)
    t4_gsm = ri.get("T=4", {}).get("gsm8k", {}).get("em", 0.0)
    t1_gsm = ri.get("T=1", {}).get("gsm8k", {}).get("em", 0.0)
    t4_qa = ri.get("T=4", {}).get("twohop_qa", {}).get("em", 0.0)
    t1_qa = ri.get("T=1", {}).get("twohop_qa", {}).get("em", 0.0)
    flops_cot = max(1e-6, dc.get("gsm8k", {}).get("gen_flops_giga", 1.0))
    flops_rec = max(1e-6, ri_best.get("gsm8k", {}).get("gen_flops_giga", 1.0))
    flops_ratio = round(flops_cot / flops_rec, 2)

    passed = (max(gain_gsm, gain_qa) >= 0.10 or 0.5 * (gain_gsm + gain_qa) >= 0.10) and ((t4_gsm > t1_gsm) or (t4_qa > t1_qa)) and flops_ratio >= 2.0
    results["verdict"] = "KEEP" if passed else "KILL"
    results["summary_deltas"] = {
        "gsm8k_gain_vs_direct": round(gain_gsm, 4),
        "twohop_gain_vs_direct": round(gain_qa, 4),
        "gsm8k_slope_T1_to_T4": round(t4_gsm - t1_gsm, 4),
        "twohop_slope_T1_to_T4": round(t4_qa - t1_qa, 4),
        "gsm8k_cot_vs_rec_flops_reduction": flops_ratio,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Diagnostic Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bars = ["Direct\n(T=1)", "Rec-Int\n(tau=0.75)", "Dense CoT\n(T=1, verbose)"]
    gsm_v = [dd.get("gsm8k", {}).get("em", 0.0), ri_best.get("gsm8k", {}).get("em", 0.0), dc.get("gsm8k", {}).get("em", 0.0)]
    qa_v = [dd.get("twohop_qa", {}).get("em", 0.0), ri_best.get("twohop_qa", {}).get("em", 0.0), dc.get("twohop_qa", {}).get("em", 0.0)]
    bx = np.arange(len(bars))
    ax1.bar(bx - 0.18, gsm_v, 0.35, label="GSM8K (2-4 steps)")
    ax1.bar(bx + 0.18, qa_v, 0.35, label="Unseen 2Wiki 2-Hop QA")
    ax1.set_xticks(bx)
    ax1.set_xticklabels(bars, fontsize=9)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Exact Match")
    ax1.set_title(f"PoC 4: NL CoT-to-Loop ({results['verdict']}, {flops_ratio}x fewer FLOPs)")
    ax1.legend(fontsize=8)

    ts = ["T=1", "T=2", "T=3", "T=4"]
    ax2.plot([1, 2, 3, 4], [ri.get(t, {}).get("gsm8k", {}).get("em", 0.0) for t in ts], marker="o", label="GSM8K EM")
    ax2.plot([1, 2, 3, 4], [ri.get(t, {}).get("twohop_qa", {}).get("em", 0.0) for t in ts], marker="s", label="2Wiki QA EM")
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlabel("Loop Depth T")
    ax2.set_ylabel("Exact Match")
    ax2.set_title("Recurrent Depth Curve (Zero CoT Tokens at Test)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(json.dumps({"verdict": results["verdict"], "summary_deltas": results["summary_deltas"]}, indent=2))


if __name__ == "__main__":
    main()
