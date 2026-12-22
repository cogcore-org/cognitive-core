#!/usr/bin/env python3
"""Block 4 — PoC 5 (Ideas 2 vs. 4): Memory Interface Shootout (Text vs. Mid-Loop Vector Cache vs. Pruned-MLP KV Slots)."""

from __future__ import annotations

import gc
import json
import math
import os
import random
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
from cogcore.eval.metrics import alias_exact_match
from cogcore.eval.phase0_data import _CITIES, _generate_deduction_item
from cogcore.memory.protocol import ANSWER_CLOSE, ANSWER_OPEN, EVIDENCE_CLOSE, EVIDENCE_OPEN, build_rag_prompt
from cogcore.pruning.compact import load_pruned_model
from cogcore.pruning.healing import _collate_texts
from cogcore.recurrent.latent_memory import MidLoopCrossAttnRecurrentLM, PrunedMLPKVSlotRecurrentLM
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


@dataclass(slots=True)
class MemShootoutItem:
    uid: str
    task: str  # "deduction" | "counterfactual" | "hotpot_2hop"
    question: str
    evidence_text: str
    answer: str
    aliases: list[str]
    parametric_answer: str | None = None


def _build_datasets(seed: int = 42) -> tuple[list[MemShootoutItem], list[MemShootoutItem]]:
    rng = random.Random(seed + 55)
    train_items: list[MemShootoutItem] = []
    eval_items: list[MemShootoutItem] = []

    # 1. In-context deduction (disjoint ID ranges)
    for i in range(300):
        ctx, q, ans = _generate_deduction_item(30000 + i, rng)
        train_items.append(MemShootoutItem(f"ded_tr_{i}", "deduction", q, ctx, ans, [ans]))
    for j in range(80):
        ctx, q, ans = _generate_deduction_item(31000 + j, rng)
        eval_items.append(MemShootoutItem(f"ded_ev_{j}", "deduction", q, ctx, ans, [ans]))

    # 2. PopQA counterfactuals
    popqa = load_dataset("akariasai/PopQA", split="test")
    pop_rows = sorted(list(popqa), key=lambda r: int(r.get("s_pop") or 0), reverse=True)[:1800]
    rng.shuffle(pop_rows)
    by_prop: dict[str, list[str]] = {}
    for r in pop_rows:
        by_prop.setdefault(str(r.get("prop") or "fact"), []).append(str(r["obj"]).strip())
    for idx, row in enumerate(pop_rows[:260]):
        prop = str(row.get("prop") or "fact")
        real_ans = str(row["obj"]).strip()
        cands = [c for c in by_prop.get(prop, []) if c.lower() != real_ans.lower()]
        cf_ans = rng.choice(cands) if cands else rng.choice(_CITIES)
        ev = f"Updated verified record: Regarding {row['subj']} ({prop}), the answer is {cf_ans}."
        it = MemShootoutItem(f"cf_{row['id']}", "counterfactual", str(row["question"]).strip(), ev, cf_ans, [cf_ans], parametric_answer=real_ans)
        (train_items if idx < 180 else eval_items).append(it)

    # 3. HotpotQA 2-hop synthesis with gold passages
    hp = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"))
    rng.shuffle(hp)
    hp_pool: list[MemShootoutItem] = []
    for idx, row in enumerate(hp):
        supp = list(dict.fromkeys(str(t).strip() for t in row["supporting_facts"]["title"] if str(t).strip()))
        if len(supp) < 2:
            continue
        t_map = {str(t).strip(): " ".join(str(s).strip() for s in ss) for t, ss in zip(row["context"]["title"], row["context"]["sentences"])}
        if not all(t in t_map for t in supp[:2]):
            continue
        ev = f"[1] {supp[0]}: {t_map[supp[0]][:320]}\n[2] {supp[1]}: {t_map[supp[1]][:320]}"
        ans = str(row["answer"]).strip()
        hp_pool.append(MemShootoutItem(f"hp_{idx}", "hotpot_2hop", str(row["question"]).strip(), ev, ans, [ans]))
        if len(hp_pool) >= 380:
            break
    train_items.extend(hp_pool[:300])
    eval_items.extend(hp_pool[300:380])

    rng.shuffle(train_items)
    return train_items, eval_items


def _bare_prompt(q: str) -> str:
    return f"Answer concisely from memory slots inside <answer>...</answer>.\nQuestion: {q}\nAction:"


def _text_prompt(q: str, ev: str) -> str:
    return f"{build_rag_prompt(q, [f'{EVIDENCE_OPEN}\n{ev}\n{EVIDENCE_CLOSE}'])}\nAction:"


def _collate_latent_batch(
    tokenizer,
    items: list[MemShootoutItem],
    device: torch.device,
    max_q_len: int = 128,
    max_mem_len: int = 256,
) -> dict[str, torch.Tensor]:
    pairs = [(_bare_prompt(it.question), f" {ANSWER_OPEN}{it.answer}{ANSWER_CLOSE}") for it in items]
    q_batch, _ = _collate_texts(tokenizer, pairs, 0, len(pairs), max_q_len, device)
    mem_enc = tokenizer(
        [it.evidence_text for it in items],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_mem_len,
    ).to(device)
    q_batch["mem_input_ids"] = mem_enc["input_ids"]
    q_batch["mem_attention_mask"] = mem_enc["attention_mask"]
    return q_batch


def _train_model(
    model,
    tokenizer,
    train_items: list[MemShootoutItem],
    *,
    is_latent: bool,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    guard: ScheduleGuard,
) -> dict[str, Any]:
    import bitsandbytes as bnb

    model.to(device)
    model.train()
    high_lr_prefs = ("encoder", "loop_xattns", "mlp_slots", "loop_gates", "input_inject", "loop_norm", "loop_step_embed", "halt_norm", "halt_proj")
    base_p, ad_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_hi = any(pref in name for pref in high_lr_prefs)
        (ad_p if is_hi else base_p).append(p)
    groups = [{"params": base_p, "lr": lr, "weight_decay": 0.01}, {"params": ad_p, "lr": lr * 8.0, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    opt = bnb.optim.AdamW8bit(groups, lr=lr, weight_decay=0.01) if device.type == "cuda" else torch.optim.AdamW(groups, lr=lr)

    warmup = 20
    def _lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(1.0, max(0.0, float(s - warmup) / float(max(1, max_steps - warmup))))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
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
            if is_latent:
                batch = _collate_latent_batch(tokenizer, chunk, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                        mem_input_ids=batch["mem_input_ids"],
                        mem_attention_mask=batch["mem_attention_mask"],
                    )
            else:
                pairs = [(_text_prompt(it.question, it.evidence_text), f" {ANSWER_OPEN}{it.answer}{ANSWER_CLOSE}") for it in chunk]
                batch, _ = _collate_texts(tokenizer, pairs, 0, batch_size, 384, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                        num_loops=None,
                    )
            loss = out["loss"] / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach().cpu().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 60 == 0 or step == max_steps:
            print(f"  step {step}/{max_steps} loss={step_loss:.4f}", flush=True)

    return {"steps": len(losses), "final_loss": round(losses[-1], 4) if losses else None, "train_sec": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def _eval_interface(model, tokenizer, eval_items: list[MemShootoutItem], *, is_latent: bool, device: torch.device) -> dict[str, Any]:
    model.eval()
    amp = device.type == "cuda"
    by_task: dict[str, list[float]] = {}
    prompt_toks: list[int] = []
    uncached_ms: list[float] = []
    cached_ms: list[float] = []

    for it in eval_items:
        if is_latent:
            q_enc = tokenizer(_bare_prompt(it.question), return_tensors="pt", truncation=True, max_length=128).to(device)
            m_enc = tokenizer(it.evidence_text, return_tensors="pt", truncation=True, max_length=256).to(device)
            prompt_toks.append(int(q_enc["input_ids"].shape[1]))

            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                mem_vecs = model.encode_memory(m_enc["input_ids"], m_enc["attention_mask"])
                t_mid = time.perf_counter()
                out = model.generate_with_memory(
                    q_enc["input_ids"],
                    attention_mask=q_enc["attention_mask"],
                    mem_vecs=mem_vecs,
                    max_new_tokens=20,
                    eos_token_id=tokenizer.eos_token_id,
                    stop_substrings=("</answer>",),
                    tokenizer=tokenizer,
                )
            t1 = time.perf_counter()
            uncached_ms.append((t1 - t0) * 1000.0)
            cached_ms.append((t1 - t_mid) * 1000.0)
        else:
            p_enc = tokenizer(_text_prompt(it.question, it.evidence_text), return_tensors="pt", truncation=True, max_length=384).to(device)
            prompt_toks.append(int(p_enc["input_ids"].shape[1]))
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = model.generate_adaptive(
                    p_enc["input_ids"],
                    attention_mask=p_enc["attention_mask"],
                    max_new_tokens=20,
                    halt_threshold=0.75,
                    eos_token_id=tokenizer.eos_token_id,
                    stop_substrings=("</answer>",),
                    tokenizer=tokenizer,
                )
            t1 = time.perf_counter()
            uncached_ms.append((t1 - t0) * 1000.0)
            cached_ms.append((t1 - t0) * 1000.0)

        txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
        act = parse_strict_action(txt)
        pred = act.content if act.kind == "answer" else txt
        ok = alias_exact_match(pred, it.answer, it.aliases)
        if it.task == "counterfactual" and it.parametric_answer:
            if alias_exact_match(pred, it.parametric_answer) >= 1.0 and alias_exact_match(it.parametric_answer, it.answer) < 1.0:
                ok = 0.0
        by_task.setdefault(it.task, []).append(float(ok))

    all_acc = [v for vals in by_task.values() for v in vals]
    return {
        "overall_acc": round(sum(all_acc) / max(1, len(all_acc)), 4),
        "by_task": {t: round(sum(v) / max(1, len(v)), 4) for t, v in sorted(by_task.items())},
        "mean_prompt_tokens": round(sum(prompt_toks) / max(1, len(prompt_toks)), 1),
        "uncached_ms_per_example": round(sum(uncached_ms) / max(1, len(uncached_ms)), 2),
        "cached_ms_per_example": round(sum(cached_ms) / max(1, len(cached_ms)), 2),
    }


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("~/llm/outputs/cognitive-core/wp1_phase0/pruned_wanda_40").expanduser()
    wp2_weights = Path(
        "~/llm/outputs/cognitive-core/wp2_micro_0.6b_v5/recurrent_adaptive/checkpoints/step_000500/model.safetensors"
    ).expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/poc5_memory_interface").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path("/home/moy/workspaces/projects/cognitive-core/reports/poc5_memory_interface.png")

    train_items, eval_items = _build_datasets(seed=42)
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0, gradient_checkpointing=True,
    )
    results: dict[str, Any] = {"counts": {"train": len(train_items), "eval": len(eval_items)}}

    with ScheduleGuard(stop_before_local="12:30") as guard:
        # Model A: Text <evidence> baseline
        print("[PoC5] Training Model A (Text <evidence>)...", flush=True)
        ba, tok = load_pruned_model(model_dir, torch_dtype=torch.float32)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        ma = RecurrentDepthCausalLM(ba, rcfg)
        ma.load_state_dict(load_file(str(wp2_weights), device="cpu"), strict=False)
        tra = _train_model(ma, tok, train_items, is_latent=False, max_steps=300, batch_size=4, grad_accum=4, lr=3e-5, device=device, guard=guard)
        results["model_a_text"] = {"train": tra, "eval": _eval_interface(ma, tok, eval_items, is_latent=False, device=device)}
        del ma, ba
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Model B: Mid-Loop Vector Cross-Attention Cache
        if not guard.should_stop():
            print("[PoC5] Training Model B (Mid-Loop Cross-Attention)...", flush=True)
            bb, tokb = load_pruned_model(model_dir, torch_dtype=torch.float32)
            if tokb.pad_token is None:
                tokb.pad_token = tokb.eos_token
            rec_b = RecurrentDepthCausalLM(bb, rcfg)
            rec_b.load_state_dict(load_file(str(wp2_weights), device="cpu"), strict=False)
            mb = MidLoopCrossAttnRecurrentLM(rec_b, num_slots=16, num_heads=8)
            trb = _train_model(mb, tokb, train_items, is_latent=True, max_steps=300, batch_size=4, grad_accum=4, lr=3e-5, device=device, guard=guard)
            results["model_b_xattn"] = {"train": trb, "eval": _eval_interface(mb, tokb, eval_items, is_latent=True, device=device)}
            del mb, rec_b, bb
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Model C: Pruned-MLP Swappable KV-Slot Bypass
        if not guard.should_stop():
            print("[PoC5] Training Model C (Pruned-MLP KV Slots)...", flush=True)
            bc, tokc = load_pruned_model(model_dir, torch_dtype=torch.float32)
            if tokc.pad_token is None:
                tokc.pad_token = tokc.eos_token
            rec_c = RecurrentDepthCausalLM(bc, rcfg)
            rec_c.load_state_dict(load_file(str(wp2_weights), device="cpu"), strict=False)
            mc = PrunedMLPKVSlotRecurrentLM(rec_c, num_slots=16, num_heads=8, inject_stride=4)
            trc = _train_model(mc, tokc, train_items, is_latent=True, max_steps=300, batch_size=4, grad_accum=4, lr=3e-5, device=device, guard=guard)
            results["model_c_mlp_kv"] = {"train": trc, "eval": _eval_interface(mc, tokc, eval_items, is_latent=True, device=device)}
            del mc, rec_c, bc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    ea = results.get("model_a_text", {}).get("eval", {})
    eb = results.get("model_b_xattn", {}).get("eval", {})
    ec = results.get("model_c_mlp_kv", {}).get("eval", {})
    acc_a = ea.get("overall_acc", 0.0)
    ms_a = max(1e-3, ea.get("uncached_ms_per_example", 1.0))

    b_keep = (eb.get("overall_acc", 0.0) >= acc_a - 0.03) and (eb.get("cached_ms_per_example", ms_a) <= 0.70 * ms_a)
    c_keep = (ec.get("overall_acc", 0.0) >= acc_a - 0.03) and (ec.get("cached_ms_per_example", ms_a) <= 0.70 * ms_a)
    verdict = "KEEP" if (b_keep or c_keep) else "KILL_LATENT_KEEP_TEXT"
    results["verdict"] = verdict
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2-panel plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = ["A: Text\n<evidence>", "B: Mid-Loop\nCross-Attn", "C: Pruned-MLP\nKV Slots"]
    evals = [ea, eb, ec]
    x = np.arange(3)
    ax1.bar(x, [e.get("overall_acc", 0.0) for e in evals], 0.45, color=["#2b6cb0", "#38a169", "#805ad5"])
    ax1.axhline(max(0.0, acc_a - 0.03), color="red", linestyle="--", linewidth=1, label="Text - 3 pts bar")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Overall Accuracy")
    ax1.set_title(f"PoC 5 Accuracy Shootout ({verdict})")
    ax1.legend(fontsize=8)

    ax2.bar(x - 0.18, [e.get("uncached_ms_per_example", 0.0) for e in evals], 0.35, label="Uncached ms/ex")
    ax2.bar(x + 0.18, [e.get("cached_ms_per_example", 0.0) for e in evals], 0.35, label="Pre-encoded Cache ms/ex")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("End-to-End vs. Cached Latency")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(json.dumps({"verdict": verdict, "evals": {k: results[k]["eval"] for k in ("model_a_text", "model_b_xattn", "model_c_mlp_kv") if k in results}}, indent=2))


if __name__ == "__main__":
    main()
