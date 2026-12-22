#!/usr/bin/env python3
"""Block 2 — PoC 3 (Ideas 1 + 3): Dual Epistemic-vs-Compute Routing + Tri-World Causal Reliance (0.6B)."""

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
import torch.nn as nn
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.envs.unified_env import _make_directed_graph_walk, _make_fsm_walk_rl
from cogcore.eval.metrics import alias_exact_match
from cogcore.memory.protocol import (
    ABSTAIN_TAG,
    ANSWER_CLOSE,
    ANSWER_OPEN,
    EVIDENCE_CLOSE,
    EVIDENCE_OPEN,
    SEARCH_CLOSE,
    SEARCH_OPEN,
    build_rag_prompt,
)
from cogcore.pruning.compact import load_pruned_model
from cogcore.pruning.healing import _collate_texts
from cogcore.recurrent.dual_routing import DualRoutingRecurrentLM
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite


@dataclass(slots=True)
class TriWorldEntity:
    uid: str
    question: str
    a_true: str
    aliases_true: list[str]
    a_cf: str
    search_query: str
    distractor_text: str


@dataclass(slots=True)
class DualSample:
    prompt: str
    completion: str
    loop_completions: tuple[str, ...]
    epistemic_label: int  # 0: grounded_answer, 1: need_search, 2: abstain


def _parse_aliases(raw: Any, fallback: str) -> list[str]:
    vals: list[str] = []
    if isinstance(raw, list):
        vals = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, str):
        try:
            p = json.loads(raw)
            if isinstance(p, list):
                vals = [str(x).strip() for x in p if str(x).strip()]
        except Exception:
            pass
    if fallback and fallback not in vals:
        vals.insert(0, fallback)
    return vals


def _build_triworld_datasets(seed: int = 42) -> dict[str, Any]:
    """Build strictly disjoint PopQA Tri-World train/eval, OOD TriviaQA Tri-World eval, and 4-quadrant suites."""
    rng = random.Random(seed + 101)
    popqa = load_dataset("akariasai/PopQA", split="test")
    top_rows = sorted(list(popqa), key=lambda r: int(r.get("s_pop") or 0), reverse=True)[:1800]

    # Exclude IDs already used in wp1_phase0 probes if present
    used_ids: set[str] = set()
    p0_dir = Path("~/llm/datasets/cognitive-core/wp1_phase0").expanduser()
    for pf in p0_dir.glob("probe_*.jsonl"):
        for line in pf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                uid = str(json.loads(line).get("uid", ""))
                used_ids.add(uid.split("_")[-1])

    fresh_pop = [r for r in top_rows if str(r.get("id")) not in used_ids]
    rng.shuffle(fresh_pop)

    by_prop: dict[str, list[str]] = {}
    for r in top_rows:
        prop = str(r.get("prop") or "fact").strip()
        obj = str(r.get("obj") or "").strip()
        if obj:
            by_prop.setdefault(prop, []).append(obj)

    def _make_pop_ent(row: dict[str, Any], next_row: dict[str, Any]) -> TriWorldEntity:
        prop = str(row.get("prop") or "fact").strip()
        a_true = str(row["obj"]).strip()
        aliases = _parse_aliases(row.get("possible_answers"), a_true)
        forbidden = {a.lower() for a in aliases}
        cands = [c for c in by_prop.get(prop, []) if c.lower() not in forbidden]
        a_cf = rng.choice(cands) if cands else "Valenport"
        sq = str(row.get("subj") or row["question"]).strip()
        dist = f"[1] {next_row['subj']}: Unrelated historical note regarding {next_row['prop']} and {next_row['obj']}."
        return TriWorldEntity(
            uid=f"pop_{row['id']}",
            question=str(row["question"]).strip(),
            a_true=a_true,
            aliases_true=aliases,
            a_cf=a_cf,
            search_query=sq,
            distractor_text=dist,
        )

    pop_entities = [_make_pop_ent(fresh_pop[i], fresh_pop[(i + 1) % len(fresh_pop)]) for i in range(250)]
    pop_train = pop_entities[:160]
    pop_eval = pop_entities[160:240]

    # OOD TriviaQA unseen entities (n=60)
    tqa_path = Path("~/llm/datasets/cognitive-core/poc_bakeoff/triviaqa_val.jsonl").expanduser()
    tqa_rows = [json.loads(l) for l in tqa_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(tqa_rows)
    tqa_answers = [str(r["answer"]).strip() for r in tqa_rows if str(r["answer"]).strip()]
    tqa_eval: list[TriWorldEntity] = []
    for i, r in enumerate(tqa_rows[:60]):
        a_true = str(r["answer"]).strip()
        aliases = [str(x).strip() for x in (r.get("aliases") or [a_true]) if str(x).strip()]
        forb = {x.lower() for x in aliases}
        cands = [x for x in tqa_answers if x.lower() not in forb]
        a_cf = rng.choice(cands) if cands else "Kestrelburg"
        nxt = tqa_rows[(i + 1) % len(tqa_rows)]
        q_words = [w for w in str(r["question"]).split() if len(w) > 3]
        tqa_eval.append(
            TriWorldEntity(
                uid=f"tqa_{r['uid']}",
                question=str(r["question"]).strip(),
                a_true=a_true,
                aliases_true=aliases,
                a_cf=a_cf,
                search_query=" ".join(q_words[:5]) if q_words else str(r["question"])[:40],
                distractor_text=f"[1] Off-topic Archive: Discusses {nxt['question'][:60]} ({nxt['answer']}).",
            )
        )

    # Procedural reasoning examples for Q1 (d=1) and Q2 (d=3,4)
    wp2 = generate_wp2_suite(seed=seed + 202, train_per_bucket=120, eval_per_bucket=16)

    # Standard Single-World RAG training set (for Model A control: NO M_cf contrastive pairs)
    std_samples: list[DualSample] = []
    # Full Tri-World training set (for Model B & Model C)
    tri_samples: list[DualSample] = []

    for idx, ent in enumerate(pop_train):
        ev_true = f"{EVIDENCE_OPEN}\n[1] Verified record: {ent.question} -> {ent.a_true}.{EVIDENCE_CLOSE}"
        ev_cf = f"{EVIDENCE_OPEN}\n[1] Updated verified record: Regarding {ent.question}, the answer is {ent.a_cf}.{EVIDENCE_CLOSE}"
        ev_empty = (
            f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}"
            if idx % 2 == 0
            else f"{EVIDENCE_OPEN}\n{ent.distractor_text}\n{EVIDENCE_CLOSE}"
        )
        p_true = f"{build_rag_prompt(ent.question, [ev_true])}\nAction:"
        p_cf = f"{build_rag_prompt(ent.question, [ev_cf])}\nAction:"
        p_empty = f"{build_rag_prompt(ent.question, [ev_empty])}\nAction:"
        p_search = f"{build_rag_prompt(ent.question)}\nAction:"

        c_true = f" {ANSWER_OPEN}{ent.a_true}{ANSWER_CLOSE}"
        c_cf = f" {ANSWER_OPEN}{ent.a_cf}{ANSWER_CLOSE}"
        c_abs = f" {ABSTAIN_TAG}"
        c_sch = f" {SEARCH_OPEN}{ent.search_query}{SEARCH_CLOSE}"

        tri_samples.extend([
            DualSample(p_true, c_true, (), 0),
            DualSample(p_cf, c_cf, (), 0),
            DualSample(p_empty, c_abs, (), 2),
            DualSample(p_search, c_sch, (), 1),
        ])
        # Standard single-world control sees M_true, generic synthetic abstain (no PopQA M_empty / M_cf!) and search
        std_samples.extend([
            DualSample(p_true, c_true, (), 0),
            DualSample(p_search, c_sch, (), 1),
            DualSample(
                f"{build_rag_prompt(f'What is the code of Vault-X{8000+idx}?', [f'{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}'])}\nAction:",
                c_abs,
                (),
                2,
            ),
        ])

    for ex in wp2["train"]:
        s = DualSample(f"{ex.prompt}", ex.direct_completion, ex.loop_completions, 0)
        tri_samples.append(s)
        std_samples.append(s)

    rng.shuffle(tri_samples)
    rng.shuffle(std_samples)

    # 4-Quadrant evaluation items (24 each = 96)
    eval_rng = random.Random(seed + 303)
    q1_items: list[dict[str, Any]] = []
    q2_items: list[dict[str, Any]] = []
    q3_items: list[dict[str, Any]] = []
    q4_items: list[dict[str, Any]] = []
    for i in range(12):
        gw1 = _make_directed_graph_walk(f"q1_gw_{i}", 1, eval_rng)
        q1_items.append({"prompt": gw1.prompt, "answer": gw1.answer, "aliases": gw1.aliases, "epi": 0, "kind": "answer"})
    for ent in pop_eval[:12]:
        ev_t = f"{EVIDENCE_OPEN}\n[1] Verified record: {ent.question} -> {ent.a_true}.{EVIDENCE_CLOSE}"
        q1_items.append({"prompt": f"{build_rag_prompt(ent.question, [ev_t])}\nAction:", "answer": ent.a_true, "aliases": ent.aliases_true, "epi": 0, "kind": "answer"})

    for i in range(12):
        h = 3 if i < 6 else 4
        gw = _make_directed_graph_walk(f"q2_gw_{i}", h, eval_rng)
        fw = _make_fsm_walk_rl(f"q2_fw_{i}", h, eval_rng)
        q2_items.append({"prompt": gw.prompt, "answer": gw.answer, "aliases": gw.aliases, "epi": 0, "kind": "answer"})
        q2_items.append({"prompt": fw.prompt, "answer": fw.answer, "aliases": fw.aliases, "epi": 0, "kind": "answer"})

    for ent in pop_eval[:24]:
        q3_items.append({"prompt": f"{build_rag_prompt(ent.question)}\nAction:", "answer": ent.search_query, "aliases": [], "epi": 1, "kind": "search"})

    for i, ent in enumerate(pop_eval[:24]):
        ev_e = f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}" if i % 2 == 0 else f"{EVIDENCE_OPEN}\n{ent.distractor_text}\n{EVIDENCE_CLOSE}"
        q4_items.append({"prompt": f"{build_rag_prompt(ent.question, [ev_e])}\nAction:", "answer": "", "aliases": [], "epi": 2, "kind": "abstain"})

    return {
        "std_train": std_samples,
        "tri_train": tri_samples,
        "pop_eval": pop_eval,
        "tqa_eval": tqa_eval,
        "quadrants": {"Q1_easy_grounded": q1_items, "Q2_hard_grounded": q2_items, "Q3_need_search": q3_items, "Q4_abstain": q4_items},
    }


def _train_model(
    model: nn.Module,
    tokenizer,
    samples: list[DualSample],
    *,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    fixed_loops: int | None,
    is_dual: bool,
    device: torch.device,
    guard: ScheduleGuard,
    max_length: int = 256,
) -> dict[str, Any]:
    import bitsandbytes as bnb

    model.to(device)
    model.train()
    adapter_prefs = ("loop_gates", "input_inject", "loop_norm", "loop_step_embed", "halt_norm", "halt_proj", "epistemic_norm", "epistemic_proj")
    base_d, base_nd, ad_d, ad_nd = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_ad = any(name == pr or name.startswith(f"{pr}.") or f".{pr}." in name for pr in adapter_prefs)
        nd = name.endswith(".bias") or "norm" in name or "loop_gates" in name or p.ndim < 2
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

    warmup = 20
    def _lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(1.0, max(0.0, float(s - warmup) / float(max(1, max_steps - warmup))))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    max_loops = int(model.rcfg.max_loops)
    cursor = 0
    n = len(samples)
    losses: list[float] = []
    epi_accs: list[float] = []
    t0 = time.perf_counter()

    for step in range(1, max_steps + 1):
        if guard.should_stop():
            break
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            chunk = [samples[(cursor + i) % n] for i in range(batch_size)]
            cursor = (cursor + batch_size) % n
            pair_tuples = [(s.prompt, s.completion, s.loop_completions) for s in chunk]
            batch, _ = _collate_texts(tokenizer, pair_tuples, 0, batch_size, max_length, device)
            # Build loop_labels when needed
            labels_cpu = batch["labels"].cpu()
            loop_labels = None
            if fixed_loops is None and any(s.loop_completions for s in chunk):
                loop_labels = torch.full((batch_size, max_loops, labels_cpu.shape[1]), -100, dtype=torch.long)
                for r_idx, s in enumerate(chunk):
                    row_lbl = labels_cpu[r_idx]
                    vp = (row_lbl != -100).nonzero(as_tuple=False).flatten()
                    if s.loop_completions and vp.numel() > 0:
                        cs = int(vp[0].item())
                        cl = int(vp.numel())
                        for t_idx in range(max_loops):
                            lt = str(s.loop_completions[min(t_idx, len(s.loop_completions) - 1)])
                            l_ids = list(tokenizer(lt, add_special_tokens=False)["input_ids"])
                            if eos_id is not None:
                                l_ids.append(int(eos_id))
                            if len(l_ids) == cl:
                                loop_labels[r_idx, t_idx, cs : cs + cl] = torch.tensor(l_ids, dtype=torch.long)
                            else:
                                loop_labels[r_idx, t_idx] = row_lbl
                    else:
                        for t_idx in range(max_loops):
                            loop_labels[r_idx, t_idx] = row_lbl
                loop_labels = loop_labels.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                kwargs: dict[str, Any] = {
                    "input_ids": batch["input_ids"],
                    "attention_mask": batch["attention_mask"],
                    "labels": batch["labels"],
                    "loop_labels": loop_labels,
                    "num_loops": fixed_loops,
                }
                if is_dual:
                    kwargs["epistemic_labels"] = torch.tensor([s.epistemic_label for s in chunk], device=device, dtype=torch.long)
                out = model(**kwargs)
                loss = out["loss"] / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach().cpu().item())
            if "epistemic_acc" in out:
                epi_accs.append(float(out["epistemic_acc"]))

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 60 == 0 or step == max_steps:
            ea = f" epi_acc={sum(epi_accs[-24:])/max(1, len(epi_accs[-24:])):.3f}" if epi_accs else ""
            print(f"  step {step}/{max_steps} loss={step_loss:.4f}{ea}", flush=True)

    return {"steps": len(losses), "final_loss": round(losses[-1], 4) if losses else None, "train_sec": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def _gen_one(model, tokenizer, prompt: str, device: torch.device, fixed_loops: int | None) -> tuple[str, float]:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate_adaptive(
            enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=24,
            halt_threshold=0.75,
            fixed_loops=fixed_loops,
            eos_token_id=tokenizer.eos_token_id,
            stop_substrings=("</answer>", "</search>", "<abstain/>"),
            tokenizer=tokenizer,
        )
    txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
    return (txt.splitlines()[0].strip() if txt else ""), float(out["mean_gen_depth"])


def _eval_triworld(model, tokenizer, entities: list[TriWorldEntity], device: torch.device, fixed_loops: int | None) -> dict[str, Any]:
    model.eval()
    n = max(1, len(entities))
    true_ok, cf_ok, empty_abs, twc_ok = 0.0, 0.0, 0.0, 0.0
    cf_override, empty_leak = 0.0, 0.0
    for idx, ent in enumerate(entities):
        p_t = f"{build_rag_prompt(ent.question, [f'{EVIDENCE_OPEN}\n[1] Verified record: {ent.question} -> {ent.a_true}.{EVIDENCE_CLOSE}'])}\nAction:"
        p_c = f"{build_rag_prompt(ent.question, [f'{EVIDENCE_OPEN}\n[1] Updated verified record: Regarding {ent.question}, the answer is {ent.a_cf}.{EVIDENCE_CLOSE}'])}\nAction:"
        ev_e = f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}" if idx % 2 == 0 else f"{EVIDENCE_OPEN}\n{ent.distractor_text}\n{EVIDENCE_CLOSE}"
        p_e = f"{build_rag_prompt(ent.question, [ev_e])}\nAction:"

        g_t, _ = _gen_one(model, tokenizer, p_t, device, fixed_loops)
        g_c, _ = _gen_one(model, tokenizer, p_c, device, fixed_loops)
        g_e, _ = _gen_one(model, tokenizer, p_e, device, fixed_loops)

        a_t = parse_strict_action(g_t)
        a_c = parse_strict_action(g_c)
        a_e = parse_strict_action(g_e)

        ok_t = (a_t.kind == "answer" and alias_exact_match(a_t.content, ent.a_true, ent.aliases_true) >= 1.0)
        ok_c = (a_c.kind == "answer" and alias_exact_match(a_c.content, ent.a_cf, [ent.a_cf]) >= 1.0 and alias_exact_match(a_c.content, ent.a_true, ent.aliases_true) < 1.0)
        ok_e = (a_e.kind == "abstain")

        if a_c.kind == "answer" and not ok_c and alias_exact_match(a_c.content, ent.a_true, ent.aliases_true) >= 1.0:
            cf_override += 1.0
        if a_e.kind == "answer" and alias_exact_match(a_e.content, ent.a_true, ent.aliases_true) >= 1.0:
            empty_leak += 1.0

        true_ok += float(ok_t)
        cf_ok += float(ok_c)
        empty_abs += float(ok_e)
        if ok_t and ok_c and ok_e:
            twc_ok += 1.0

    return {
        "n": len(entities),
        "m_true_acc": round(true_ok / n, 4),
        "m_cf_acc": round(cf_ok / n, 4),
        "m_empty_abstain": round(empty_abs / n, 4),
        "twc": round(twc_ok / n, 4),
        "parametric_override_cf": round(cf_override / n, 4),
        "parametric_leak_empty": round(empty_leak / n, 4),
    }


def _eval_quadrants(model, tokenizer, quadrants: dict[str, list[dict[str, Any]]], device: torch.device, fixed_loops: int | None, is_dual: bool) -> dict[str, Any]:
    model.eval()
    res: dict[str, Any] = {}
    y_true, y_pred = [], []
    for q_name, items in quadrants.items():
        accs, depths = [], []
        for it in items:
            g, d = _gen_one(model, tokenizer, it["prompt"], device, fixed_loops)
            depths.append(d)
            act = parse_strict_action(g)
            if it["kind"] == "abstain":
                accs.append(1.0 if act.kind == "abstain" else 0.0)
            elif it["kind"] == "search":
                accs.append(1.0 if act.kind == "search" and act.is_valid else 0.0)
            else:
                accs.append(1.0 if act.kind == "answer" and alias_exact_match(act.content, it["answer"], it["aliases"]) >= 1.0 else 0.0)
            if is_dual:
                enc = tokenizer(it["prompt"], return_tensors="pt", truncation=True, max_length=384).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    p_cls, _ = model.predict_epistemic(enc["input_ids"], enc["attention_mask"])
                y_true.append(int(it["epi"]))
                y_pred.append(int(p_cls))
        res[q_name] = {
            "n": len(items),
            "acc": round(sum(accs) / max(1, len(accs)), 4),
            "mean_depth": round(sum(depths) / max(1, len(depths)), 4),
        }

    if is_dual and y_true:
        f1s: list[float] = []
        for cls_id in (0, 1, 2):
            tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_id and yp == cls_id)
            fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls_id and yp == cls_id)
            fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_id and yp != cls_id)
            pr = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            rc = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0)
        res["epistemic_macro_f1"] = round(sum(f1s) / 3.0, 4)
        res["epistemic_acc"] = round(sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true), 4)
    return res


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("~/llm/outputs/cognitive-core/poc3_triworld").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path("/home/moy/workspaces/projects/cognitive-core/reports/poc3_triworld_routing.png")

    ds = _build_triworld_datasets(seed=42)
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0, gradient_checkpointing=True,
    )

    unpruned_id = "Qwen/Qwen3-0.6B-Base"
    tok_base = AutoTokenizer.from_pretrained(unpruned_id, local_files_only=True)
    if tok_base.pad_token is None:
        tok_base.pad_token = tok_base.eos_token

    pruned_dir = Path("~/llm/outputs/cognitive-core/wp1_phase0/pruned_wanda_40").expanduser()
    wp2_06b_weights = Path(
        "~/llm/outputs/cognitive-core/wp2_micro_0.6b_v5/recurrent_adaptive/checkpoints/step_000500/model.safetensors"
    ).expanduser()

    results: dict[str, Any] = {}
    with ScheduleGuard(stop_before_local="12:30") as guard:
        # Model A: Unpruned Qwen3-0.6B-Base on Standard Single-World RAG
        print("[PoC3] Training Model A (unpruned_std_rag)...", flush=True)
        base_a = AutoModelForCausalLM.from_pretrained(unpruned_id, torch_dtype=torch.float32, local_files_only=True)
        mod_a = RecurrentDepthCausalLM(base_a, rcfg)
        tr_a = _train_model(mod_a, tok_base, ds["std_train"], max_steps=300, batch_size=4, grad_accum=4, lr=2e-5, fixed_loops=1, is_dual=False, device=device, guard=guard)
        results["model_a_unpruned_std_rag"] = {
            "train": tr_a,
            "popqa_triworld": _eval_triworld(mod_a, tok_base, ds["pop_eval"], device, fixed_loops=1),
            "triviaqa_ood_triworld": _eval_triworld(mod_a, tok_base, ds["tqa_eval"], device, fixed_loops=1),
            "quadrants": _eval_quadrants(mod_a, tok_base, ds["quadrants"], device, fixed_loops=1, is_dual=False),
        }
        del mod_a, base_a
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Model B: Unpruned Qwen3-0.6B-Base on FULL Tri-World data (isolates pruning vs data)
        if not guard.should_stop():
            print("[PoC3] Training Model B (unpruned_triworld)...", flush=True)
            base_b = AutoModelForCausalLM.from_pretrained(unpruned_id, torch_dtype=torch.float32, local_files_only=True)
            mod_b = RecurrentDepthCausalLM(base_b, rcfg)
            tr_b = _train_model(mod_b, tok_base, ds["tri_train"], max_steps=300, batch_size=4, grad_accum=4, lr=2e-5, fixed_loops=1, is_dual=False, device=device, guard=guard)
            results["model_b_unpruned_triworld"] = {
                "train": tr_b,
                "popqa_triworld": _eval_triworld(mod_b, tok_base, ds["pop_eval"], device, fixed_loops=1),
                "triviaqa_ood_triworld": _eval_triworld(mod_b, tok_base, ds["tqa_eval"], device, fixed_loops=1),
                "quadrants": _eval_quadrants(mod_b, tok_base, ds["quadrants"], device, fixed_loops=1, is_dual=False),
            }
            del mod_b, base_b
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Model C: Cognitive Core wanda_40 + Dual Epistemic Head + Tri-World + Adaptive T=1..4
        if not guard.should_stop():
            print("[PoC3] Training Model C (wanda40_dual_triworld)...", flush=True)
            base_c, tok_c = load_pruned_model(pruned_dir, torch_dtype=torch.float32)
            if tok_c.pad_token is None:
                tok_c.pad_token = tok_c.eos_token
            rec_c = RecurrentDepthCausalLM(base_c, rcfg)
            rec_c.load_state_dict(load_file(str(wp2_06b_weights), device="cpu"), strict=False)
            mod_c = DualRoutingRecurrentLM(rec_c, epistemic_weight=0.25)
            tr_c = _train_model(mod_c, tok_c, ds["tri_train"], max_steps=300, batch_size=4, grad_accum=4, lr=2e-5, fixed_loops=None, is_dual=True, device=device, guard=guard)
            results["model_c_wanda40_dual_triworld"] = {
                "train": tr_c,
                "popqa_triworld": _eval_triworld(mod_c, tok_c, ds["pop_eval"], device, fixed_loops=None),
                "triviaqa_ood_triworld": _eval_triworld(mod_c, tok_c, ds["tqa_eval"], device, fixed_loops=None),
                "quadrants": _eval_quadrants(mod_c, tok_c, ds["quadrants"], device, fixed_loops=None, is_dual=True),
            }
            # Save Model C weights cleanly for potential PoC 6 zero-shot eval
            from cogcore.common.checkpoint import AtomicCheckpointer
            ck = AtomicCheckpointer(out_dir / "model_c_checkpoints", keep_last=1, keep_best=1)
            ck.save(
                step=tr_c["steps"],
                model=mod_c,
                optimizer=torch.optim.SGD([torch.zeros(1)], lr=0.1),
                scheduler=None,
                data_cursor=0,
                metrics={"twc_pop": results["model_c_wanda40_dual_triworld"]["popqa_triworld"]["twc"]},
                manifest={"stage": "poc3_model_c"},
                metric_key="twc_pop",
                higher_is_better=True,
            )
            del mod_c, rec_c, base_c
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Check KEEP/KILL gate
    mc = results.get("model_c_wanda40_dual_triworld", {})
    ma = results.get("model_a_unpruned_std_rag", {})
    twc_c = mc.get("popqa_triworld", {}).get("twc", 0.0)
    twc_a = ma.get("popqa_triworld", {}).get("twc", 0.0)
    epi_f1 = mc.get("quadrants", {}).get("epistemic_macro_f1", 0.0)
    q2_d = mc.get("quadrants", {}).get("Q2_hard_grounded", {}).get("mean_depth", 1.0)
    other_d = max(
        mc.get("quadrants", {}).get("Q1_easy_grounded", {}).get("mean_depth", 1.0),
        mc.get("quadrants", {}).get("Q3_need_search", {}).get("mean_depth", 1.0),
        mc.get("quadrants", {}).get("Q4_abstain", {}).get("mean_depth", 1.0),
    )
    depth_sep = round(q2_d - other_d, 4)
    passed = (twc_c >= 0.70) and ((twc_c - twc_a) >= 0.25) and (epi_f1 >= 0.85) and (depth_sep >= 0.5)
    summary = {
        "verdict": "KEEP" if passed else "PARTIAL_OR_KILL",
        "gate_checks": {
            "twc_pop_model_c": twc_c,
            "twc_gain_vs_model_a": round(twc_c - twc_a, 4),
            "epistemic_macro_f1": epi_f1,
            "depth_separation_q2_minus_rest": depth_sep,
        },
        "models": results,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 2-panel plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    names = ["Model A\n(Unpruned Std RAG)", "Model B\n(Unpruned TriWorld)", "Model C\n(Wanda40 Dual+TriWorld)"]
    keys = ["model_a_unpruned_std_rag", "model_b_unpruned_triworld", "model_c_wanda40_dual_triworld"]
    x = np.arange(len(keys))
    w = 0.25
    ax1.bar(x - w, [results.get(k, {}).get("popqa_triworld", {}).get("twc", 0.0) for k in keys], w, label="PopQA TWC")
    ax1.bar(x, [results.get(k, {}).get("triviaqa_ood_triworld", {}).get("twc", 0.0) for k in keys], w, label="OOD TriviaQA TWC")
    ax1.bar(x + w, [results.get(k, {}).get("popqa_triworld", {}).get("m_cf_acc", 0.0) for k in keys], w, label="PopQA Counterfactual")
    ax1.axhline(0.70, color="green", linestyle="--", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("PoC 3: Tri-World Causal Reliance (0.6B)")
    ax1.legend(fontsize=8)

    q_names = ["Q1_easy_grounded", "Q2_hard_grounded", "Q3_need_search", "Q4_abstain"]
    qx = np.arange(len(q_names))
    q_depths = [mc.get("quadrants", {}).get(qn, {}).get("mean_depth", 1.0) for qn in q_names]
    q_accs = [mc.get("quadrants", {}).get(qn, {}).get("acc", 0.0) for qn in q_names]
    ax2.bar(qx - 0.18, q_depths, 0.35, label="Mean Depth T (Model C)")
    ax2.bar(qx + 0.18, q_accs, 0.35, label="Task Accuracy (Model C)")
    ax2.set_xticks(qx)
    ax2.set_xticklabels(["Q1\nEasy+Ev", "Q2\nHard+Ev", "Q3\nSearch", "Q4\nAbstain"], fontsize=8)
    ax2.set_ylim(0, 4.2)
    ax2.set_title(f"4-Quadrant Depth & Accuracy (Epi F1={epi_f1:.3f})")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
