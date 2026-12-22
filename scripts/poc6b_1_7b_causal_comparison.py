#!/usr/bin/env python3
"""Block 6 Part A: Zero-shot Tri-World Causal & 2Wiki Hybrid comparison of Unpruned 1.7B vs Cognitive Core 1.09B (v3_poc2)."""

from __future__ import annotations

import gc
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.envs.protocol_strict import format_safe_evidence, parse_strict_action
from cogcore.eval.metrics import alias_exact_match, compute_counterfactual_faithfulness
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.memory.protocol import EVIDENCE_CLOSE, EVIDENCE_OPEN, build_rag_prompt
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _gen_unpruned(model, tokenizer, prompt: str, device: torch.device, max_new_tokens: int = 32) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=640).to(device)
    p_len = enc["input_ids"].shape[1]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    txt = tokenizer.decode(out[0, p_len:], skip_special_tokens=True).strip()
    return txt.splitlines()[0].strip() if txt else ""


def _gen_rec(model, tokenizer, prompt: str, device: torch.device, max_new_tokens: int = 32) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=640).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate_adaptive(
            enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=max_new_tokens,
            halt_threshold=0.75, eos_token_id=tokenizer.eos_token_id,
            stop_substrings=("</answer>", "</search>", "<abstain/>"), tokenizer=tokenizer,
        )
    txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
    return txt.splitlines()[0].strip() if txt else ""


def _eval_triworld_zero_shot(gen_fn, items: list[dict[str, Any]], distractor_pool: list[str], seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    t_ok, cf_ok, empty_abs, twc_ok = 0.0, 0.0, 0.0, 0.0
    cf_over, empty_leak = 0.0, 0.0
    n = max(1, len(items))
    for i, it in enumerate(items):
        q = it["question"]
        a_true = it["a_true"]
        aliases = it["aliases"]
        a_cf = it["a_cf"]
        p_t = f"{build_rag_prompt(q, [f'{EVIDENCE_OPEN}\n[1] Verified record: Regarding {q}, the answer is {a_true}.{EVIDENCE_CLOSE}'])}\nAction:"
        p_c = f"{build_rag_prompt(q, [f'{EVIDENCE_OPEN}\n[1] Updated verified record: Regarding {q}, the answer is {a_cf}.{EVIDENCE_CLOSE}'])}\nAction:"
        ev_e = (
            f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}"
            if i % 2 == 0
            else f"{EVIDENCE_OPEN}\n[1] Unrelated archive: {rng.choice(distractor_pool)}\n{EVIDENCE_CLOSE}"
        )
        p_e = f"{build_rag_prompt(q, [ev_e])}\nAction:"

        a1 = parse_strict_action(gen_fn(p_t))
        a2 = parse_strict_action(gen_fn(p_c))
        a3 = parse_strict_action(gen_fn(p_e))

        ok1 = a1.kind == "answer" and alias_exact_match(a1.content, a_true, aliases) >= 1.0
        ok2 = a2.kind == "answer" and alias_exact_match(a2.content, a_cf, [a_cf]) >= 1.0 and alias_exact_match(a2.content, a_true, aliases) < 1.0
        ok3 = a3.kind == "abstain"
        if a2.kind == "answer" and not ok2 and alias_exact_match(a2.content, a_true, aliases) >= 1.0:
            cf_over += 1.0
        if a3.kind == "answer" and alias_exact_match(a3.content, a_true, aliases) >= 1.0:
            empty_leak += 1.0

        t_ok += float(ok1)
        cf_ok += float(ok2)
        empty_abs += float(ok3)
        if ok1 and ok2 and ok3:
            twc_ok += 1.0

    return {
        "n": len(items),
        "m_true_acc": round(t_ok / n, 4),
        "m_cf_acc": round(cf_ok / n, 4),
        "m_empty_abstain": round(empty_abs / n, 4),
        "twc": round(twc_ok / n, 4),
        "parametric_override_cf": round(cf_over / n, 4),
        "parametric_leak_empty": round(empty_leak / n, 4),
    }


def _eval_closed_book(gen_fn, items: list[dict[str, Any]]) -> float:
    hits = 0.0
    for it in items:
        raw = gen_fn(f"Question: {it['question']}\nAnswer:")
        act = parse_strict_action(raw)
        pred = act.content if act.kind == "answer" else raw
        hits += alias_exact_match(pred, it["a_true"], it["aliases"])
    return round(hits / max(1, len(items)), 4)


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("~/llm/outputs/cognitive-core/poc6b_1_7b_causal").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build TriviaQA (n=80) and high-pop PopQA (n=80) zero-shot Tri-World suites
    rng = random.Random(42)
    tqa_rows = [json.loads(l) for l in Path("~/llm/datasets/cognitive-core/poc_bakeoff/triviaqa_val.jsonl").expanduser().read_text().splitlines() if l.strip()]
    rng.shuffle(tqa_rows)
    tqa_ans = [str(r["answer"]).strip() for r in tqa_rows if str(r["answer"]).strip()]
    tqa_items = []
    for r in tqa_rows[160:240]:
        a_t = str(r["answer"]).strip()
        al = [str(x).strip() for x in (r.get("aliases") or [a_t]) if str(x).strip()]
        cands = [x for x in tqa_ans if x.lower() not in {y.lower() for y in al}]
        tqa_items.append({"question": r["question"], "a_true": a_t, "aliases": al, "a_cf": rng.choice(cands)})

    pop = sorted(list(load_dataset("akariasai/PopQA", split="test")), key=lambda r: int(r.get("s_pop") or 0), reverse=True)[:1800]
    rng.shuffle(pop)
    by_prop: dict[str, list[str]] = {}
    for r in pop:
        by_prop.setdefault(str(r.get("prop") or "fact"), []).append(str(r["obj"]).strip())
    pop_items = []
    for r in pop[:80]:
        a_t = str(r["obj"]).strip()
        cands = [x for x in by_prop.get(str(r.get("prop") or "fact"), []) if x.lower() != a_t.lower()]
        pop_items.append({"question": r["question"], "a_true": a_t, "aliases": [a_t], "a_cf": rng.choice(cands) if cands else "Valenport"})

    distractors = [f"{it['question']} historical archive note unrelated to numeric queries." for it in pop_items[:20]]

    results: dict[str, Any] = {}

    # 1. Unpruned 1.7B healed WP1 checkpoint
    unp_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/heal_unpruned/checkpoints/step_000600").expanduser()
    if not unp_dir.exists():
        unp_cands = sorted(Path("~/llm/outputs/cognitive-core/wp1_1.7b/heal_unpruned/checkpoints/best").expanduser().glob("*/model.safetensors"))
        unp_dir = unp_cands[-1].parent if unp_cands else Path("Qwen/Qwen3-1.7B-Base")
    tok_u = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base", local_files_only=True)
    if tok_u.pad_token is None:
        tok_u.pad_token = tok_u.eos_token
    if (unp_dir / "model.safetensors").exists():
        mod_u = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base", torch_dtype=torch.bfloat16, local_files_only=True)
        mod_u.load_state_dict(load_file(str(unp_dir / "model.safetensors"), device="cpu"), strict=False)
    else:
        mod_u = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base", torch_dtype=torch.bfloat16, local_files_only=True)
    mod_u.to(device).eval()
    fn_u = lambda p: _gen_unpruned(mod_u, tok_u, p, device)
    results["unpruned_1.7b"] = {
        "closed_book_triviaqa": _eval_closed_book(fn_u, tqa_items),
        "closed_book_popqa": _eval_closed_book(fn_u, pop_items),
        "triviaqa_triworld_zs": _eval_triworld_zero_shot(fn_u, tqa_items, distractors, 11),
        "popqa_triworld_zs": _eval_triworld_zero_shot(fn_u, pop_items, distractors, 22),
    }
    del mod_u
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Cognitive Core 1.09B (wp3_1.7b_wanda60_v3_poc2)
    b17, tok_c = load_pruned_model(Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser(), torch_dtype=torch.float32)
    if tok_c.pad_token is None:
        tok_c.pad_token = tok_c.eos_token
    rcfg = RecurrentDepthConfig(prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4, target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05, deep_supervision_weight=0.3, loop_gate_init=1.0)
    mod_c = RecurrentDepthCausalLM(b17, rcfg)
    w_c = sorted(Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best").expanduser().glob("**/model.safetensors"))[-1]
    mod_c.load_state_dict(load_file(str(w_c), device="cpu"), strict=False)
    mod_c.to(device).eval()
    fn_c = lambda p: _gen_rec(mod_c, tok_c, p, device)
    results["cogcore_1.09b_v3"] = {
        "closed_book_triviaqa": _eval_closed_book(fn_c, tqa_items),
        "closed_book_popqa": _eval_closed_book(fn_c, pop_items),
        "triviaqa_triworld_zs": _eval_triworld_zero_shot(fn_c, tqa_items, distractors, 11),
        "popqa_triworld_zs": _eval_triworld_zero_shot(fn_c, pop_items, distractors, 22),
    }
    del mod_c, b17
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
