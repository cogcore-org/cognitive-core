#!/usr/bin/env python3
"""Evaluate any drop-in model on the CogCore-1.1 held-out multi-hop swappable-cartridge eval suite."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.multihop_cartridge import (
    EpisodeCartridge,
    EpisodeOutcome,
    compute_ra_f1,
    extract_last_search_query,
    grade_multihop_episode,
)

_SYSTEM_PROMPT = (
    "You are Cognitive Core, a bookless reasoning engine paired with a swappable external knowledge cartridge. "
    "You do NOT rely on memorized encyclopedic trivia. "
    "For factual or multi-hop questions, emit <think>...</think> followed by <search>short focused query</search> "
    "to look up evidence from the cartridge; after receiving <result>...</result>, you may search again for missing hops. "
    "When ready, emit <answer>concise answer</answer>. If required evidence is missing from the cartridge, "
    "emit <answer>Insufficient evidence to answer.</answer>. For pure arithmetic/logic questions with no external facts needed, "
    "reason inside <think>...</think> and emit <answer>final value</answer> directly without searching."
)


def aggregate_eval_results(outcomes: Sequence[EpisodeOutcome]) -> dict[str, Any]:
    """Compute overall RA-F1 plus per-regime accuracy, override rate, and search counts."""
    overall = compute_ra_f1(outcomes)
    by_regime: dict[str, list[EpisodeOutcome]] = {}
    for o in outcomes:
        by_regime.setdefault(o.regime, []).append(o)

    reg_stats: dict[str, dict[str, Any]] = {}
    for reg, items in sorted(by_regime.items()):
        n = len(items)
        reg_stats[reg] = {
            "n": n,
            "acc": round(sum(1 for x in items if x.correct) / n, 4),
            "abstain_rate": round(sum(1 for x in items if x.abstained) / n, 4),
            "old_override_rate": round(sum(1 for x in items if x.old_prior_override) / n, 4),
            "mean_searches": round(sum(x.n_searches for x in items) / n, 3),
            "format_valid_rate": round(sum(1 for x in items if x.format_valid) / n, 4),
        }
    return {"n_total": len(outcomes), "overall": overall, "per_regime": reg_stats}


def _render_prompt(tok: Any, question: str) -> str:
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{_SYSTEM_PROMPT}\n\nUser: {question}\nAssistant: "


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CogCore-1.1 multi-hop cartridge suite.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-new-per-turn", type=int, default=192)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(ln) for ln in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    model.eval()

    outcomes: list[EpisodeOutcome] = []
    batch_sz = max(1, int(args.batch_size))
    with ScheduleGuard(stop_before_local=args.stop_before_local) as guard:
        for start in range(0, len(rows), batch_sz):
            if guard.should_stop():
                print(f"[eval] Early stop at {len(outcomes)}/{len(rows)}: {guard.stop_reason()}", flush=True)
                break
            chunk = rows[start : start + batch_sz]
            states = [
                {
                    "ep": ep,
                    "prompt": _render_prompt(tok, ep["question"]),
                    "trace": "",
                    "cart": EpisodeCartridge(ep.get("passages") or []),
                    "done": False,
                }
                for ep in chunk
            ]
            try:
                for _ in range(args.max_turns):
                    active = [s for s in states if not s["done"]]
                    if not active:
                        break
                    inputs = [s["prompt"] + s["trace"] for s in active]
                    enc = tok(
                        inputs,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                    ).to(model.device)
                    in_len = int(enc["input_ids"].shape[1])
                    with torch.no_grad():
                        out_ids = model.generate(
                            **enc,
                            max_new_tokens=args.max_new_per_turn,
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                    for s, row_ids in zip(active, out_ids):
                        gen = tok.decode(row_ids[in_len:], skip_special_tokens=True)
                        m_ans = re.search(r"</answer>", gen, re.IGNORECASE)
                        m_src = re.search(r"</search>", gen, re.IGNORECASE)
                        if m_ans and (not m_src or m_ans.start() <= m_src.start()):
                            s["trace"] += gen[: m_ans.end()]
                            s["done"] = True
                        elif m_src:
                            piece = gen[: m_src.end()]
                            s["trace"] += piece
                            q = extract_last_search_query(piece)
                            if q:
                                s["trace"] += "\n" + s["cart"].format_result_block(q, top_k=3, max_chars=1200) + "\n"
                            else:
                                s["done"] = True
                        else:
                            s["trace"] += gen
                            s["done"] = True
            finally:
                for s in states:
                    s["cart"].close()
                    ep = s["ep"]
                    outcomes.append(
                        grade_multihop_episode(
                            s["trace"],
                            regime=ep["regime"],
                            gold_answer=ep.get("gold_answer"),
                            old_answer=ep.get("old_answer"),
                        )
                    )

            idx = len(outcomes)
            if idx % 64 < batch_sz or idx == len(rows):
                cur = compute_ra_f1(outcomes)
                print(f"[eval {idx}/{len(rows)}] ra_f1={cur['ra_f1']:.3f} ovr={cur['old_override_rate']:.3f} abs={cur['abstention_acc']:.3f}", flush=True)

    summary = aggregate_eval_results(outcomes)
    summary["model"] = args.model
    summary["eval_jsonl"] = str(args.eval_jsonl)
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
