#!/usr/bin/env python3
"""Build ~30K+ zero-leakage multi-domain distillation corpus (CPU-only, safe for elitedesk)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

_WS_RE = re.compile(r"\s+")
_SYS_ABSTAIN = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)


def _norm_prefix(text: str, n_chars: int = 120) -> str:
    cleaned = _WS_RE.sub(" ", str(text or "").strip().lower())
    return hashlib.sha256(cleaned[:n_chars].encode("utf-8", errors="ignore")).hexdigest()


def _collect_eval_hashes(eval_dir: Path | None) -> set[str]:
    hashes: set[str] = set()
    if eval_dir is None or not eval_dir.exists():
        return hashes
    eval_names = {
        "abstentionbench_eval.jsonl",
        "arc_challenge_test.jsonl",
        "bamboogle_test.jsonl",
        "bfcl_eval.jsonl",
        "clasheval_test.jsonl",
        "faitheval_counterfactual.jsonl",
        "faitheval_inconsistent.jsonl",
        "faitheval_unanswerable.jsonl",
        "finance_bench.jsonl",
        "humaneval_plus_test.jsonl",
        "ifeval_test.jsonl",
        "legal_qa.jsonl",
        "long_context_needle_test.jsonl",
        "math500_test.jsonl",
        "mbpp_test.jsonl",
        "medical_pubmedqa.jsonl",
        "mmlu_redux_test.jsonl",
        "musique_val.jsonl",
        "musr_test.jsonl",
        "nq_val.jsonl",
        "2wiki_val.jsonl",
        "triviaqa_val.jsonl",
    }
    for p in eval_dir.glob("*.jsonl"):
        if p.name not in eval_names and not any(tag in p.name for tag in ("_test", "_val", "_eval")):
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for key in ("question", "problem", "prompt", "narrative"):
                val = row.get(key)
                if isinstance(val, str) and len(val.strip()) >= 16:
                    hashes.add(_norm_prefix(val))
    return hashes


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=None, help="Directory with eval/test JSONLs for leakage hash filtering.")
    parser.add_argument("--local-slot1-dir", type=Path, default=None, help="Optional dir with local train JSONLs (teacher_cot_qwen35_9b, mbpp_train, etc.).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    eval_hashes = _collect_eval_hashes(args.eval_dir.expanduser() if args.eval_dir else None)
    print(f"[CorpusV2] Loaded {len(eval_hashes)} eval/test question hashes for leakage guard.", flush=True)

    rows: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    collisions = 0
    counts: dict[str, int] = {}

    def _add(
        domain: str,
        user_msg: str,
        completion: str,
        system_msg: str | None = None,
        check_key: str | None = None,
        eval_check_key: str | None = None,
    ) -> None:
        nonlocal collisions
        u = str(user_msg or "").strip()
        c = str(completion or "").strip()
        if len(u) < 8 or not c:
            return
        eval_h = _norm_prefix(eval_check_key if eval_check_key is not None else (check_key if check_key is not None else u))
        if eval_h in eval_hashes:
            collisions += 1
            return
        h = _norm_prefix(check_key if check_key is not None else u)
        if h in seen_q:
            return
        seen_q.add(h)
        rows.append({"domain": domain, "system_msg": system_msg, "user_msg": u, "completion": c})
        counts[domain] = counts.get(domain, 0) + 1

    # Local high-signal verified train traces first (keeps Teacher-9B CoT prioritized!)
    if args.local_slot1_dir:
        l_dir = args.local_slot1_dir.expanduser()
        for fn in ("teacher_cot_qwen35_9b.jsonl", "teacher_cot_qwen35_4b.jsonl"):
            for r in _read_jsonl(l_dir / fn):
                if r.get("user_msg") and r.get("completion"):
                    _add(f"cot_{r.get('domain', 'mix')}", r["user_msg"], r["completion"], system_msg=r.get("system_msg"))
        for r in _read_jsonl(l_dir / "general_instruct_replay.jsonl", 1500):
            _add("instruct_replay", r["prompt"], r["completion"])
        for r in _read_jsonl(l_dir / "math_train_rlvr.jsonl", 500):
            sol = str(r.get("solution") or f"\\boxed{{{r['answer']}}}")
            _add("math_local", f"Solve concisely and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}", sol, check_key=r["problem"])
        typing_hdr = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"
        for idx_c, r in enumerate(_read_jsonl(l_dir / "mbpp_train_rlvr.jsonl", 400)):
            if idx_c % 2 == 0 and r.get("entry_point") and f"def {r['entry_point']}" in str(r.get("code", "")):
                sig_line = next((ln for ln in str(r["code"]).splitlines() if ln.strip().startswith(f"def {r['entry_point']}")), f"def {r['entry_point']}():")
                he_prompt = f"{typing_hdr}\n{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
                _add("code_mbpp", f"Write clean Python code inside ```python``` fences.\n{he_prompt}", f"```python\n{typing_hdr}{r['code']}\n```", check_key=r["prompt"])
            else:
                sample_t = (r.get("test_list") or [""])[0]
                _add("code_mbpp", f"Write clean Python code inside ```python``` fences to pass tests.\nTask: {r['prompt']}\nExample test: {sample_t}", f"```python\n{r['code']}\n```", check_key=r["prompt"])
        for r in _read_jsonl(l_dir / "tool_use_train_rlvr.jsonl", 400):
            tools_js = json.dumps(r["tools"], ensure_ascii=True)
            _add("tool_call", f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}].", r["completion_json"], check_key=r["question"])

    # 1. OpenAI GSM8K train (~7,473)
    try:
        for r in load_dataset("openai/gsm8k", "main", split="train"):
            _add("gsm8k", f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}", r["answer"], check_key=r["question"])
    except Exception as exc:
        print(f"[CorpusV2] Warning gsm8k: {exc}", flush=True)

    # 2. NuminaMath-CoT (stream 8,000 clean solutions)
    try:
        n_added = 0
        for r in load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True):
            if n_added >= 8000:
                break
            prob = str(r.get("problem") or "").strip()
            sol = str(r.get("solution") or "").strip()
            if 15 <= len(prob) <= 800 and 20 <= len(sol) <= 2200:
                _add("numina_math", f"Solve step-by-step and put your final answer inside \\boxed{{}}.\nProblem: {prob}", sol, check_key=prob)
                n_added += 1
    except Exception as exc:
        print(f"[CorpusV2] Warning NuminaMath-CoT: {exc}", flush=True)

    # 3. Python Code Instructions (6,000)
    try:
        n_code = 0
        for r in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True):
            if n_code >= 6000:
                break
            inst = str(r.get("instruction") or "").strip()
            inp = str(r.get("input") or "").strip()
            out = str(r.get("output") or "").strip()
            if 15 <= len(inst) <= 900 and 20 <= len(out) <= 1800:
                u_txt = f"{inst}\nInput: {inp}" if inp else inst
                _add("python_code", f"Write clean Python code inside ```python``` fences.\nTask: {u_txt}", out, check_key=u_txt)
                n_code += 1
    except Exception as exc:
        print(f"[CorpusV2] Warning python_code: {exc}", flush=True)

    # 4. UltraChat 200k general reasoning & instruction following (8,000 first turns)
    try:
        n_uc = 0
        for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
            if n_uc >= 8000:
                break
            msgs = r.get("messages") or []
            if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                u_t = str(msgs[0].get("content") or "").strip()
                a_t = str(msgs[1].get("content") or "").strip()
                if 20 <= len(u_t) <= 1000 and 20 <= len(a_t) <= 1800:
                    _add("ultrachat", u_t, a_t, check_key=u_t)
                    n_uc += 1
    except Exception as exc:
        print(f"[CorpusV2] Warning ultrachat_200k: {exc}", flush=True)

    # 5. SQuAD v2 extractive answerable + unanswerable pairs (4,000 total)
    try:
        n_sq_a, n_sq_u = 0, 0
        for r in load_dataset("rajpurkar/squad_v2", split="train", streaming=True):
            if n_sq_a >= 2500 and n_sq_u >= 1500:
                break
            ctx = str(r.get("context") or "").strip()
            q_s = str(r.get("question") or "").strip()
            ans_list = (r.get("answers") or {}).get("text") or []
            if len(ctx) < 50 or len(q_s) < 10:
                continue
            if ans_list and n_sq_a < 2500:
                _add("squad_ans", f"Context:\n{ctx[:1800]}\n\nQuestion: {q_s}", str(ans_list[0]).strip(), system_msg=_SYS_ABSTAIN, check_key=q_s)
                n_sq_a += 1
            elif not ans_list and n_sq_u < 1500:
                _add("squad_unans", f"Context:\n{ctx[:1800]}\n\nQuestion: {q_s}", "Insufficient evidence to answer.", system_msg=_SYS_ABSTAIN, check_key=q_s)
                n_sq_u += 1
    except Exception as exc:
        print(f"[CorpusV2] Warning squad_v2: {exc}", flush=True)

    # 6. PubMedQA train-split answerable vs unrelated-context contrast pairs
    try:
        pm_all = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
        random.Random(args.seed).shuffle(pm_all)
        pm_valid = [
            pm_r for pm_r in pm_all[300:650]
            if str(pm_r.get("final_decision") or "").strip().lower() in {"yes", "no"}
            and "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
        ]
        for idx_p, pm_r in enumerate(pm_valid[:150]):
            ctxs = "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
            other = pm_valid[(idx_p + 1) % len(pm_valid)]
            other_ctxs = "\n".join(str(c).strip() for c in ((other.get("context") or {}).get("contexts") or []) if str(c).strip())
            _add(
                "pubmed_ans",
                f"Context:\n{ctxs[:1800]}\n\nQuestion: {pm_r['question']} Answer only yes, no, or maybe.",
                str(pm_r["final_decision"]).strip().lower(),
                system_msg=_SYS_ABSTAIN,
                check_key=pm_r["question"],
                eval_check_key=pm_r["question"],
            )
            _add(
                "pubmed_unans",
                f"Context:\n{other_ctxs[:1800]}\n\nQuestion: {pm_r['question']}",
                "Insufficient evidence to answer.",
                system_msg=_SYS_ABSTAIN,
                check_key=f"unans::{pm_r['question']}",
                eval_check_key=pm_r["question"],
            )
    except Exception as exc:
        print(f"[CorpusV2] Warning PubMedQA: {exc}", flush=True)

    random.Random(args.seed).shuffle(rows)
    out_p = args.out_jsonl.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(json.dumps({"total_rows": len(rows), "eval_collisions_dropped": collisions, "counts": counts, "out_jsonl": str(out_p)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
