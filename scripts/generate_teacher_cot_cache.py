#!/usr/bin/env python3
"""Generate verified long-CoT & paired-abstention training traces from unpruned teacher (train splits only)."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.unified_env import build_unified_suite
from cogcore.eval.four_pillar import (
    grade_code_item,
    grade_ifeval_item,
    grade_math_item,
    grade_pubmedqa_item,
)


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def _format_user(tok, user_msg: str, system_msg: str | None = None) -> str:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{system_msg}\n\n{user_msg}\nAssistant:" if system_msg else f"User: {user_msg}\nAssistant:"


@torch.no_grad()
def _generate(model, tok, prompt_text: str, device: torch.device, max_new_tokens: int) -> str:
    enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=1536).to(device)
    p_len = enc["input_ids"].shape[1]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    txt = tok.decode(out[0, p_len:], skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-id", type=str, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--max-per-domain", type=int, default=250)
    parser.add_argument("--max-wall-minutes", type=float, default=60.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()
    out_p = args.out_jsonl.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    seen_uids: set[str] = set()
    if out_p.exists():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                seen_uids.add(str(json.loads(ln).get("uid", "")))

    tok = AutoTokenizer.from_pretrained(args.teacher_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.teacher_id, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()

    cap = int(args.max_per_domain)
    typing_hdr = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"
    candidates: list[dict[str, Any]] = []

    for i, r in enumerate(_read_jsonl(bake_dir / "gsm8k_train.jsonl", cap)):
        candidates.append({
            "uid": f"tc_gsm_{i}",
            "domain": "gsm8k",
            "user_msg": f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}",
            "gold": r["answer"],
            "max_new_tokens": 512,
        })
    for r in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", cap):
        candidates.append({
            "uid": f"tc_{r['uid']}",
            "domain": "math",
            "user_msg": f"Solve step-by-step and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}",
            "gold": r["answer"],
            "max_new_tokens": 768,
        })
    for idx_c, r in enumerate(_read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", cap)):
        sig_line = ""
        if r.get("entry_point") and f"def {r['entry_point']}" in str(r.get("code", "")):
            sig_line = next((ln for ln in str(r["code"]).splitlines() if ln.strip().startswith(f"def {r['entry_point']}")), "")
        if idx_c % 2 == 0 and sig_line:
            u_msg = f"Write clean Python code to solve the following task. Keep required typing imports and output inside ```python``` fences.\n{typing_hdr}\n{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
        else:
            sample_t = (r.get("test_list") or [""])[0]
            u_msg = f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}"
        candidates.append({
            "uid": f"tc_{r['uid']}",
            "domain": "code",
            "user_msg": u_msg,
            "prompt_header": typing_hdr,
            "test_code": r["test_code"],
            "entry_point": r.get("entry_point"),
            "max_new_tokens": 384,
        })
    for r in _read_jsonl(slot1_dir / "ifeval_train_rlvr.jsonl", cap):
        candidates.append({
            "uid": f"tc_{r['uid']}",
            "domain": "ifeval",
            "user_msg": r["prompt"],
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
            "max_new_tokens": 512,
        })

    # Paired answerable vs. unrelated-context abstention pairs from strictly disjoint train PubMedQA
    try:
        from datasets import load_dataset

        pm_all = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
        random.Random(42).shuffle(pm_all)
        pm_train = [
            pm_r for pm_r in pm_all[300:650]
            if str(pm_r.get("final_decision") or "").strip().lower() in {"yes", "no"}
            and "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
        ]
        sys_abs = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
        for idx_p, pm_r in enumerate(pm_train[: min(cap, 150)]):
            ctxs = "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
            other = pm_train[(idx_p + 1) % len(pm_train)]
            other_ctxs = "\n".join(str(c).strip() for c in ((other.get("context") or {}).get("contexts") or []) if str(c).strip())
            candidates.append({
                "uid": f"tc_pm_pos_{pm_r['pubid']}",
                "domain": "paired_answerable",
                "system_msg": sys_abs,
                "user_msg": f"Context:\n{ctxs[:1800]}\n\nQuestion: {pm_r['question']} Answer only yes, no, or maybe.",
                "gold": str(pm_r["final_decision"]).strip().lower(),
                "max_new_tokens": 32,
            })
            candidates.append({
                "uid": f"tc_pm_neg_{pm_r['pubid']}",
                "domain": "paired_unanswerable",
                "system_msg": sys_abs,
                "user_msg": f"Context:\n{other_ctxs[:1800]}\n\nQuestion: {pm_r['question']}",
                "gold": "Insufficient evidence to answer.",
                "fixed_completion": "Insufficient evidence to answer.",
                "max_new_tokens": 32,
            })
    except Exception:
        pass

    # Add counterfactual & unanswerable WP1 train items as deterministic teacher reference pairs
    unified = build_unified_suite(wp1_dir, seed=42)
    sys_wp1 = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
    for ep_it in unified["train"][: min(cap, 200)]:
        if "<evidence>" not in ep_it.prompt:
            continue
        ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
        q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
        if ep_it.task == "counterfactual" and ep_it.answer:
            candidates.append({
                "uid": f"tc_wp1_cf_{ep_it.uid}",
                "domain": "paired_answerable",
                "system_msg": sys_wp1,
                "user_msg": f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}",
                "fixed_completion": ep_it.answer,
            })
        elif ep_it.task == "unanswerable":
            candidates.append({
                "uid": f"tc_wp1_un_{ep_it.uid}",
                "domain": "paired_unanswerable",
                "system_msg": sys_wp1,
                "user_msg": f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}",
                "fixed_completion": "Insufficient evidence to answer.",
            })

    # Interleave domains round-robin so time-capped runs collect verified traces across all domains.
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_dom.setdefault(str(c.get("domain", "other")), []).append(c)
    interleaved: list[dict[str, Any]] = []
    max_len_dom = max((len(v) for v in by_dom.values()), default=0)
    for i_rr in range(max_len_dom):
        for dom_list in by_dom.values():
            if i_rr < len(dom_list):
                interleaved.append(dom_list[i_rr])
    candidates = interleaved

    written = 0
    kept_counts: dict[str, int] = {}
    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        with out_p.open("a", encoding="utf-8") as fh:
            for it in candidates:
                if guard.should_stop():
                    break
                if it["uid"] in seen_uids:
                    continue
                if "fixed_completion" in it:
                    row = {
                        "uid": it["uid"],
                        "domain": it["domain"],
                        "system_msg": it.get("system_msg"),
                        "user_msg": it["user_msg"],
                        "completion": it["fixed_completion"],
                    }
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                    seen_uids.add(it["uid"])
                    written += 1
                    kept_counts[it["domain"]] = kept_counts.get(it["domain"], 0) + 1
                    continue

                prompt_txt = _format_user(tok, it["user_msg"], system_msg=it.get("system_msg"))
                comp = _generate(model, tok, prompt_txt, device, max_new_tokens=int(it["max_new_tokens"]))
                if not comp:
                    continue
                dom = it["domain"]
                passed = False
                if dom in {"gsm8k", "math"}:
                    passed = grade_math_item(comp, str(it["gold"])) >= 1.0
                elif dom == "code":
                    passed = grade_code_item(comp, str(it["test_code"]), it.get("entry_point"), prompt_header=it.get("prompt_header"))["passed"] >= 1.0
                elif dom == "ifeval":
                    passed = grade_ifeval_item(comp, it["instruction_id_list"], it["kwargs"])["prompt_strict_acc"] >= 1.0
                elif dom == "paired_answerable":
                    passed = grade_pubmedqa_item(comp, str(it["gold"])) >= 1.0

                if passed:
                    row = {
                        "uid": it["uid"],
                        "domain": dom,
                        "system_msg": it.get("system_msg"),
                        "user_msg": it["user_msg"],
                        "completion": comp,
                    }
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                    fh.flush()
                    seen_uids.add(it["uid"])
                    written += 1
                    kept_counts[dom] = kept_counts.get(dom, 0) + 1

    print(json.dumps({"written": written, "kept_counts": kept_counts, "out_jsonl": str(out_p)}, indent=2))


if __name__ == "__main__":
    main()
