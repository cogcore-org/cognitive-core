#!/usr/bin/env python3
"""Generate on-policy verifier-filtered Qwen3.5-9B teacher trajectories on TRAIN-ONLY slices."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from build_stage2_v2_dataset import collect_eval_hashes, norm_prefix_hash
from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.four_pillar import _extract_last_boxed, grade_code_item, grade_ifeval_item, grade_math_item
from slot2_instruct_wp2_multidomain_rlvr import _format_chat, _read_jsonl

_TYPING_HDR = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"


def _blocked_code_entries(slot1_dir: Path) -> set[str]:
    blocked: set[str] = set()
    for fn in ("humaneval_plus_test.jsonl", "mbpp_test.jsonl"):
        for r in _read_jsonl(slot1_dir / fn):
            ep = r.get("entry_point")
            if isinstance(ep, str) and ep.strip():
                blocked.add(ep.strip())
    return blocked


def _build_tasks(
    slot1_dir: Path,
    extra_code_jsonl: Path | None,
    *,
    max_extra_code: int = 1000,
    max_numina_math: int = 700,
) -> tuple[list[dict[str, Any]], int]:
    eval_hashes = collect_eval_hashes(slot1_dir)
    blocked_eps = _blocked_code_entries(slot1_dir)
    tasks: list[dict[str, Any]] = []
    collisions = 0

    # 1. Train-only IFEval prompts (up to 500)
    for idx, r in enumerate(_read_jsonl(slot1_dir / "ifeval_train_rlvr.jsonl", 500)):
        prm = str(r.get("prompt") or "").strip()
        if not prm or norm_prefix_hash(prm) in eval_hashes:
            if norm_prefix_hash(prm) in eval_hashes:
                collisions += 1
            continue
        tasks.append({
            "uid": str(r.get("uid") or f"rft_ifeval_{idx}"),
            "domain": "rft_ifeval",
            "user_msg": prm,
            "max_new_tokens": 448,
            "meta": {
                "instruction_id_list": r.get("instruction_id_list") or [],
                "kwargs": r.get("kwargs") or [],
            },
        })

    # 2. Train-only Python Code (MBPP train 400 + verified KodCode up to max_extra_code), 50/50 HumanEval & MBPP format
    code_rows = _read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 400)
    if extra_code_jsonl is not None and extra_code_jsonl.exists():
        code_rows.extend(_read_jsonl(extra_code_jsonl, max_extra_code))
    for idx, r in enumerate(code_rows):
        raw_p = str(r.get("prompt") or "").strip()
        ep = r.get("entry_point")
        if not raw_p or norm_prefix_hash(raw_p) in eval_hashes or (ep and str(ep) in blocked_eps):
            collisions += 1
            continue
        code_src = str(r.get("code") or "")
        if ep and f"def {ep}" in code_src and idx % 2 == 0:
            sig_line = next((ln for ln in code_src.splitlines() if ln.strip().startswith(f"def {ep}")), f"def {ep}():")
            he_prompt = f"{_TYPING_HDR}\n{sig_line}\n    \"\"\"{raw_p}\"\"\"\n"
            user_msg = f"Write clean Python code to solve the following task. Keep imports and output inside ```python``` fences.\n{he_prompt}"
        else:
            sample_t = (r.get("test_list") or [""])[0]
            user_msg = f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {raw_p}\nExample test: {sample_t}"
        tasks.append({
            "uid": f"rft_code_{r.get('uid') or idx}",
            "domain": "rft_code",
            "user_msg": user_msg,
            "max_new_tokens": 384,
            "meta": {
                "test_code": str(r.get("test_code") or ""),
                "entry_point": ep,
            },
        })

    # 3. Train-only MATH (math_train_rlvr 500 + NuminaMath boxed up to max_numina_math)
    for idx, r in enumerate(_read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 500)):
        prob = str(r.get("problem") or "").strip()
        ans = str(r.get("answer") or "").strip()
        if not prob or not ans or norm_prefix_hash(prob) in eval_hashes:
            if prob and norm_prefix_hash(prob) in eval_hashes:
                collisions += 1
            continue
        tasks.append({
            "uid": f"rft_math_tr_{r.get('uid') or idx}",
            "domain": "rft_math",
            "user_msg": f"Solve step-by-step concisely and put your final answer inside \\boxed{{}}.\nProblem: {prob}",
            "max_new_tokens": 768,
            "meta": {"answer": ans},
        })

    numina_added = 0
    corpus_path = slot1_dir / "distill_corpus_v2.jsonl"
    if corpus_path.exists():
        for idx, r in enumerate(_read_jsonl(corpus_path)):
            if numina_added >= max_numina_math:
                break
            if r.get("domain") != "numina_math":
                continue
            u_msg = str(r.get("user_msg") or "").strip()
            boxed = _extract_last_boxed(str(r.get("completion") or ""))
            if not u_msg or boxed is None:
                continue
            if norm_prefix_hash(u_msg) in eval_hashes:
                collisions += 1
                continue
            tasks.append({
                "uid": f"rft_math_numina_{idx}",
                "domain": "rft_math",
                "user_msg": u_msg,
                "max_new_tokens": 768,
                "meta": {"answer": f"\\boxed{{{boxed}}}"},
            })
            numina_added += 1

    return tasks, collisions


def _verify_prediction(task: dict[str, Any], pred: str) -> bool:
    dom = task["domain"]
    meta = task["meta"]
    if dom == "rft_ifeval":
        g = grade_ifeval_item(pred, meta["instruction_id_list"], meta["kwargs"])
        return float(g["prompt_strict_acc"]) >= 1.0
    if dom == "rft_code":
        g = grade_code_item(pred, meta["test_code"], meta["entry_point"], prompt_header=_TYPING_HDR)
        return float(g["passed"]) >= 1.0
    if dom == "rft_math":
        return len(pred) <= 2800 and grade_math_item(pred, meta["answer"]) >= 1.0
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=str, default=str(Path("~/llm/models/cognitive-core/qwen3.5_9b_text").expanduser()))
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--extra-code-jsonl", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--domains", type=str, default="rft_ifeval,rft_code,rft_math")
    parser.add_argument("--max-numina-math", type=int, default=700)
    parser.add_argument("--max-extra-code", type=int, default=1000)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--skip-first", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-wall-minutes", type=float, default=95.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    seed_everything(42)
    slot1_dir = args.slot1_dir.expanduser()
    extra_code = args.extra_code_jsonl.expanduser() if args.extra_code_jsonl else None
    out_jsonl = args.out_jsonl.expanduser()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    done_uids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if out_jsonl.exists():
        existing_rows = _read_jsonl(out_jsonl)
        done_uids = {str(r.get("uid")) for r in existing_rows if r.get("uid")}

    all_tasks, collisions = _build_tasks(
        slot1_dir,
        extra_code,
        max_extra_code=int(args.max_extra_code),
        max_numina_math=int(args.max_numina_math),
    )
    allow_doms = {d.strip() for d in str(args.domains or "").split(",") if d.strip()}
    skip_n = max(0, int(args.skip_first))
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for t in all_tasks:
        d = t["domain"]
        if not allow_doms or d in allow_doms:
            by_dom.setdefault(d, []).append(t)
    pending: list[dict[str, Any]] = []
    filtered_by_dom: dict[str, list[dict[str, Any]]] = {}
    for d, d_list in by_dom.items():
        sliced = [t for t in d_list[skip_n:] if t["uid"] not in done_uids]
        if sliced:
            filtered_by_dom[d] = sliced
            pending.extend(sliced)
    print(f"[TeacherRFT] total={len(all_tasks)} already_done={len(done_uids)} skip_first={skip_n} pending={len(pending)} collisions_blocked={collisions}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dev = "cuda:0" if device.type == "cuda" else None
    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        local_files_only=True,
        device_map=load_dev,
    ).eval()

    attempted: dict[str, int] = {}
    verified: dict[str, int] = {}
    for er in existing_rows:
        d = str(er.get("domain") or "")
        verified[d] = verified.get(d, 0) + 1
    t0 = time.perf_counter()

    by_dom = filtered_by_dom

    stop_reason: str | None = None
    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for dom, dom_tasks in by_dom.items():
                bs = max(1, int(args.batch_size))
                for start in range(0, len(dom_tasks), bs):
                    if guard.should_stop():
                        break
                    batch = dom_tasks[start : start + bs]
                    max_tok = int(batch[0]["max_new_tokens"])
                    prompts = [_format_chat(tok, item["user_msg"]) for item in batch]
                    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
                    inp_len = int(enc["input_ids"].shape[1])
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        seqs = model.generate(
                            **enc,
                            do_sample=False,
                            max_new_tokens=max_tok,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                    for b_i, item in enumerate(batch):
                        attempted[dom] = attempted.get(dom, 0) + 1
                        txt = tok.decode(seqs[b_i, inp_len:], skip_special_tokens=True).strip()
                        if "</think>" in txt:
                            txt = txt.split("</think>", 1)[-1].strip()
                        if txt and _verify_prediction(item, txt):
                            verified[dom] = verified.get(dom, 0) + 1
                            rec = {
                                "uid": item["uid"],
                                "domain": dom,
                                "system_msg": None,
                                "user_msg": item["user_msg"],
                                "completion": txt,
                                "raw_prompt": None,
                            }
                            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    fh.flush()
                    if (start // bs + 1) % 25 == 0 or start + bs >= len(dom_tasks):
                        att_d = attempted.get(dom, 0)
                        ver_d = verified.get(dom, 0)
                        print(f"[TeacherRFT] dom={dom} processed={start + len(batch)}/{len(dom_tasks)} verified={ver_d}/{att_d} elapsed={time.perf_counter() - t0:.0f}s", flush=True)
                if guard.should_stop():
                    break
        stop_reason = guard.stop_reason()

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pass_rates = {
        d: round(verified.get(d, 0) / max(1, attempted.get(d, 0)), 4)
        for d in sorted(set(attempted) | set(verified))
    }
    manifest = {
        "model_id": args.model_id,
        "out_jsonl": str(out_jsonl),
        "verified_rows": sum(verified.values()),
        "attempted_this_run": attempted,
        "verified_total_by_domain": verified,
        "pass_rates_this_run": pass_rates,
        "eval_collisions_blocked": collisions,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stop_reason": stop_reason,
    }
    if args.manifest_path is not None:
        manifest_path = args.manifest_path.expanduser()
    elif out_jsonl.name == "teacher_rft_qwen35_9b.jsonl":
        manifest_path = out_jsonl.with_name("teacher_rft_manifest.json")
    else:
        manifest_path = out_jsonl.with_name(f"{out_jsonl.stem}_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
