#!/usr/bin/env python3
"""Build leak-free, execution-verified Python RLVR pool on CPU (24/7 elitedesk friendly)."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

_WS_RE = re.compile(r"\s+")
_SOL_IMP_RE = re.compile(r"(?m)^\s*(?:from\s+solution\s+import\s+.*|import\s+solution.*)\n?")
_PYTEST_RE = re.compile(r"\bpytest\b")


def _norm_prefix(text: str, n_chars: int = 120) -> str:
    cleaned = _WS_RE.sub(" ", str(text or "").strip().lower())
    return hashlib.sha256(cleaned[:n_chars].encode("utf-8", errors="ignore")).hexdigest()


def _collect_code_guards(eval_dir: Path | None) -> tuple[set[str], set[str]]:
    prompt_hashes: set[str] = set()
    blocked_entries: set[str] = set()
    if eval_dir is None or not eval_dir.exists():
        return prompt_hashes, blocked_entries
    for fn in ("humaneval_plus_test.jsonl", "mbpp_test.jsonl"):
        p = eval_dir / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("prompt", "question", "problem"):
                val = r.get(k)
                if isinstance(val, str) and len(val.strip()) >= 12:
                    prompt_hashes.add(_norm_prefix(val))
            ep = r.get("entry_point")
            if isinstance(ep, str) and ep.strip():
                blocked_entries.add(ep.strip())
    return prompt_hashes, blocked_entries


def _extract_top_func_name(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    return funcs[-1] if funcs else None


def _extract_assert_lines(test_src: str, limit: int = 3) -> list[str]:
    out: list[str] = []
    for ln in test_src.splitlines():
        s = ln.strip()
        if s.startswith("assert "):
            out.append(s)
            if len(out) >= limit:
                break
    return out


def _clean_kodcode_test(test_src: str) -> str | None:
    src = _SOL_IMP_RE.sub("", str(test_src or "")).strip()
    if not src or _PYTEST_RE.search(src):
        return None
    if "def test_" in src:
        src += (
            "\n\nfor _cog_fn_name, _cog_fn_obj in list(globals().items()):\n"
            "    if _cog_fn_name.startswith('test_') and callable(_cog_fn_obj):\n"
            "        _cog_fn_obj()\n"
        )
    return src


def _verify_candidate(cand: dict[str, Any]) -> dict[str, Any] | None:
    code = cand["code"]
    test_code = cand["test_code"]
    ep = cand.get("entry_point")
    call_check = f"\ncheck({ep})\n" if (ep and "def check(" in test_code and f"check({ep})" not in test_code) else ""
    prog = f"from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n{code}\n\n{test_code}{call_check}"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", prog],
            timeout=3.0,
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", "")},
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return cand


def _iter_kodcode_candidates(
    prompt_hashes: set[str],
    blocked_entries: set[str],
    *,
    max_candidates: int,
) -> tuple[list[dict[str, Any]], int]:
    from datasets import load_dataset

    cands: list[dict[str, Any]] = []
    dropped = 0
    ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
    for idx, row in enumerate(ds):
        if len(cands) >= max_candidates:
            break
        prompt = str(row.get("question") or "").strip()
        code = str(row.get("solution") or "").strip()
        if not prompt or not code or len(code) > 2200:
            continue
        if _norm_prefix(prompt) in prompt_hashes:
            dropped += 1
            continue
        ep = _extract_top_func_name(code)
        if not ep or ep in blocked_entries:
            if ep in blocked_entries:
                dropped += 1
            continue
        test_code = _clean_kodcode_test(str(row.get("test") or ""))
        if not test_code:
            continue
        cands.append({
            "uid": f"kodcode_{row.get('question_id') or idx}",
            "task_id": str(row.get("question_id") or f"kodcode_{idx}"),
            "prompt": prompt,
            "code": code,
            "entry_point": ep,
            "test_list": _extract_assert_lines(test_code),
            "test_code": test_code,
            "source": "KodCode/KodCode-Light-RL-10K",
        })
    return cands, dropped


def _iter_leetcode_candidates(
    prompt_hashes: set[str],
    blocked_entries: set[str],
    *,
    max_candidates: int,
) -> tuple[list[dict[str, Any]], int]:
    from datasets import load_dataset

    cands: list[dict[str, Any]] = []
    dropped = 0
    ds = load_dataset("newfacade/LeetCodeDataset", split="train")
    for idx, row in enumerate(ds):
        if len(cands) >= max_candidates:
            break
        prompt = str(row.get("problem_description") or "").strip()
        starter = str(row.get("prompt") or "").strip()
        code = str(row.get("completion") or "").strip()
        test_code = str(row.get("test") or "").strip()
        ep = str(row.get("entry_point") or "").strip()
        if not prompt or not code or not test_code or not ep or len(code) > 2200:
            continue
        if _norm_prefix(prompt) in prompt_hashes or ep in blocked_entries or ep.split(".")[-1] in blocked_entries:
            dropped += 1
            continue
        try:
            ast.parse(f"{starter}\n{code}" if starter and "class Solution" not in code else code)
        except SyntaxError:
            continue
        cands.append({
            "uid": f"leetcode_{row.get('task_id') or idx}",
            "task_id": str(row.get("task_id") or f"leetcode_{idx}"),
            "prompt": f"{prompt}\nStarter:\n{row.get('starter_code') or ''}".strip(),
            "code": code,
            "entry_point": ep,
            "test_list": _extract_assert_lines(test_code),
            "test_code": test_code,
            "source": "newfacade/LeetCodeDataset",
        })
    return cands, dropped


def build_exec_code_rlvr_pool(
    *,
    eval_dir: Path | None,
    out_jsonl: Path,
    out_manifest: Path | None = None,
    target_rows: int = 2500,
    workers: int = 8,
) -> dict[str, Any]:
    prompt_hashes, blocked_entries = _collect_code_guards(eval_dir)
    max_cands = max(target_rows * 2, target_rows + 800)

    cands, dropped = _iter_kodcode_candidates(prompt_hashes, blocked_entries, max_candidates=max_cands)
    seen_uids = {c["uid"] for c in cands}

    verified: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for res in ex.map(_verify_candidate, cands, chunksize=16):
            if res is None:
                continue
            verified.append(res)
            src = str(res["source"])
            source_counts[src] = source_counts.get(src, 0) + 1
            if len(verified) >= target_rows:
                break

        if len(verified) < target_rows:
            rem = (target_rows - len(verified)) * 2
            lc_cands, lc_drop = _iter_leetcode_candidates(prompt_hashes, blocked_entries, max_candidates=rem)
            dropped += lc_drop
            lc_cands = [c for c in lc_cands if c["uid"] not in seen_uids]
            for res in ex.map(_verify_candidate, lc_cands, chunksize=16):
                if res is None:
                    continue
                verified.append(res)
                src = str(res["source"])
                source_counts[src] = source_counts.get(src, 0) + 1
                if len(verified) >= target_rows:
                    break

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in verified:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")

    manifest = {
        "verified_rows": len(verified),
        "target_rows": target_rows,
        "dropped_eval_collisions": dropped,
        "guarded_prompt_hashes": len(prompt_hashes),
        "blocked_entry_points": len(blocked_entries),
        "source_counts": source_counts,
        "out_jsonl": str(out_jsonl),
    }
    m_path = out_manifest if out_manifest is not None else out_jsonl.with_name("code_exec_manifest.json")
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=Path("~/data/cognitive-core/slot1_eval_ref"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b/code_exec_train_rlvr.jsonl"))
    parser.add_argument("--out-manifest", type=Path, default=None)
    parser.add_argument("--target-rows", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    manifest = build_exec_code_rlvr_pool(
        eval_dir=args.eval_dir.expanduser() if args.eval_dir else None,
        out_jsonl=args.out_jsonl.expanduser(),
        out_manifest=args.out_manifest.expanduser() if args.out_manifest else None,
        target_rows=args.target_rows,
        workers=args.workers,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
