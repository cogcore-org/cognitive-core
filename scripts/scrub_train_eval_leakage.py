#!/usr/bin/env python3
"""Audit and atomically scrub train-eval prompt/question leakage across all training JSONLs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_WS_RE = re.compile(r"\s+")
_EVAL_QUESTION_KEYS = ("question", "prompt", "problem", "narrative", "query")
_TRAIN_TEXT_KEYS = ("user_msg", "raw_prompt", "question", "prompt", "problem", "text")
_NON_EVAL_TAGS = ("wiki_stream_chunks", "general_instruct_replay", "distill_corpus", "teacher_cot", "_train")


def _norm(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "").strip().lower())


class EvalLeakFilter:
    """Fast exact + 80-char substring collision filter against benchmark evaluation splits."""

    def __init__(self, eval_prefixes: list[str] | set[str]) -> None:
        self._shingle_map: dict[str, list[str]] = {}
        self._short_prefixes: list[str] = []
        seen: set[str] = set()
        for raw in eval_prefixes:
            ek = _norm(raw)[:80]
            if len(ek) < 50 or ek in seen:
                continue
            seen.add(ek)
            words = ek.split()
            if len(words) >= 7:
                anchor = " ".join(words[1:6])
                self._shingle_map.setdefault(anchor, []).append(ek)
            else:
                self._short_prefixes.append(ek)
        self.num_keys = len(seen)

    @classmethod
    def from_eval_dir(cls, eval_dir: Path) -> "EvalLeakFilter":
        prefixes: set[str] = set()
        if not eval_dir.exists():
            return cls(prefixes)
        for p in sorted(eval_dir.glob("*.jsonl")):
            if any(tok in p.name for tok in _NON_EVAL_TAGS):
                continue
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for key in _EVAL_QUESTION_KEYS:
                        val = _norm(row.get(key, ""))
                        if len(val) >= 50:
                            prefixes.add(val[:80])
        return cls(prefixes)

    def contains_leak(self, text: str) -> bool:
        if self.num_keys == 0:
            return False
        nt = _norm(text)
        if len(nt) < 50:
            return False
        for ek in self._short_prefixes:
            if ek in nt:
                return True
        if self._shingle_map:
            words = nt.split()
            for i in range(0, max(0, len(words) - 4)):
                sh = " ".join(words[i : i + 5])
                cands = self._shingle_map.get(sh)
                if cands:
                    for ek in cands:
                        if ek in nt:
                            return True
        return False


def default_eval_files(slot1_dir: Path, bake_dir: Path) -> list[Path]:
    files: list[Path] = []
    if slot1_dir.exists():
        for p in sorted(slot1_dir.glob("*.jsonl")):
            if any(tag in p.name for tag in _NON_EVAL_TAGS):
                continue
            files.append(p)
    for name in ("2wiki_val.jsonl", "gsm8k_test.jsonl", "triviaqa_val.jsonl"):
        p = bake_dir / name
        if p.exists():
            files.append(p)
    return files


def default_train_files(slot2_dir: Path, slot1_dir: Path, bake_dir: Path) -> list[Path]:
    cands = [
        slot2_dir / "stage2_v2_sft.jsonl",
        slot2_dir / "teacher_rft_qwen35_9b.jsonl",
        slot2_dir / "code_exec_train_rlvr.jsonl",
        slot1_dir / "distill_corpus_v2.jsonl",
        slot1_dir / "math_train_rlvr.jsonl",
        slot1_dir / "mbpp_train_rlvr.jsonl",
        slot1_dir / "ifeval_train_rlvr.jsonl",
        slot1_dir / "tool_use_train_rlvr.jsonl",
        slot1_dir / "general_instruct_replay.jsonl",
        bake_dir / "gsm8k_train.jsonl",
    ]
    return [p for p in cands if p.exists()]


def build_eval_index(eval_files: list[Path]) -> tuple[dict[str, set[str]], EvalLeakFilter]:
    exact_by_file: dict[str, set[str]] = {}
    all_prefixes80: set[str] = set()
    for ef in eval_files:
        if not ef.exists():
            continue
        exact_s: set[str] = set()
        with ef.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                for k in _EVAL_QUESTION_KEYS:
                    v = _norm(row.get(k, ""))
                    if len(v) >= 25:
                        exact_s.add(v[:160])
                    if len(v) >= 50:
                        all_prefixes80.add(v[:80])
        exact_by_file[ef.name] = exact_s
    return exact_by_file, EvalLeakFilter(all_prefixes80)


def audit_and_scrub(
    train_files: list[Path],
    eval_files: list[Path],
    *,
    scrub: bool = False,
) -> dict[str, Any]:
    """Audit all train_files against eval_files; if scrub=True, atomically remove leaked rows."""
    exact_by_file, sub_filter = build_eval_index(eval_files)
    exact_union: set[str] = set()
    for s in exact_by_file.values():
        exact_union.update(s)

    file_reports: list[dict[str, Any]] = []
    total_exact_hits = 0
    total_substr_hits = 0
    total_removed = 0

    for tf in train_files:
        if not tf.exists():
            continue
        kept_lines: list[str] = []
        rows_before = 0
        exact_hits = 0
        substr_hits = 0
        removed_here = 0

        with tf.open("r", encoding="utf-8", errors="ignore") as fh:
            for raw_line in fh:
                if not raw_line.strip():
                    continue
                rows_before += 1
                row = json.loads(raw_line)
                vals = [_norm(row.get(k, "")) for k in _TRAIN_TEXT_KEYS if row.get(k)]
                is_exact = any(v[:160] in exact_union for v in vals if len(v) >= 25)
                is_sub = any(sub_filter.contains_leak(v) for v in vals if len(v) >= 50)
                if is_exact:
                    exact_hits += 1
                if is_sub:
                    substr_hits += 1
                if is_exact or is_sub:
                    removed_here += 1
                else:
                    kept_lines.append(raw_line if raw_line.endswith("\n") else f"{raw_line}\n")

        if scrub and removed_here > 0:
            tmp_p = tf.with_suffix(".jsonl.tmp")
            with tmp_p.open("w", encoding="utf-8") as out_fh:
                out_fh.writelines(kept_lines)
            tmp_p.replace(tf)

        total_exact_hits += exact_hits
        total_substr_hits += substr_hits
        total_removed += removed_here
        file_reports.append({
            "file": str(tf),
            "rows_before": rows_before,
            "rows_after": len(kept_lines) if scrub else rows_before,
            "removed": removed_here,
            "exact_hits": exact_hits,
            "substr80_hits": substr_hits,
        })

    return {
        "eval_files_checked": len(eval_files),
        "exact_prefixes_160": len(exact_union),
        "substr80_filter_keys": sub_filter.num_keys,
        "scrubbed": bool(scrub),
        "total_exact_hits": total_exact_hits,
        "total_substr_hits": total_substr_hits,
        "total_removed": total_removed,
        "files": file_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot2-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b"))
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--out-report", type=Path, default=Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b/leakage_audit_report.json"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--scrub-in-place", action="store_true")
    args = parser.parse_args()

    slot2_dir = args.slot2_dir.expanduser()
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    eval_files = default_eval_files(slot1_dir, bake_dir)
    train_files = default_train_files(slot2_dir, slot1_dir, bake_dir)

    report = audit_and_scrub(train_files, eval_files, scrub=args.scrub_in_place)
    if args.scrub_in_place and args.out_report is not None:
        out_p = args.out_report.expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2), flush=True)
    if args.check_only and (report["total_exact_hits"] > 0 or report["total_substr_hits"] > 0):
        sys.exit(1)


if __name__ == "__main__":
    main()
