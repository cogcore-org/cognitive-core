#!/usr/bin/env python3
"""LLM-as-a-Judge qualitative failure analyzer using Claude Code (e.g., deepseek-v4.1-flash)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

CATEGORIES = (
    "intended_fact_loss",
    "retrieval_miss",
    "over_abstention_or_label_bias",
    "truncation_or_too_terse",
    "reasoning_or_math_error",
    "format_or_parser_issue",
    "coding_logic_or_edge_case",
)

REGRESSION_STAGES = (
    "stage1_pruning",
    "stage2_wp2_rlvr",
    "both_parent_also_failed",
    "stage1_only",
)


def _read_samples(path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    by_task: dict[str, dict[int, dict[str, Any]]] = {}
    for line in path.expanduser().read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_task.setdefault(row["task"], {})[int(row["idx"])] = row
    return by_task


def _extract_json_block(text: str) -> dict[str, Any]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL)
    if fence:
        raw = fence.group(1)
    else:
        first = raw.find("{")
        last = raw.rfind("}")
        if first != -1 and last > first:
            raw = raw[first : last + 1]
    return json.loads(raw)


def _call_claude_judge(
    prompt: str, *, claude_bin: str, model: str, timeout_s: int = 120, max_retries: int = 3
) -> dict[str, Any]:
    env = os.environ.copy()
    env.pop("CLAUDECODE", None)
    cmd = [
        claude_bin,
        "-p",
        "--model",
        model,
        "--output-format",
        "text",
        "--tools",
        "",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--effort",
        "low",
    ]
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"claude CLI failed (exit={proc.returncode}): stderr={proc.stderr.strip()[:400]} stdout={proc.stdout.strip()[:400]}"
                )
            parsed = _extract_json_block(proc.stdout)
            parsed["_raw_stdout"] = proc.stdout[:4000]
            return parsed
        except (subprocess.TimeoutExpired, json.JSONDecodeError, RuntimeError) as exc:
            last_err = exc
            if attempt < max_retries:
                print(f"[Judge] Retry {attempt}/{max_retries - 1} after transient error: {exc}", flush=True)
    assert last_err is not None
    raise last_err


def _build_task_prompt(
    task: str,
    label: str,
    failures: list[dict[str, Any]],
    has_stage1: bool,
) -> str:
    compact_items: list[dict[str, Any]] = []
    for f in failures:
        p = f["parent"]
        c = f["candidate"]
        item: dict[str, Any] = {
            "idx": int(c["idx"]),
            "uid": c["uid"],
            "question": str(c["question"])[:320],
            "context_snippet": str(c.get("context_snippet", ""))[:220],
            "gold": str(c["gold"])[:180],
            "parent_score": float(p["score"]) if p else None,
            "parent_gen_tokens": int(p["gen_tokens"]) if p else None,
            "parent_pred": str(p["pred"])[:300] if p else None,
            "candidate_score": float(c["score"]),
            "candidate_gen_tokens": int(c["gen_tokens"]),
            "candidate_pred": str(c["pred"])[:320],
            "candidate_extra": c.get("extra", {}),
        }
        if has_stage1 and f.get("stage1") is not None:
            s1 = f["stage1"]
            item["stage1_score"] = float(s1["score"])
            item["stage1_gen_tokens"] = int(s1["gen_tokens"])
            item["stage1_pred"] = str(s1["pred"])[:250]
        compact_items.append(item)

    stage_rule = (
        'Use "stage1_pruning" if parent succeeded (or scored higher) and stage1 already dropped without Stage 2 recovering; '
        '"stage2_wp2_rlvr" if stage1 matched/beat parent but candidate (Stage 2) dropped; '
        '"both_parent_also_failed" if parent also scored < 1.0.'
        if has_stage1
        else 'Use "stage1_only" if candidate regressed vs parent, or "both_parent_also_failed" if parent also scored < 1.0.'
    )

    schema_note = {
        "task_summary": "2-3 concise sentences summarizing the dominant failure pattern on this benchmark and the concrete engineering fix.",
        "items": [
            {
                "idx": 0,
                "regression_stage": " | ".join(REGRESSION_STAGES),
                "category": " | ".join(CATEGORIES),
                "root_cause": "1-2 concise sentences explaining WHY the candidate failed vs parent/gold.",
                "short_quote": "<=120 chars verbatim quote from candidate_pred or retrieved titles showing the failure.",
            }
        ],
    }

    return (
        f"You are a senior ML evaluator diagnosing failures of `{label}` vs its unpruned parent on benchmark `{task}`.\n"
        f"Context: Cognitive Core strips factual MLP neurons from a parent LLM and adds external DB retrieval + recurrent loops + RLVR.\n"
        f"Analyze EVERY item in the JSON list below. Return ONLY valid JSON matching this exact schema (no extra commentary):\n"
        f"{json.dumps(schema_note, indent=2)}\n\n"
        f"Allowed categories:\n"
        f"- intended_fact_loss: closed-book factual knowledge (e.g., ARC science facts) intentionally stripped with no retrieval context.\n"
        f"- retrieval_miss: open-book task (like mmlu_redux_openbook) where retrieved titles/evidence_snippet missed the needed fact.\n"
        f"- over_abstention_or_label_bias: abstained unnecessarily OR shifted yes/no/maybe calibration (e.g., always saying maybe/no in PubMedQA).\n"
        f"- truncation_or_too_terse: output stopped too early, lacked reasoning steps, or hit token truncation before reaching final answer.\n"
        f"- reasoning_or_math_error: arithmetic mistake, wrong formula, or flawed multi-step deduction.\n"
        f"- format_or_parser_issue: right idea/answer but failed strict formatting (e.g., missing ####, \\boxed{{}}, code fence, option letter).\n"
        f"- coding_logic_or_edge_case: valid Python syntax (`syntax_ok: true`) that fails edge cases, wrong algorithm, or incomplete implementation.\n\n"
        f"Regression stage rules: {stage_rule}\n\n"
        f"Items to diagnose ({len(compact_items)} items):\n"
        f"{json.dumps(compact_items, ensure_ascii=True, indent=2)}\n"
    )


def run_judge(args: argparse.Namespace) -> None:
    parent_by_task = _read_samples(args.parent)
    cand_by_task = _read_samples(args.candidate)
    s1_by_task = _read_samples(args.stage1) if args.stage1 else {}
    has_stage1 = bool(args.stage1)

    out_p = args.out_json.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        try:
            report: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
    else:
        report = {}
    report.setdefault("label", args.label)
    report["judge_model"] = args.model
    report["parent_path"] = str(args.parent)
    report["stage1_path"] = str(args.stage1) if args.stage1 else None
    report["candidate_path"] = str(args.candidate)
    report.setdefault("tasks", {})

    batch_size = max(1, int(args.batch_size))
    tasks_allow = {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    for task, cand_items in cand_by_task.items():
        if tasks_allow is not None and task not in tasks_allow:
            continue
        existing_task = report["tasks"].get(task)
        if existing_task:
            target_items = existing_task.get("n_failed", 0)
            if args.max_failures_per_task:
                target_items = min(target_items, args.max_failures_per_task)
            if existing_task.get("n_failed", -1) == 0 or len(existing_task.get("items", [])) >= target_items > 0:
                print(f"[Judge] Skipping already-completed task {task} in {out_p.name}", flush=True)
                continue

        p_items = parent_by_task.get(task, {})
        s1_items = s1_by_task.get(task, {})
        n_total = len(cand_items)
        cand_mean = sum(float(v["score"]) for v in cand_items.values()) / max(1, n_total)
        parent_mean = sum(float(p_items[k]["score"]) for k in cand_items if k in p_items) / max(1, n_total)
        s1_mean = (
            sum(float(s1_items[k]["score"]) for k in cand_items if k in s1_items) / max(1, n_total)
            if has_stage1
            else None
        )

        failures: list[dict[str, Any]] = []
        for idx in sorted(cand_items.keys()):
            c = cand_items[idx]
            if float(c["score"]) < 1.0:
                failures.append({
                    "parent": p_items.get(idx),
                    "stage1": s1_items.get(idx) if has_stage1 else None,
                    "candidate": c,
                })

        task_rec: dict[str, Any] = {
            "n_total": n_total,
            "n_failed": len(failures),
            "parent_mean": round(parent_mean, 4),
            "stage1_mean": round(s1_mean, 4) if s1_mean is not None else None,
            "candidate_mean": round(cand_mean, 4),
            "regressions_vs_parent": sum(
                1 for f in failures if f["parent"] is not None and float(f["parent"]["score"]) > float(f["candidate"]["score"])
            ),
            "category_counts": {},
            "stage_counts": {},
            "task_summary": "",
            "items": [],
        }

        if args.max_failures_per_task and len(failures) > args.max_failures_per_task:
            # Prioritize clear regressions vs parent first, then evenly sample remaining failures
            regs = [f for f in failures if f["parent"] is not None and float(f["parent"]["score"]) > float(f["candidate"]["score"])]
            others = [f for f in failures if f not in regs]
            failures = (regs + others)[: args.max_failures_per_task]

        if failures:
            all_judged_items: list[dict[str, Any]] = []
            summaries: list[str] = []
            for start in range(0, len(failures), batch_size):
                chunk = failures[start : start + batch_size]
                prompt = _build_task_prompt(task, args.label, chunk, has_stage1=has_stage1)
                print(
                    f"[Judge] {args.label} | {task}: judging items {start + 1}-{start + len(chunk)} of {len(failures)} via {args.model}...",
                    flush=True,
                )
                try:
                    judged = _call_claude_judge(prompt, claude_bin=args.claude_bin, model=args.model, timeout_s=args.timeout_s)
                    all_judged_items.extend(judged.get("items", []))
                    if judged.get("task_summary"):
                        summaries.append(str(judged["task_summary"]).strip())
                except (subprocess.TimeoutExpired, json.JSONDecodeError, RuntimeError) as exc:
                    print(f"[Judge] Warning: skipping batch {start + 1}-{start + len(chunk)} on {task} after retries: {exc}", flush=True)
            task_rec["task_summary"] = " ".join(summaries)

            # Index metadata back onto judged items for self-contained reporting
            by_idx = {int(f["candidate"]["idx"]): f for f in failures}
            enriched_items: list[dict[str, Any]] = []
            cat_ctr: Counter[str] = Counter()
            stg_ctr: Counter[str] = Counter()
            for ji in all_judged_items:
                idx = int(ji["idx"])
                cat = str(ji.get("category", "reasoning_or_math_error"))
                stg = str(ji.get("regression_stage", "stage1_only"))
                cat_ctr[cat] += 1
                stg_ctr[stg] += 1
                src = by_idx.get(idx, {})
                c_src = src.get("candidate", {})
                p_src = src.get("parent")
                s1_src = src.get("stage1")
                enriched_items.append({
                    **ji,
                    "uid": c_src.get("uid", f"{task}_{idx}"),
                    "question": str(c_src.get("question", ""))[:320],
                    "gold": str(c_src.get("gold", ""))[:180],
                    "parent_score": p_src.get("score") if p_src else None,
                    "stage1_score": s1_src.get("score") if s1_src else None,
                    "candidate_score": c_src.get("score"),
                    "parent_tokens": p_src.get("gen_tokens") if p_src else None,
                    "candidate_tokens": c_src.get("gen_tokens"),
                })
            task_rec["items"] = enriched_items
            task_rec["category_counts"] = dict(cat_ctr.most_common())
            task_rec["stage_counts"] = dict(stg_ctr.most_common())
        else:
            task_rec["task_summary"] = "100% pass rate on sampled subset; no failures to diagnose."

        report["tasks"][task] = task_rec
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[Judge] Saved {out_p}", flush=True)


def compile_markdown(judge_paths: list[Path], out_md: Path) -> None:
    lines: list[str] = [
        "# Cognitive Core Qualitative Failure Analysis (LLM-as-a-Judge)",
        "",
        "Automated failure classification generated via Claude Code (`deepseek-v4.1-flash`) on `n=40–60` evaluation subsets with prioritized regressions judged per task.",
        "",
    ]
    for jp in judge_paths:
        data = json.loads(jp.expanduser().read_text(encoding="utf-8"))
        lines.extend([
            f"## {data['label']} (Judge: `{data['judge_model']}`)",
            "",
            "| Benchmark | Sample Score (Parent → S1 → Cand) | Failures | Regressions vs Parent | Top Failure Categories | Dominant Stage |",
            "| :--- | :---: | :---: | :---: | :--- | :--- |",
        ])
        for task, rec in data["tasks"].items():
            s1_str = f" → `{rec['stage1_mean']:.2f}`" if rec["stage1_mean"] is not None else ""
            traj = f"`{rec['parent_mean']:.2f}`{s1_str} → `{rec['candidate_mean']:.2f}`"
            cats = ", ".join(f"`{k}` ({v})" for k, v in rec.get("category_counts", {}).items()) or "—"
            stgs = ", ".join(f"`{k}` ({v})" for k, v in rec.get("stage_counts", {}).items()) or "—"
            lines.append(
                f"| `{task}` | {traj} | {rec['n_failed']}/{rec['n_total']} | {rec['regressions_vs_parent']} | {cats} | {stgs} |"
            )
        lines.append("")
        for task, rec in data["tasks"].items():
            lines.append(f"### `{task}` — Diagnosis & Concrete Examples")
            lines.append(f"- **Summary:** {rec.get('task_summary', '')}")
            # Prioritize regressions vs parent first
            ex_list = sorted(
                rec.get("items", []),
                key=lambda x: (0 if (x.get("parent_score") or 0) > (x.get("candidate_score") or 0) else 1, int(x.get("idx", 0))),
            )[:2]
            for ex in ex_list:
                lines.append(
                    f"- **Example `idx={ex['idx']}`** (`parent={ex.get('parent_score')}`, "
                    + (f"`s1={ex.get('stage1_score')}`, " if ex.get("stage1_score") is not None else "")
                    + f"`cand={ex.get('candidate_score')}`, `{ex.get('category')}`, `{ex.get('regression_stage')}`): "
                    + f"{ex.get('root_cause', '')} Quote: `{ex.get('short_quote', '')}`"
                )
            lines.append("")

    out_p = out_md.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Compile] Wrote {out_p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=None)
    parser.add_argument("--stage1", type=Path, default=None)
    parser.add_argument("--candidate", type=Path, default=None)
    parser.add_argument("--label", type=str, default="CogCore")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--model", type=str, default="deepseek-v4.1-flash")
    parser.add_argument("--claude-bin", type=str, default=str(Path("~/.local/bin/claude").expanduser()))
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--tasks", type=str, default=None, help="Optional comma-separated task allowlist.")
    parser.add_argument("--max-failures-per-task", type=int, default=12, help="Max failed items judged per task (0 = unlimited).")
    parser.add_argument("--timeout-s", type=int, default=120)
    parser.add_argument("--compile-report", type=Path, nargs="*", default=None)
    parser.add_argument("--out-md", type=Path, default=Path("docs/qualitative_judge_report.md"))
    args = parser.parse_args()

    if args.compile_report:
        compile_markdown(args.compile_report, args.out_md)
        return
    if not (args.parent and args.candidate and args.out_json):
        parser.error("--parent, --candidate, and --out-json are required unless using --compile-report")
    run_judge(args)


if __name__ == "__main__":
    main()
