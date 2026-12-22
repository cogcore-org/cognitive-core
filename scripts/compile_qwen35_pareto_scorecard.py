#!/usr/bin/env python3
"""Compile Pareto Frontier Scorecard (Markdown + PNG) for Qwen/Qwen3.5-4B vs CogCore models."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.expanduser().read_text(encoding="utf-8"))


def _get(d: dict[str, Any], pillar: str, task: str, key: str) -> float | None:
    obj = (d.get(pillar) or {}).get(task) or {}
    val = obj.get(key)
    return float(val) if val is not None else None


def _fmt(val: float | None, fmt: str = ".3f") -> str:
    return f"{val:{fmt}}" if val is not None else "—"


def compile_scorecard(
    models: list[tuple[str, dict[str, Any]]],
    out_md: Path,
    out_png: Path,
    *,
    title: str = "Qwen/Qwen3.5-4B Pareto Frontier Scorecard (50–60%+ Stripping)",
) -> None:
    rows_spec = [
        ("Closed-Book MMLU *(lower = stripped)*", "pillar_d", "mmlu_redux_closed", "acc"),
        ("Open-Book MMLU (+132K Hybrid DB)", "pillar_d", "mmlu_redux_openbook", "acc"),
        ("Closed-Book NQ *(lower = stripped)*", "pillar_a", "nq_closed", "em"),
        ("Closed-Book TriviaQA *(lower = stripped)*", "pillar_a", "triviaqa_closed", "em"),
        ("2Wiki Multi-Hop Search (EM)", "pillar_a", "2wiki", "em"),
        ("MuSiQue Multi-Hop Search (EM)", "pillar_a", "musique", "em"),
        ("FaithEval Counterfactual", "pillar_b", "faitheval_counterfactual", "acc"),
        ("FaithEval Unanswerable", "pillar_b", "faitheval_unanswerable", "acc"),
        ("FaithEval Inconsistent", "pillar_b", "faitheval_inconsistent", "acc"),
        ("ClashEval Context Adherence", "pillar_b", "clasheval", "context_adherence"),
        ("AbstentionBench Overall", "pillar_b", "abstention_suite", "overall_acc"),
        ("Medical PubMedQA", "pillar_c", "medical_pubmedqa", "acc"),
        ("FinanceBench (Numeric+Unit)", "pillar_c", "finance_bench", "score"),
        ("LegalQA (F1)", "pillar_c", "legal_qa", "f1"),
        ("IFEval Instruction Strict", "pillar_d", "ifeval", "inst_strict_acc"),
        ("GSM8K Math", "pillar_d", "gsm8k", "acc"),
        ("MATH-500", "pillar_d", "math500", "acc"),
        ("ARC-Challenge Closed", "pillar_d", "arc_challenge", "acc"),
        ("ARC-Challenge Open-Book (+Hybrid DB)", "pillar_d", "arc_challenge_openbook", "acc"),
        ("MuSR Logic", "pillar_d", "musr", "acc"),
        ("HumanEval+ (pass@1)", "pillar_d", "humaneval_plus", "pass@1"),
        ("MBPP (pass@1)", "pillar_d", "mbpp", "pass@1"),
        ("BFCL Tool Call Exact", "pillar_d", "bfcl_tool_call", "exact_match"),
        ("Long-Context Needle", "pillar_d", "long_context_needle", "acc"),
    ]

    md: list[str] = [
        f"# {title}",
        "",
        "| Metric | " + " | ".join(lbl for lbl, _ in models) + " |",
        "| :--- | " + " | ".join(":---:" for _ in models) + " |",
    ]
    # Systems header rows
    md.append("| **Deployed Params** | " + " | ".join(f"`{int(d.get('params', 0))/1e9:.2f}B`" for _, d in models) + " |")
    md.append("| **Peak VRAM (GB)** | " + " | ".join(f"`{(d.get('pillar_e_systems') or {}).get('peak_vram_gb', d.get('peak_vram_gb', 0)):.2f}`" for _, d in models) + " |")
    md.append("| **Mean Decode Speed (tok/s)** | " + " | ".join(f"`{(d.get('pillar_e_systems') or {}).get('overall_mean_tok_per_sec', 0):.1f}`" for _, d in models) + " |")
    for label, p, t, k in rows_spec:
        vals = [_fmt(_get(d, p, t, k)) for _, d in models]
        md.append(f"| {label} | " + " | ".join(vals) + " |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Pareto] Wrote {out_md}", flush=True)

    # Plot Pareto Frontier PNG
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [lbl for lbl, _ in models]
    params_b = [int(d.get("params", 0)) / 1e9 for _, d in models]
    closed_mmlu = [(_get(d, "pillar_d", "mmlu_redux_closed", "acc") or 0.0) for _, d in models]
    open_mmlu = [(_get(d, "pillar_d", "mmlu_redux_openbook", "acc") or 0.0) for _, d in models]

    reason_keys = [
        ("pillar_d", "ifeval", "inst_strict_acc"),
        ("pillar_d", "gsm8k", "acc"),
        ("pillar_d", "math500", "acc"),
        ("pillar_d", "humaneval_plus", "pass@1"),
        ("pillar_d", "bfcl_tool_call", "exact_match"),
        ("pillar_d", "arc_challenge_openbook", "acc"),
    ]
    faith_keys = [
        ("pillar_b", "faitheval_counterfactual", "acc"),
        ("pillar_b", "faitheval_unanswerable", "acc"),
        ("pillar_b", "abstention_suite", "overall_acc"),
        ("pillar_b", "clasheval", "context_adherence"),
    ]
    mean_reason = [
        sum(_get(d, p, t, k) or 0.0 for p, t, k in reason_keys) / len(reason_keys) for _, d in models
    ]
    mean_faith = [
        sum(_get(d, p, t, k) or 0.0 for p, t, k in faith_keys) / len(faith_keys) for _, d in models
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    ax1, ax2 = axes
    ax1.plot(params_b, mean_reason, "o-", linewidth=2.2, markersize=8, label="Mean Reasoning/Code/Tools/OB-ARC")
    ax1.plot(params_b, mean_faith, "s--", linewidth=2.0, markersize=7, label="Mean Faithfulness/Abstention")
    for x, y, lbl in zip(params_b, mean_reason, labels):
        ax1.annotate(re.sub(r"\s*\(ex-[^)]+\)", "", lbl), (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax1.invert_xaxis()
    ax1.set_xlabel("Deployed Parameters (B) -> Smaller / More Stripped")
    ax1.set_ylabel("Mean Score")
    ax1.set_title("Capability & Faithfulness Pareto vs. Size")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    ax2.plot(params_b, closed_mmlu, "v--", color="#d62728", linewidth=2.0, markersize=8, label="Closed-Book MMLU (target: DOWN)")
    ax2.plot(params_b, open_mmlu, "^-", color="#2ca02c", linewidth=2.2, markersize=8, label="Open-Book MMLU + 132K Hybrid DB (target: UP)")
    for x, y, lbl in zip(params_b, open_mmlu, labels):
        ax2.annotate(re.sub(r"\s*\(ex-[^)]+\)", "", lbl), (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax2.invert_xaxis()
    ax2.set_xlabel("Deployed Parameters (B) -> Smaller / More Stripped")
    ax2.set_ylabel("MMLU-Redux Accuracy")
    ax2.set_title("Knowledge Decoupling: Parametric Drop vs. External Recall")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="best", fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)
    print(f"[Pareto] Wrote {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item", action="append", required=True, help="LABEL=PATH pairs.")
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    parser.add_argument("--title", type=str, default="Qwen/Qwen3.5-4B Pareto Frontier Scorecard (50–60%+ Stripping)")
    args = parser.parse_args()

    models: list[tuple[str, dict[str, Any]]] = []
    for raw in args.item:
        lbl, p_str = raw.split("=", 1)
        models.append((lbl.strip(), _load(Path(p_str.strip()))))
    compile_scorecard(models, args.out_md.expanduser(), args.out_png.expanduser(), title=args.title)


if __name__ == "__main__":
    main()
