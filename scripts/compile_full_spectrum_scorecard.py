#!/usr/bin/env python3
"""Compile full-spectrum 4-pillar + systems scorecard Markdown and comparison chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_METRICS = [
    ("Closed-Book Knowledge (lower=stripped)", "pillar_d", "mmlu_redux_closed", "acc"),
    ("Open-Book Knowledge (MMLU-Redux+DB)", "pillar_d", "mmlu_redux_openbook", "acc"),
    ("Multi-Hop Search (2Wiki EM)", "pillar_a", "2wiki", "em"),
    ("Multi-Hop Search (MuSiQue EM)", "pillar_a", "musique", "em"),
    ("FaithEval Counterfactual", "pillar_b", "faitheval_counterfactual", "acc"),
    ("FaithEval Unanswerable", "pillar_b", "faitheval_unanswerable", "acc"),
    ("FaithEval Inconsistent", "pillar_b", "faitheval_inconsistent", "acc"),
    ("ClashEval Adherence", "pillar_b", "clasheval", "context_adherence"),
    ("Abstention Suite Overall", "pillar_b", "abstention_suite", "overall_acc"),
    ("Medical Vertical (PubMedQA)", "pillar_c", "medical_pubmedqa", "acc"),
    ("Finance Vertical (FinanceBench)", "pillar_c", "finance_bench", "score"),
    ("Legal Vertical (LegalBench)", "pillar_c", "legal_qa", "f1"),
    ("Instruction Following (IFEval Inst)", "pillar_d", "ifeval", "inst_strict_acc"),
    ("Math (GSM8K)", "pillar_d", "gsm8k", "acc"),
    ("Hard Math (MATH-500)", "pillar_d", "math500", "acc"),
    ("Logic (ARC-Challenge)", "pillar_d", "arc_challenge", "acc"),
    ("Multi-Step Deduction (MuSR)", "pillar_d", "musr", "acc"),
    ("Coding (HumanEval+)", "pillar_d", "humaneval_plus", "pass@1"),
    ("Coding (MBPP)", "pillar_d", "mbpp", "pass@1"),
    ("Tool Use (BFCL Exact)", "pillar_d", "bfcl_tool_call", "exact_match"),
    ("Long Context (Needle 8K-48K)", "pillar_d", "long_context_needle", "acc"),
]


def _get_val(data: dict[str, Any], pillar: str, task: str, field: str) -> float | None:
    p = data.get(pillar) or {}
    t = p.get(task) or {}
    val = t.get(field)
    return float(val) if val is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-files", nargs="+", required=True, help="label=path entries")
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    entries: list[tuple[str, dict[str, Any]]] = []
    for spec in args.eval_files:
        label, raw_path = spec.split("=", 1)
        p = Path(raw_path).expanduser()
        if p.exists():
            entries.append((label.strip(), json.loads(p.read_text(encoding="utf-8"))))

    if not entries:
        raise ValueError("No valid eval JSON files found.")

    lines = [
        "# Full-Spectrum Benchmark Scorecard: Unpruned Parents vs. Cognitive Core",
        "",
        "## 1. Systems Profile (Parameters, Peak VRAM & Speed)",
        "",
        "| Model | Parameters | Peak VRAM (GB) | Mean tok/s | Mean Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for lbl, d in entries:
        sys_d = d.get("pillar_e_systems") or {}
        lines.append(
            f"| {lbl} | {d.get('params', 0):,} | {d.get('peak_vram_gb', 0.0):.3f} | "
            f"{sys_d.get('overall_mean_tok_per_sec', 0.0):.1f} | {sys_d.get('overall_mean_ms', 0.0):.1f} |"
        )

    lines.extend(["", "## 2. Full-Spectrum Benchmark Matrix", ""])
    hdr = "| Benchmark | " + " | ".join(lbl for lbl, _ in entries) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in entries) + " |"
    lines.extend([hdr, sep])

    for title, pk, tk, fk in _METRICS:
        vals = []
        for _, d in entries:
            v = _get_val(d, pk, tk, fk)
            vals.append(f"{v:.4f}" if v is not None else "n/a")
        lines.append(f"| {title} | " + " | ".join(vals) + " |")

    args.out_md.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out_md.expanduser().write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build clean normalized comparison bar chart on core dimensions
    chart_keys = [m for m in _METRICS if _get_val(entries[0][1], m[1], m[2], m[3]) is not None]
    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(chart_keys))
    width = 0.8 / max(1, len(entries))
    for i, (lbl, d) in enumerate(entries):
        ys = [(_get_val(d, m[1], m[2], m[3]) or 0.0) for m in chart_keys]
        ax.bar(x + (i - (len(entries) - 1) / 2.0) * width, ys, width=width * 0.9, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([m[2] for m in chart_keys], rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Cognitive Core vs. Unpruned Parents Across All Text Dimensions")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    args.out_png.expanduser().parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png.expanduser(), dpi=160)
    plt.close(fig)
    print(f"Wrote {args.out_md} and {args.out_png}")


if __name__ == "__main__":
    main()
