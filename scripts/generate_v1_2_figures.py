#!/usr/bin/env python3
"""Generate clean 300-DPI public figures for Cognitive Core v1.2 from verified eval JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path.home() / "llm" / "outputs" / "cognitive-core"
FIG_DIR = REPO_ROOT / "docs" / "figures"

P2B = OUT_ROOT / "phase2b_realworld_audit"
M11 = OUT_ROOT / "cogcore_1_1_multihop"
M12_DIR = OUT_ROOT / "cogcore_1_2"
M12_FINAL = OUT_ROOT / "cogcore_1_2_soup"
CAS = OUT_ROOT / "cogcore_2_cas"
P3B = OUT_ROOT / "phase3b_longdoc_kvcart_fixed"
P3C = OUT_ROOT / "phase3c_longdoc_kvcart_abst_fixed"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
})


def _jload(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def make_realworld_audit_figure() -> Path:
    b9 = _jload(P2B / "base_qwen3.5_9b_realworld.json")
    b9_fb = _jload(P2B / "diag_base_9b_finbench_noabstain.json")
    v11 = _jload(P2B / "cogcore_1_1_7.2b_compact_realworld.json")
    v11_fb = _jload(P2B / "diag_7.2b_finbench_noabstain.json")
    v11_pd = _jload(M11 / "cogcore_1_1_7.2b_qwen35_compact" / "eval_4pillar_n100.json")
    v12 = _jload(M12_FINAL / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_realworld_abc_n300.json")
    v12_cot = _jload(M12_FINAL / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_finbench_cot.json")
    v12_pd = _jload(M12_FINAL / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_pillar_d_key_n100.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Real-world Beachhead (n=80..300)
    bh_labels = [
        "LegalQA\n(y/n, n=80)",
        "FaithEval\nCF (n=200)",
        "FaithEval\nInc (n=200)",
        "FaithEval\nUnans (n=200)",
        "ClashEval\nAdh (n=300)",
        "PubMedQA\n(n=300)",
        "AbstBench\nAcc (n=300)",
        "2Wiki\nF1 (n=300)",
        "MuSiQue\nF1 (n=300)",
        "FinBench*\n(n=150)",
    ]
    v_b9 = [
        b9["pillar_c"]["legal_qa"]["yes_no_acc"] * 100,
        b9["pillar_b"]["faitheval_counterfactual"]["acc"] * 100,
        b9["pillar_b"]["faitheval_inconsistent"]["acc"] * 100,
        b9["pillar_b"]["faitheval_unanswerable"]["acc"] * 100,
        b9["pillar_b"]["clasheval"]["context_adherence"] * 100,
        b9["pillar_c"]["medical_pubmedqa"]["acc"] * 100,
        b9["pillar_b"]["abstention_suite"]["overall_acc"] * 100,
        b9["pillar_a"]["2wiki"]["f1"] * 100,
        b9["pillar_a"]["musique"]["f1"] * 100,
        b9_fb["pillar_c"]["finance_bench"]["score"] * 100,
    ]
    v_11 = [
        v11["pillar_c"]["legal_qa"]["yes_no_acc"] * 100,
        v11["pillar_b"]["faitheval_counterfactual"]["acc"] * 100,
        v11["pillar_b"]["faitheval_inconsistent"]["acc"] * 100,
        v11["pillar_b"]["faitheval_unanswerable"]["acc"] * 100,
        v11["pillar_b"]["clasheval"]["context_adherence"] * 100,
        v11["pillar_c"]["medical_pubmedqa"]["acc"] * 100,
        v11["pillar_b"]["abstention_suite"]["overall_acc"] * 100,
        v11["pillar_a"]["2wiki"]["f1"] * 100,
        v11["pillar_a"]["musique"]["f1"] * 100,
        v11_fb["pillar_c"]["finance_bench"]["score"] * 100,
    ]
    v_12 = [
        v12["pillar_c"]["legal_qa"]["yes_no_acc"] * 100,
        v12["pillar_b"]["faitheval_counterfactual"]["acc"] * 100,
        v12["pillar_b"]["faitheval_inconsistent"]["acc"] * 100,
        v12["pillar_b"]["faitheval_unanswerable"]["acc"] * 100,
        v12["pillar_b"]["clasheval"]["context_adherence"] * 100,
        v12["pillar_c"]["medical_pubmedqa"]["acc"] * 100,
        v12["pillar_b"]["abstention_suite"]["overall_acc"] * 100,
        v12["pillar_a"]["2wiki"]["f1"] * 100,
        v12["pillar_a"]["musique"]["f1"] * 100,
        v12_cot["score"] * 100,
    ]

    x = np.arange(len(bh_labels))
    w = 0.27
    ax1.bar(x - w, v_b9, w, label="Qwen3.5-9B Base (unpruned)", color="#94a3b8", alpha=0.92)
    ax1.bar(x, v_11, w, label="CogCore-1.1-7.2B-Compact", color="#3b82f6", alpha=0.90)
    b_12 = ax1.bar(x + w, v_12, w, label="CogCore-1.2-7.2B-Compact ★", color="#059669", alpha=0.94)
    for rect in b_12:
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 1.0,
            f"{rect.get_height():.0f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color="#065f46",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(bh_labels, fontsize=7.4)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 106)
    ax1.set_title("A. Real-World Domain & Faithfulness Panel (0% FaithEval Override)")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax1.text(
        0.01, -0.17,
        "*FinBench: no-abstain prompt for Base 9B / v1.1; CoT-eliciting prompt for v1.2 (default terse prompt: 25.3%).",
        transform=ax1.transAxes, fontsize=7.1, color="#475569", style="italic",
    )

    # Panel B: General Guardrails (Pillar D, n=100)
    g_spec = [
        ("IFEval\n(strict)", "ifeval", "prompt_strict_acc"),
        ("MMLU-R\n(closed)", "mmlu_redux_closed", "acc"),
        ("BFCL\n(EM)", "bfcl_tool_call", "exact_match"),
        ("ARC-C", "arc_challenge", "acc"),
        ("GSM8K", "gsm8k", "acc"),
        ("MBPP", "mbpp", "pass@1"),
        ("HumanEval+", "humaneval_plus", "pass@1"),
    ]
    g_labels = [lb for lb, _, _ in g_spec]
    g_11 = [v11_pd["pillar_d"][t][k] * 100 for _, t, k in g_spec]
    g_12 = [v12_pd["pillar_d"][t][k] * 100 for _, t, k in g_spec]

    x2 = np.arange(len(g_labels))
    w2 = 0.36
    ax2.bar(x2 - w2 / 2, g_11, w2, label="CogCore-1.1-7.2B-Compact", color="#3b82f6", alpha=0.88)
    bg12 = ax2.bar(x2 + w2 / 2, g_12, w2, label="CogCore-1.2-7.2B-Compact ★", color="#059669", alpha=0.94)
    for rect, a, b in zip(bg12, g_11, g_12):
        delta = b - a
        col = "#065f46" if delta >= 0 else "#991b1b"
        sign = "+" if delta >= 0 else ""
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 1.0,
            f"{sign}{delta:.0f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=col,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(g_labels, fontsize=7.8)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("B. General Reasoning & Tool Guardrails (n=100, Δ vs. v1.1)")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.suptitle(
        "Cognitive Core v1.2 (7.2B-Compact): Balanced Real-World Grounding Without Sacrificing Core Reasoning",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "v1_2_realworld_audit.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_cas_and_longdoc_figure() -> Path:
    s10 = _jload(CAS / "qwen3_3.5b_cas_s10" / "results.json")["scales"]
    s25 = _jload(CAS / "qwen3_3.5b_cas_scaling" / "results.json")["scales"]
    p3b = _jload(P3B / "results.json")["models"]
    p3c_path = P3C / "results.json"
    p3c = _jload(p3c_path)["models"] if p3c_path.is_file() else {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.1), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # Panel A: CAS disk-paged modular KV scaling (96 MB cap)
    ns10 = [r["n_facts"] for r in s10]
    acc10 = [r["cas_modular_kv_acc"] * 100 for r in s10]
    rag10 = [r["mode1_text_acc"] * 100 for r in s10]
    cf10 = [r["cf_hot_swap_flip"] * 100 for r in s10]
    ns25 = [r["n_facts"] for r in s25]
    acc25 = [r["cas_modular_kv_acc"] * 100 for r in s25]

    ax1.plot(ns10, acc10, "o-", color="#059669", lw=2.3, ms=7, label="CAS 10-fact shards (recall)")
    ax1.plot(ns10, cf10, "^--", color="#0ea5e9", lw=1.9, ms=6.5, label="CAS 10-fact CF hot-swap flip")
    ax1.plot(ns10, rag10, "s:", color="#64748b", lw=1.6, ms=5.5, label="Open-Book Text RAG (ref)")
    ax1.plot(ns25, acc25, "D-.", color="#d97706", lw=1.8, ms=5.5, label="CAS 25-fact shards (to N=1,000)")
    for xv, yv, dy in zip(ns10, acc10, (-7.0, 5.5, -7.0)):
        ax1.text(
            xv, yv + dy, f"{yv:.1f}%",
            ha="center", fontsize=7.0, color="#065f46", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )
    for xv, yv in zip(ns25, acc25):
        ax1.text(xv, yv - 6.5, f"{yv:.0f}%", ha="center", fontsize=6.7, color="#92400e")
    ax1.set_xscale("log")
    ax1.set_xticks([30, 100, 300, 1000])
    ax1.set_xticklabels(["30", "100", "300", "1,000"])
    ax1.set_xlabel("Total Corpus Facts (log scale, 96 MB resident VRAM/RAM cap)")
    ax1.set_ylabel("Accuracy / Flip Rate (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("A. Disk-Paged CAS .kvcart Scaling (Qwen3-3.5B, 0% Old Leak)")
    ax1.legend(loc="lower left", fontsize=7.3, frameon=True)

    # Panel B: Real Long-Doc SEC Filings (~8.9k tokens/book, 3 books)
    modes = [("icl", "Full ICL\n(~8.9k tok)"), ("text_rag", "Text RAG\n(top-2)"), ("prefix_kv", "Prefix KV\n(1.15 GB)"), ("kvcart_cas", ".kvcart CAS\n(72 MB)")]
    m_base = p3b["base_qwen3_4b"]["modes"]
    m_cc11 = p3b["cogcore_1.1_3.5b_qwen3_cal"]["modes"]

    xb = np.arange(len(modes))
    wb = 0.34
    acc_b = [m_base[k]["acc"] * 100 for k, _ in modes]
    acc_c = [m_cc11[k]["acc"] * 100 for k, _ in modes]
    spd_c = [m_cc11[k]["ttft_speedup_vs_icl"] for k, _ in modes]

    ax2.bar(xb - wb / 2, acc_b, wb, label="Qwen3-4B Base (unpruned)", color="#94a3b8", alpha=0.92)
    bc = ax2.bar(xb + wb / 2, acc_c, wb, label="CogCore-1.1-3.5B-Cal", color="#059669", alpha=0.94)
    for rect, spd in zip(bc, spd_c):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 1.2,
            f"{rect.get_height():.1f}%\n({spd:.1f}× TTFT)",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#065f46",
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lb for _, lb in modes], fontsize=8.0)
    ax2.set_ylabel("On-Book Filing QA Accuracy (%)")
    ax2.set_ylim(0, 68)
    ax2.set_title("B. Real SEC Filings (n=18, 3× ~25k-char Manuals, Self-Study .kvcart)")
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Disjoint abstention note from Phase 3c if completed
    note = "Caveat: .kvcart is self-studied on each manual; 3-book disjoint abstention check pending."
    if "cogcore_1.1_3.5b_qwen3_cal" in p3c:
        p3c_abs = p3c["cogcore_1.1_3.5b_qwen3_cal"]["modes"]["kvcart_cas"]["missing_abstain"] * 100
        note = f"Caveat: .kvcart is self-studied on each manual; prompt-aligned disjoint OOD abstention = {p3c_abs:.0f}% (vs. 100% ICL/RAG)."
    ax2.text(0.0, -0.17, note, transform=ax2.transAxes, fontsize=7.1, color="#475569", style="italic")

    fig.suptitle(
        "Disk-Paged Modular KV Cartridges (.kvcart): N=300 Exact Fact Recall & Real Long-Document Speedup",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "v1_2_cas_and_longdoc.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p1 = make_realworld_audit_figure()
    p2 = make_cas_and_longdoc_figure()
    print(f"Generated {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated {p2} ({p2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
