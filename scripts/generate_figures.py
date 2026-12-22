#!/usr/bin/env python3
"""Generate the 4 clean 300-DPI public figures for Cognitive Core v1.0 in docs/figures/."""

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
S21 = OUT_ROOT / "slot21_cogcore_v2"
S22 = OUT_ROOT / "slot22_cogcore_v2_family"
S23 = OUT_ROOT / "slot23_pareto_and_cartridges"
S24 = OUT_ROOT / "slot24_publication_freeze"
FIG_DIR = REPO_ROOT / "docs" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.6,
    "axes.titlesize": 10.8,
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


def _merge_extra(base: dict[str, Any], extra_path: Path) -> dict[str, Any]:
    out = json.loads(json.dumps(base))
    if extra_path.exists():
        ex = _jload(extra_path)
        for sec in ("pillar_a", "pillar_b", "pillar_c", "pillar_d"):
            if sec in ex:
                out.setdefault(sec, {}).update(ex[sec])
    return out


def generate_figures() -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Cross-scale Pareto frontier
    q3_dir = S23 / "qwen3_pareto"
    q3_pts = [
        (0.0, "0%\n(4.02B)", _merge_extra(_jload(q3_dir / "p00_unpruned" / "eval_p00_unpruned_n100.json"), q3_dir / "p00_unpruned" / "eval_p00_unpruned_d_extra_n100.json")),
        (21.05, "21%\n(3.46B)", _merge_extra(_jload(q3_dir / "p20" / "eval_p20_n100.json"), q3_dir / "p20" / "eval_p20_d_extra_n100.json")),
        (38.16, "38%\n(3.00B)", _merge_extra(_jload(q3_dir / "p38_v21" / "eval_p38_v21_n100.json"), q3_dir / "p38_v21" / "eval_p38_v21_d_extra_n100.json")),
        (50.0, "50%*\n(2.68B)", _jload(q3_dir / "p50" / "eval_p50_s1_n50.json")),
    ]
    q9_pts = [
        (0.0, "0%\n(8.95B)", _jload(OUT_ROOT / "slot2_qwen3.5_9b" / "eval_parent_qwen3.5_9b_n100.json")),
        (20.83, "21%\n(7.95B)", _jload(S24 / "qwen35_9b_p20" / "eval_qwen35_9b_p20_n100.json")),
        (35.42, "35%\n(7.24B)", _jload(S22 / "eval_qwen35_9b_v21_n100.json")),
    ]
    l3_pts = [
        (0.0, "0%\n(3.21B)", _jload(OUT_ROOT / "slot11_option5_llama32" / "eval_llama32_base_n100.json")),
        (20.31, "20%\n(2.78B)", _jload(S24 / "llama32_p20" / "eval_llama32_p20_n100.json")),
        (37.50, "38%\n(2.42B)", _jload(S23 / "llama32_v21" / "eval_llama32_v21_n100.json")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), sharey=True)
    for ax, title, pts in [
        (axes[0], "Qwen3-4B (Pure GQA, GGUF)", q3_pts),
        (axes[1], "Qwen3.5-9B (Hybrid DeltaNet)", q9_pts),
        (axes[2], "Llama-3.2-3B (Edge GQA, GGUF)", l3_pts),
    ]:
        x = [p[0] for p in pts]
        ax.axvspan(17, 25, color="#2ca02c", alpha=0.09, label="~20% sweet spot")
        ax.plot(x, [p[2]["pillar_a"]["triviaqa_closed"]["em"] * 100 for p in pts], "o-", color="#d62728", lw=2.1, ms=6.5, label="TriviaQA closed (↓)")
        ax.plot(x, [p[2]["pillar_a"]["nq_closed"]["em"] * 100 for p in pts], "s--", color="#ff7f0e", lw=1.9, ms=6.0, label="NQ closed (↓)")
        ax.plot(x, [p[2]["pillar_d"]["gsm8k"]["acc"] * 100 for p in pts], "^-", color="#1f77b4", lw=2.1, ms=6.5, label="GSM8K (↑)")
        ax.plot(x, [p[2]["pillar_d"]["math500"]["acc"] * 100 for p in pts], "D-", color="#2ca02c", lw=2.1, ms=6.0, label="MATH-500 (↑)")
        cf_vals = [p[2].get("pillar_b", {}).get("faitheval_counterfactual", {}).get("acc", float("nan")) * 100 for p in pts]
        vx = [xi for xi, v in zip(x, cf_vals) if not np.isnan(v)]
        vv = [v for v in cf_vals if not np.isnan(v)]
        if vv:
            ax.plot(vx, vv, "P:", color="#9467bd", lw=1.9, ms=6.5, label="FaithEval-CF (↑)")
        ax.set_xticks(x)
        ax.set_xticklabels([p[1] for p in pts], fontsize=8.2)
        ax.set_xlabel("Uniform MLP Width Trim (%)")
        ax.set_ylim(-3, 102)
        ax.set_title(title)
    axes[0].set_ylabel("Score (%)")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=6, fontsize=8.1, frameon=True)
    fig.suptitle("Cognitive Core v1.0: Cross-Scale ~20% Uniform MLP Pruning Sweet Spot (n=100; *50% Qwen3 is n=50)", fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    p1 = FIG_DIR / "pareto_frontier.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    paths["pareto"] = p1

    # 2. Controlled pruning ablation & 3-seed audit
    specs = [
        ("Qwen3.5-9B\n(-35.4%)", S21 / "eval_p0_u35_wanda_reason_n50.json", S21 / "eval_p0_u35_contrastive_n50.json"),
        ("Qwen3.5-4B\n(-36.1%)", S22 / "eval_qwen35_4b_ablation_wanda_reason_n50.json", S22 / "eval_qwen35_4b_ablation_contrastive_n50.json"),
        ("Qwen3-4B\n(-38.2%)", S22 / "eval_qwen3_4b_ablation_wanda_reason_n50.json", S22 / "eval_qwen3_4b_ablation_contrastive_n50.json"),
        ("Llama-3.2-3B\n(-37.5%)", S22 / "eval_llama32_3b_ablation_wanda_reason_n50.json", S22 / "eval_llama32_3b_ablation_contrastive_n50.json"),
    ]
    ms = _jload(S24 / "multiseed_ablation_qwen3" / "summary.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    x = np.arange(len(specs)); w = 0.35
    b1 = ax1.bar(x - w / 2, [_jload(s[1])["pillar_d"]["math500"]["acc"] * 100 for s in specs], w, label="Reasoning-weighted Wanda", color="#a6bddb", edgecolor="#444", lw=0.4)
    b2 = ax1.bar(x + w / 2, [_jload(s[2])["pillar_d"]["math500"]["acc"] * 100 for s in specs], w, label="Contrastive factual penalty", color="#2b8cbe", edgecolor="#222", lw=0.4)
    ax1.set_xticks(x); ax1.set_xticklabels([s[0] for s in specs], fontsize=8.5)
    ax1.set_ylabel("MATH-500 (%)"); ax1.set_ylim(0, 82); ax1.set_title("Single-Seed 4-Model Sweep (n=50, 150 KL)")
    ax1.legend(fontsize=8.0, frameon=True)
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.5)

    metrics = [("triviaqa", "TriviaQA\n(↓)"), ("nq", "NQ\n(↓)"), ("gsm8k", "GSM8K\n(↑)"), ("math500", "MATH-500\n(↑)"), ("humaneval_plus", "HumanEval+\n(↑)")]
    xm = np.arange(len(metrics))
    wm = [ms["wanda_reason"]["stats"][k]["mean"] * 100 for k, _ in metrics]
    ws = [ms["wanda_reason"]["stats"][k]["std"] * 100 for k, _ in metrics]
    cm = [ms["contrastive"]["stats"][k]["mean"] * 100 for k, _ in metrics]
    cs = [ms["contrastive"]["stats"][k]["std"] * 100 for k, _ in metrics]
    e1 = ax2.bar(xm - w / 2, wm, w, yerr=ws, capsize=3.5, label="Reasoning-weighted (3 seeds)", color="#a6bddb", edgecolor="#444", lw=0.4)
    e2 = ax2.bar(xm + w / 2, cm, w, yerr=cs, capsize=3.5, label="Contrastive (3 seeds)", color="#2b8cbe", edgecolor="#222", lw=0.4)
    ax2.set_xticks(xm); ax2.set_xticklabels([lb for _, lb in metrics], fontsize=8.3)
    ax2.set_ylabel("Score (%)  [mean ± std]"); ax2.set_ylim(0, 100); ax2.set_title("Qwen3-4B 3-Seed Audit (seeds 42/123/456)")
    ax2.legend(fontsize=8.0, frameon=True)
    for b, m, s in zip(e1, wm, ws):
        ax2.text(b.get_x() + b.get_width() / 2, m + s + 1.4, f"{m:.1f}", ha="center", va="bottom", fontsize=7.0)
    for b, m, s in zip(e2, cm, cs):
        ax2.text(b.get_x() + b.get_width() / 2, m + s + 1.4, f"{m:.1f}", ha="center", va="bottom", fontsize=7.0)
    fig.suptitle("Controlled Pruning Ablation: Single-Seed Sweep vs. Multi-Seed Variance Audit", fontweight="bold", y=1.01)
    fig.tight_layout()
    p2 = FIG_DIR / "ablation_multiseed.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths["ablation"] = p2

    # 3. External memory cartridges, 3-way routing & capacity scaling
    q3 = _jload(S24 / "cartridge_7way_qwen3_p20" / "results.json")["models"]["cogcore_v2"]
    l3 = _jload(S24 / "cartridge_7way_llama32_v21" / "results.json")["models"]["cogcore_v2"]
    sc = _jload(S24 / "kv_capacity_scaling_qwen3_p20" / "results.json")["scales"]
    modes = [("Vanilla\nKV", "mode3a_vanilla_kv"), ("KL-Replay\nKV", "mode3b_cartridges_pp_kl"), ("2-Way\nRouter", "mode3c_cartridges_pp_routed"), ("3-Way\nRouter", "mode3d_3way_routed")]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    x = np.arange(len(modes)); w = 0.25
    for ax, md, title in [
        (axes[0], q3, "CogCore-1-3.5B-Qwen3 (18.0 MB KV)"),
        (axes[1], l3, "CogCore-1-2.3B-Llama3.2-Compact (14.0 MB KV)"),
    ]:
        ax.bar(x - w, [md[k]["A1_direct_acc"] * 100 for _, k in modes], w, label="World A1 Recall (↑)", color="#2ca02c")
        ax.bar(x, [md[k]["gsm8k_n30_acc"] * 100 for _, k in modes], w, label="GSM8K Retained (↑)", color="#1f77b4")
        bl = [md[k]["cross_domain_bleed_B_on_A1"] * 100 for _, k in modes]
        ax.bar(x + w, bl, w, label="Cross-Domain Bleed (↓)", color="#d62728")
        ax.set_xticks(x); ax.set_xticklabels([lb for lb, _ in modes], fontsize=8.3)
        ax.set_ylim(0, 114); ax.set_title(title)
        if ax is axes[0]:
            ax.set_ylabel("Score (%)")
        for i, bval in enumerate(bl):
            ax.text(x[i] + w, bval + 1.5, f"{bval:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#a00")
        ax.legend(fontsize=7.5, loc="upper right", frameon=True)
    xs = np.arange(len(sc))
    m1 = [r["mode1_text_acc"] * 100 for r in sc]
    k128 = [r["kv_128"]["A1_direct_acc"] * 100 for r in sc]
    k256 = [r["kv_256"]["A1_direct_acc"] * 100 for r in sc]
    axes[2].plot(xs, m1, "o-", color="#2ca02c", lw=2.3, ms=7.5, label="Text RAG (↑)")
    axes[2].plot(xs, k128, "^-", color="#1f77b4", lw=2.1, ms=7, label="KV-128 (18 MB)")
    axes[2].plot(xs, k256, "s--", color="#ff7f0e", lw=2.1, ms=6.5, label="KV-256 (36 MB)")
    axes[2].set_xticks(xs); axes[2].set_xticklabels([f"{r['n_facts']} facts" for r in sc], fontsize=8.7)
    axes[2].set_ylim(-3, 114); axes[2].set_title("KV Capacity Scaling (3.5B-Qwen3)")
    axes[2].set_xlabel("Unique Facts"); axes[2].legend(fontsize=7.8, loc="center right", frameon=True)
    for i, (v1, v2, v3) in enumerate(zip(m1, k128, k256)):
        axes[2].text(xs[i], v1 + 2.5, f"{v1:.0f}%", ha="center", fontsize=7.4, color="#1c6e1c")
        axes[2].text(xs[i], max(v2, v3) + 3.0 if i > 0 else v2 + 2.5, f"{v2:.0f}%/{v3:.0f}%" if i > 0 else f"{v2:.0f}%", ha="center", fontsize=7.1, color="#154d7a")
    fig.suptitle("External Memory Cartridges: 3-Way Routing & KV Capacity Boundary", fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = FIG_DIR / "cartridges_router_scaling.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths["cartridges"] = p3

    # 4. Real-Wikipedia Open-Book Loop
    ob = _jload(S24 / "openbook_loop" / "results.json")["models"]
    order = [
        ("qwen35_9b_parent", "9B\nBase"),
        ("cogcore_7.9b", "7.9B\nQwen3.5"),
        ("cogcore_7.2b", "7.2B\nCompact"),
        ("qwen35_4b_parent", "3.5-4B\nBase"),
        ("cogcore_3.2b_qwen35", "3.2B\nCompact"),
        ("qwen3_4b_parent", "Q3-4B\nBase"),
        ("cogcore_3.5b_p20", "3.5B\nQwen3"),
        ("llama32_3b_parent", "L3.2-3B\nBase"),
        ("cogcore_2.8b_llama", "2.8B\nLlama"),
        ("cogcore_2.3b_v21", "2.3B\nCompact"),
    ]
    items = [(k, lb) for k, lb in order if k in ob]
    x = np.arange(len(items)); w = 0.27
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 6.4), sharex=True)
    for ax, tk, title in [
        (ax1, "triviaqa", "TriviaQA Real-Wikipedia Loop (n=100, Top-3 Gold Retrieval = 60.0%)"),
        (ax2, "nq", "Natural Questions Real-Wikipedia Loop (n=100, Top-3 Gold Retrieval = 39.0%)"),
    ]:
        b1 = ax.bar(x - w, [ob[k]["tasks"][tk]["closed_book_acc"] * 100 for k, _ in items], w, label="Closed-Book Memorization (↓ for Core)", color="#d62728", alpha=0.88)
        b2 = ax.bar(x, [ob[k]["tasks"][tk]["open_book_acc_when_gold_present"] * 100 for k, _ in items], w, label="Open-Book Acc | Gold in Top-3 (↑)", color="#1f77b4", alpha=0.90)
        b3 = ax.bar(x + w, [ob[k]["tasks"][tk]["distractor_leak_rate"] * 100 for k, _ in items], w, label="Distractor Leak Rate (↓ better)", color="#ff7f0e", alpha=0.92)
        ax.set_ylabel("Score (%)"); ax.set_ylim(0, 95); ax.set_title(title)
        ax.legend(fontsize=8.0, loc="upper right", frameon=True, ncol=3)
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=7.0)
        for b in b3:
            if b.get_height() > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=6.6, color="#b34700")
    ax2.set_xticks(x); ax2.set_xticklabels([lb for _, lb in items], fontsize=8.4)
    fig.suptitle("End-to-End Real-Wikipedia Open-Book Loop (SQLite FTS5 + BGE-small)", fontweight="bold", y=1.005)
    fig.tight_layout()
    p4 = FIG_DIR / "openbook_wikipedia_loop.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    paths["openbook"] = p4

    return paths


def main() -> None:
    paths = generate_figures()
    for name, p in paths.items():
        print(f"[OK] {name}: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
