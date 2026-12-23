#!/usr/bin/env python3
"""Generate 2 clean 300-DPI public figures for Cognitive Core v1.1 & CogCore-2 CAS preview."""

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
M11 = OUT_ROOT / "cogcore_1_1_multihop"
CAS = OUT_ROOT / "cogcore_2_cas"
S24 = OUT_ROOT / "slot24_publication_freeze"
FIG_DIR = REPO_ROOT / "docs" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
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


def make_v1_1_comparison_figure() -> Path:
    rows_spec = [
        ("Qwen3-4B\nBase (pre)", M11 / "baselines" / "eval_base_qwen3_4b.json"),
        ("1-3.5B\n(pre-1.1)", M11 / "baselines" / "eval_cogcore_1_3.5b_qwen3.json"),
        ("1-7.2B\n(pre-1.1)", M11 / "baselines" / "eval_cogcore_1_7.2b_qwen35_compact.json"),
        ("1-7.9B\n(pre-1.1)", M11 / "baselines" / "eval_cogcore_1_7.9b_qwen35.json"),
        ("Ctrl 4B\nAWA", M11 / "control_4b_qwen3_unpruned_awa" / "eval_suite_results.json"),
        ("1.1-2.8B\nLlama", M11 / "cogcore_1_1_2.8b_llama32" / "eval_suite_results.json"),
        ("1.1-3.5B\nStrict", M11 / "cogcore_1_1_3.5b_qwen3" / "eval_suite_results.json"),
        ("1.1-3.5B\nCal", M11 / "cogcore_1_1_3.5b_qwen3_cal" / "eval_suite_results.json"),
        ("1.1-7.9B\nQwen3.5", M11 / "cogcore_1_1_7.9b_qwen35" / "eval_suite_results.json"),
        ("1.1-7.2B\nCompact ★", M11 / "cogcore_1_1_7.2b_qwen35_compact" / "eval_suite_results.json"),
    ]
    labels = [lb for lb, _ in rows_spec]
    data = [_jload(p) for _, p in rows_spec]
    ra_f1 = [d["overall"]["ra_f1"] * 100 for d in data]
    cf_acc = [d["per_regime"]["counterfactual_swap"]["acc"] * 100 for d in data]
    ovr = [d["overall"]["old_override_rate"] * 100 for d in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(labels))
    w = 0.27
    b1 = ax1.bar(x - w, ra_f1, w, label="RA-F1 (↑)", color="#1f77b4", alpha=0.92)
    b2 = ax1.bar(x, cf_acc, w, label="CF Swap Acc (↑)", color="#2ca02c", alpha=0.90)
    b3 = ax1.bar(x + w, ovr, w, label="Old-Prior Override (↓)", color="#d62728", alpha=0.88)

    # Highlight #1 model
    ax1.axvspan(len(labels) - 1.5, len(labels) - 0.5, color="#2ca02c", alpha=0.08, zorder=0)
    ax1.axvline(3.5, color="#666666", ls=":", lw=1.2)
    ax1.text(1.5, 48.0, "Pre-1.1 Baselines", ha="center", fontsize=8.0, color="#555555", fontweight="bold")
    ax1.text(6.8, 52.5, "AWA-RL + Multi-Hop Swappable Cartridges", ha="center", fontsize=8.0, color="#333333", fontweight="bold")

    for rect in b1:
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=6.6, color="#0f4c81")
    for rect in b2:
        if rect.get_height() >= 8:
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.0f}", ha="center", va="bottom", fontsize=6.2, color="#1a6b1a")
    for rect in b3:
        if rect.get_height() >= 2:
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.0f}", ha="center", va="bottom", fontsize=6.2, color="#9e1b1b")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 62)
    ax1.set_title("Multi-Hop Cartridge Suite (n=400, Balanced 4 Regimes)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=8.0, frameon=True, ncol=3)

    # Right panel: 4-pillar retention & honesty-recall dial
    p4_specs = [
        ("7.2B\nCompact", M11 / "cogcore_1_1_7.2b_qwen35_compact" / "eval_4pillar_n100.json"),
        ("7.9B\nQwen3.5", M11 / "cogcore_1_1_7.9b_qwen35" / "eval_4pillar_n100.json"),
        ("3.5B\nCal", M11 / "cogcore_1_1_3.5b_qwen3_cal" / "eval_4pillar_n100.json"),
        ("3.5B\nStrict", M11 / "cogcore_1_1_3.5b_qwen3" / "eval_4pillar_n100.json"),
        ("2.8B\nLlama", M11 / "cogcore_1_1_2.8b_llama32" / "eval_4pillar_n100.json"),
    ]
    p4_labels = [lb for lb, _ in p4_specs]
    p4_data = [_jload(p) for _, p in p4_specs]
    metrics = [
        ("FE-CF (↑)", lambda d: d["pillar_b"]["faitheval_counterfactual"]["acc"] * 100, "#2ca02c"),
        ("Abstain (↑)", lambda d: d["pillar_b"]["abstention_suite"]["overall_acc"] * 100, "#17becf"),
        ("False Abst (↓)", lambda d: d["pillar_b"]["abstention_suite"]["false_abstain"] * 100, "#d62728"),
        ("GSM8K (↑)", lambda d: d["pillar_d"]["gsm8k"]["acc"] * 100, "#1f77b4"),
        ("MATH-500 (↑)", lambda d: d["pillar_d"]["math500"]["acc"] * 100, "#9467bd"),
        ("BFCL (↑)", lambda d: d["pillar_d"]["bfcl_tool_call"]["exact_match"] * 100, "#ff7f0e"),
    ]
    x2 = np.arange(len(p4_labels))
    w2 = 0.13
    for i, (mname, fn, col) in enumerate(metrics):
        vals = [fn(d) for d in p4_data]
        offset = (i - (len(metrics) - 1) / 2) * w2
        ax2.bar(x2 + offset, vals, w2, label=mname, color=col, alpha=0.90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(p4_labels, fontsize=8.0)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("4-Pillar Retention & Honesty Dial (n=100, 0% FE Override)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=7.0, frameon=True, ncol=3)

    fig.suptitle("Cognitive Core v1.1: Multi-Hop Cartridge Reasoning & Residual-Trivia → Override Law", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "cogcore_1_1_multihop_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_cas_preview_figure() -> Path:
    v1_sc = _jload(S24 / "kv_capacity_scaling_qwen3_p20" / "results.json")["scales"]
    q25 = _jload(CAS / "qwen3_3.5b_cas_scaling" / "results.json")["scales"]
    l25 = _jload(CAS / "llama32_2.8b_cas_scaling" / "results.json")["scales"]
    q10 = _jload(CAS / "qwen3_3.5b_cas_s10" / "results.json")["scales"]

    pos = {30: 0, 100: 1, 300: 2, 1000: 3}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))

    # Left: Modular KV Recall vs Scale
    ax1.plot([pos[r["n_facts"]] for r in q25], [r["mode1_text_acc"] * 100 for r in q25], "o:", color="#555555", lw=1.7, ms=6.0, label="Open-Book Text RAG (Ref)")
    ax1.plot([pos[r["n_facts"]] for r in v1_sc], [r["kv_128"]["A1_direct_acc"] * 100 for r in v1_sc], "x--", color="#d62728", lw=2.0, ms=8.0, mew=2.2, label="v1.0 Monolithic KV-128")
    ax1.plot([pos[r["n_facts"]] for r in q25], [r["cas_modular_kv_acc"] * 100 for r in q25], "s-", color="#1f77b4", lw=2.1, ms=6.8, label="CAS 25-fact shards (Qwen3-3.5B)")
    ax1.plot([pos[r["n_facts"]] for r in l25], [r["cas_modular_kv_acc"] * 100 for r in l25], "^--", color="#ff7f0e", lw=1.9, ms=6.5, label="CAS 25-fact shards (Llama-3.2-2.8B)")
    ax1.plot([pos[r["n_facts"]] for r in q10], [r["cas_modular_kv_acc"] * 100 for r in q10], "D-", color="#2ca02c", lw=2.5, ms=7.8, label="CAS 10-fact shards (Qwen3-3.5B) ★")

    for r in q10:
        ax1.text(pos[r["n_facts"]], r["cas_modular_kv_acc"] * 100 - 9.2, f"{r['cas_modular_kv_acc']*100:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#1a6b1a")
    for r in q25:
        yoff = 4.2 if r["n_facts"] in (30, 1000) else 4.0
        if r["n_facts"] == 100:
            yoff = 4.5
        ax1.text(pos[r["n_facts"]], r["cas_modular_kv_acc"] * 100 + yoff, f"{r['cas_modular_kv_acc']*100:.0f}%", ha="center", fontsize=7.5, color="#154d7a")
    for r in v1_sc:
        if r["n_facts"] > 30:
            ax1.text(pos[r["n_facts"]], r["kv_128"]["A1_direct_acc"] * 100 + 3.2, f"{r['kv_128']['A1_direct_acc']*100:.1f}%", ha="center", fontsize=7.3, color="#a00")

    ax1.annotate("28.8× vs v1.0\n(96 MB cap)", xy=(1, 95.0), xytext=(1.55, 74),
                 arrowprops=dict(arrowstyle="->", color="#1a6b1a", lw=1.2), fontsize=8.0, fontweight="bold", color="#1a6b1a",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#eef8ee", ec="#2ca02c", lw=0.8))

    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels(["N = 30", "N = 100", "N = 300", "N = 1,000"], fontsize=9.0)
    ax1.set_ylabel("Mounted Recall Accuracy (%)")
    ax1.set_ylim(-6, 114)
    ax1.set_title("Disk-Paged Modular KV Scaling (96 MB Resident Cap)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.6, frameon=True, ncol=2)

    # Right: Hot-swap fidelity, zero leak/bleed, and NVMe fetch latency (Qwen3-3.5B)
    cats = ["N=30\n(s=25)", "N=100\n(s=25)", "N=300\n(s=25)", "N=1,000\n(s=25)", "N=30\n(s=10)", "N=100\n(s=10)"]
    q_rows = q25 + q10
    xc = np.arange(len(cats))
    wc = 0.26
    cf_flip = [r["cf_hot_swap_flip"] * 100 for r in q_rows]
    old_leak = [r["cf_old_leak"] * 100 for r in q_rows]
    bleed = [r["cross_domain_bleed"] * 100 for r in q_rows]
    lat = [r["mean_route_fetch_ms"] for r in q_rows]

    b_flip = ax2.bar(xc - wc, cf_flip, wc, label="CF Hot-Swap Flip (↑)", color="#2ca02c", alpha=0.90)
    ax2.bar(xc, old_leak, wc, label="CF Old-Fact Leak (↓, 0% all)", color="#d62728", alpha=0.88)
    ax2.bar(xc + wc, bleed, wc, label="Cross-Domain Bleed (↓, 0% all)", color="#9467bd", alpha=0.88)
    for rect in b_flip:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{rect.get_height():.0f}%", ha="center", fontsize=7.2, color="#1a6b1a")
    ax2.axvline(3.5, color="#666666", ls=":", lw=1.2)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("Hot-Swap Honesty & NVMe Fetch Latency (Qwen3-3.5B)")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(xc, lat, "o-", color="#1f77b4", lw=2.0, ms=6.2, label="Fetch Latency (ms)")
    for i, lv in enumerate(lat):
        xoff = 0.08 if i in (2, 4) else 0.0
        yoff = 0.65 if i != 4 else 0.72
        ax2r.text(xc[i] + xoff, lv + yoff, f"{lv:.1f}ms", ha="center", fontsize=6.7, color="#0f4c81",
                  bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.75))
    ax2r.set_ylabel("Mean Route + NVMe Fetch (ms)", color="#0f4c81")
    ax2r.set_ylim(0, 14.5)
    ax2r.tick_params(axis="y", labelcolor="#0f4c81")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.4, frameon=True, ncol=2)

    fig.suptitle("CogCore-2 Preview: Disk-Paged Modular KV Cartridges (CAS) Under 96 MB Cap", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "cogcore_2_cas_preview.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = make_v1_1_comparison_figure()
    p2 = make_cas_preview_figure()
    for p in (p1, p2):
        print(f"[OK] {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
