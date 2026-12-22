#!/usr/bin/env python3
"""Generate 4 publication-grade (300 DPI) figures directly from Slot 21/22/23 JSON artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_ROOT = Path.home() / "llm" / "outputs" / "cognitive-core"
S21 = OUT_ROOT / "slot21_cogcore_v2"
S22 = OUT_ROOT / "slot22_cogcore_v2_family"
S23 = OUT_ROOT / "slot23_pareto_and_cartridges"
FIG_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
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


def _gguf_tps(path: Path) -> float | None:
    if not path.exists():
        return None
    d = _jload(path)
    if "gen_tok_per_sec" in d:
        return float(d["gen_tok_per_sec"])
    m = re.search(r"Generation:\s*([\d.]+)\s*t/s", d.get("cli_output", ""))
    return float(m.group(1)) if m else None


def plot_pareto_frontier() -> None:
    pareto = S23 / "qwen3_pareto"
    pts: list[dict[str, Any]] = []

    p00 = _merge_extra(_jload(pareto / "p00_unpruned" / "eval_p00_unpruned_n100.json"), pareto / "p00_unpruned" / "eval_p00_unpruned_d_extra_n100.json")
    pts.append({
        "label": "0% (4.02B)\nTruthRL-only",
        "trim": 0.0,
        "tqa": p00["pillar_a"]["triviaqa_closed"]["em"] * 100,
        "nq": p00["pillar_a"]["nq_closed"]["em"] * 100,
        "gsm": p00["pillar_d"]["gsm8k"]["acc"] * 100,
        "math": p00["pillar_d"]["math500"]["acc"] * 100,
        "he": p00["pillar_d"].get("humaneval_plus", {}).get("pass@1", float("nan")) * 100,
        "gguf_gb": _jload(pareto / "p00_unpruned" / "gguf_verify_p00_unpruned.json")["size_gb"],
        "tps": _gguf_tps(pareto / "p00_unpruned" / "gguf_verify_p00_unpruned.json"),
    })

    p20 = _merge_extra(_jload(pareto / "p20" / "eval_p20_n100.json"), pareto / "p20" / "eval_p20_d_extra_n100.json")
    pts.append({
        "label": "21% (3.46B)\np20 Knee",
        "trim": 21.05,
        "tqa": p20["pillar_a"]["triviaqa_closed"]["em"] * 100,
        "nq": p20["pillar_a"]["nq_closed"]["em"] * 100,
        "gsm": p20["pillar_d"]["gsm8k"]["acc"] * 100,
        "math": p20["pillar_d"]["math500"]["acc"] * 100,
        "he": p20["pillar_d"].get("humaneval_plus", {}).get("pass@1", float("nan")) * 100,
        "gguf_gb": _jload(pareto / "p20" / "gguf_verify_p20.json")["size_gb"],
        "tps": _gguf_tps(pareto / "p20" / "gguf_verify_p20.json"),
    })

    p38 = _merge_extra(_jload(pareto / "p38_v21" / "eval_p38_v21_n100.json"), pareto / "p38_v21" / "eval_p38_v21_d_extra_n100.json")
    pts.append({
        "label": "38% (3.00B)\np38 (250 KL)",
        "trim": 38.16,
        "tqa": p38["pillar_a"]["triviaqa_closed"]["em"] * 100,
        "nq": p38["pillar_a"]["nq_closed"]["em"] * 100,
        "gsm": p38["pillar_d"]["gsm8k"]["acc"] * 100,
        "math": p38["pillar_d"]["math500"]["acc"] * 100,
        "he": p38["pillar_d"].get("humaneval_plus", {}).get("pass@1", float("nan")) * 100,
        "gguf_gb": _jload(pareto / "p38_v21" / "gguf_verify_p38_v21.json")["size_gb"],
        "tps": _gguf_tps(pareto / "p38_v21" / "gguf_verify_p38_v21.json"),
    })

    p50_j = pareto / "p50" / "eval_p50_s1_n50.json"
    if p50_j.exists():
        p50 = _jload(p50_j)
        g50 = pareto / "p50" / "gguf_verify_p50.json"
        pts.append({
            "label": "50% (S1 n=50)\np50 Cliff",
            "trim": 50.0,
            "tqa": p50["pillar_a"]["triviaqa_closed"]["em"] * 100,
            "nq": p50["pillar_a"]["nq_closed"]["em"] * 100,
            "gsm": p50["pillar_d"]["gsm8k"]["acc"] * 100,
            "math": p50["pillar_d"]["math500"]["acc"] * 100,
            "he": p50["pillar_d"].get("humaneval_plus", {}).get("pass@1", float("nan")) * 100,
            "gguf_gb": _jload(g50)["size_gb"] if g50.exists() else float("nan"),
            "tps": _gguf_tps(g50),
        })

    x = [p["trim"] for p in pts]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.plot(x, [p["tqa"] for p in pts], "o-", color="#d62728", lw=2.2, ms=7, label="TriviaQA closed (↓ better)")
    ax1.plot(x, [p["nq"] for p in pts], "s--", color="#ff7f0e", lw=2.0, ms=6.5, label="NQ closed (↓ better)")
    ax1.plot(x, [p["gsm"] for p in pts], "^-", color="#1f77b4", lw=2.2, ms=7, label="GSM8K (↑ better)")
    ax1.plot(x, [p["math"] for p in pts], "D-", color="#2ca02c", lw=2.2, ms=6.5, label="MATH-500 (↑ better)")
    ax1.plot(x, [p["he"] for p in pts], "P:", color="#9467bd", lw=2.0, ms=7.5, label="HumanEval+ (↑ better)")
    ax1.axvspan(17, 25, color="#2ca02c", alpha=0.08, label="Sweet-spot knee (~21%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p["label"] for p in pts], fontsize=8.5)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(-3, 98)
    ax1.set_title("Qwen3-4B Uniform MLP Pruning: Eviction vs. Reasoning")
    ax1.legend(fontsize=7.8, loc="center right", frameon=True)

    bars = ax2.bar(np.arange(len(pts)), [p["gguf_gb"] for p in pts], color=["#7f7f7f", "#2ca02c", "#1f77b4", "#8c564b"][:len(pts)], width=0.58)
    ax2.set_xticks(np.arange(len(pts)))
    ax2.set_xticklabels([p["label"] for p in pts], fontsize=8.5)
    ax2.set_ylabel("Q4_K_M.gguf Size (GB)")
    ax2.set_ylim(0, 2.85)
    ax2.set_title("Native llama.cpp Footprint & Decode Throughput")
    for b, p in zip(bars, pts):
        if not np.isnan(p["gguf_gb"]):
            tstr = f"\n{p['tps']:.0f} t/s" if p["tps"] else ""
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{p['gguf_gb']:.2f} GB{tstr}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "slot23_pareto_frontier.png")
    plt.close(fig)


def plot_contrastive_ablation_4arch() -> None:
    specs = [
        ("Qwen3.5-9B\n(-35.4% MLP)", S21 / "eval_p0_u35_wanda_reason_n50.json", S21 / "eval_p0_u35_contrastive_n50.json"),
        ("Qwen3.5-4B\n(-36.1% MLP)", S22 / "eval_qwen35_4b_ablation_wanda_reason_n50.json", S22 / "eval_qwen35_4b_ablation_contrastive_n50.json"),
        ("Qwen3-4B\n(-38.2% MLP)", S22 / "eval_qwen3_4b_ablation_wanda_reason_n50.json", S22 / "eval_qwen3_4b_ablation_contrastive_n50.json"),
        ("Llama-3.2-3B\n(-37.5% MLP)", S22 / "eval_llama32_3b_ablation_wanda_reason_n50.json", S22 / "eval_llama32_3b_ablation_contrastive_n50.json"),
    ]
    labels = [s[0] for s in specs]
    x = np.arange(len(specs))
    w = 0.36

    wr_math = [_jload(s[1])["pillar_d"]["math500"]["acc"] * 100 for s in specs]
    ct_math = [_jload(s[2])["pillar_d"]["math500"]["acc"] * 100 for s in specs]
    wr_nq = [_jload(s[1])["pillar_a"]["nq_closed"]["em"] * 100 for s in specs]
    ct_nq = [_jload(s[2])["pillar_a"]["nq_closed"]["em"] * 100 for s in specs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    b1 = ax1.bar(x - w / 2, wr_math, w, label="wanda_reason", color="#a6bddb")
    b2 = ax1.bar(x + w / 2, ct_math, w, label="ratio_wanda_contrastive", color="#2b8cbe")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("MATH-500 (%)  [↑ better]"); ax1.set_ylim(0, 82)
    ax1.set_title("Reasoning Retention (4/4 Wins, +4 to +12 pts)")
    ax1.legend(fontsize=8.5, frameon=True)
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.8)

    b3 = ax2.bar(x - w / 2, wr_nq, w, label="wanda_reason", color="#fdae6b")
    b4 = ax2.bar(x + w / 2, ct_nq, w, label="ratio_wanda_contrastive", color="#d94801")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("NQ Closed-Book EM (%)  [↓ better]"); ax2.set_ylim(0, 16)
    ax2.set_title("Closed-Book Trivia Eviction (4/4 Lower or Tied)")
    ax2.legend(fontsize=8.5, frameon=True)
    for b in list(b3) + list(b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.8)

    fig.suptitle("Controlled Minitron Ablation Across 4 Models & 3 Architectures (150 KL Steps, n=50)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "slot23_contrastive_ablation_4arch.png", bbox_inches="tight")
    plt.close(fig)


def plot_cartridges_6way() -> None:
    q3 = _jload(S23 / "cartridge_6way_qwen3" / "results.json")["models"]["cogcore_v2"]
    l3 = _jload(S23 / "cartridge_6way_llama32" / "results.json")["models"]["cogcore_v2"]

    modes = [
        ("Text\n<evidence>", "mode1_text_cartridge"),
        ("2A: Naive\nMLP-LoRA", "mode2a_naive_mlp_lora"),
        ("2B: KL\nMLP-LoRA", "mode2b_kl_mlp_lora"),
        ("3A: Vanilla\nKV Cart.", "mode3a_vanilla_kv"),
        ("3B: Cart.++\nKL Replay", "mode3b_cartridges_pp_kl"),
        ("3C: Cart.++\n+ Router", "mode3c_cartridges_pp_routed"),
    ]

    def _get(m_dict, key, metric):
        d = m_dict[key]
        if key == "mode1_text_cartridge":
            return {"a1": d["A1_mounted_acc"], "bleed": d["cross_domain_bleed_B_on_A1"], "gsm": d["gsm8k_n25_acc"], "flip": d["A1_to_A2_cf_flip_rate"]}[metric] * 100
        return {"a1": d["A1_direct_acc"], "bleed": d["cross_domain_bleed_B_on_A1"], "gsm": d["gsm8k_n30_acc"], "flip": d["A1_to_A2_cf_flip_rate"]}[metric] * 100

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), sharey=True)
    x = np.arange(len(modes))
    w = 0.25

    for ax, md, title in [(axes[0], q3, "CogCore-v2-3B-Qwen3 (18.0 MB KV Cart.)"), (axes[1], l3, "CogCore-v2-2.3B-Llama (14.0 MB KV Cart.)")]:
        a1 = [_get(md, k, "a1") for _, k in modes]
        bleed = [_get(md, k, "bleed") for _, k in modes]
        gsm = [_get(md, k, "gsm") for _, k in modes]
        ax.bar(x - w, a1, w, label="World A1 Recall (↑)", color="#2ca02c")
        ax.bar(x, gsm, w, label="GSM8K Retained (↑)", color="#1f77b4")
        ax.bar(x + w, bleed, w, label="Cross-Domain Bleed B→A1 (↓)", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels([lb for lb, _ in modes], fontsize=7.8)
        ax.set_ylim(0, 112)
        ax.set_title(title)
        if ax is axes[0]:
            ax.set_ylabel("Score (%)")
        ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    fig.suptitle("6-Way Swappable External Memory Cartridge Shootout (n=30/world)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "slot23_cartridges_6way.png", bbox_inches="tight")
    plt.close(fig)


def plot_family_vs_parents() -> None:
    p9b = _jload(OUT_ROOT / "slot2_qwen3.5_9b" / "eval_parent_qwen3.5_9b_n100.json")
    p4b35 = _jload(OUT_ROOT / "slot1_qwen3.5_4b" / "eval_parent_qwen3.5_4b.json")
    p4b3 = _jload(OUT_ROOT / "slot19_cogcore_truth_4b" / "eval_base_qwen3_4b.json")
    pllama = _jload(OUT_ROOT / "slot11_option5_llama32" / "eval_llama32_base_n100.json")

    c9b = _jload(S22 / "eval_qwen35_9b_v21_n100.json")
    c4b35 = _merge_extra(_jload(S22 / "eval_qwen35_4b_n100.json"), S22 / "eval_qwen35_4b_d_extra_n100.json")
    c4b3 = _merge_extra(_jload(S23 / "qwen3_pareto" / "p20" / "eval_p20_n100.json"), S23 / "qwen3_pareto" / "p20" / "eval_p20_d_extra_n100.json")
    cllama = _jload(S23 / "llama32_v21" / "eval_llama32_v21_n100.json")

    labels = ["Qwen3.5\n9B → 7.2B", "Qwen3.5*\n4B → 3.4B", "Qwen3 (p20)\n4B → 3.5B", "Llama-3.2\n3B → 2.4B"]
    parents = [p9b, p4b35, p4b3, pllama]
    cores = [c9b, c4b35, c4b3, cllama]
    x = np.arange(len(labels))
    w = 0.36

    panels = [
        ("TriviaQA Closed-Book EM (↓)", lambda d: d["pillar_a"]["triviaqa_closed"]["em"] * 100, "#ff9896", "#d62728", 55),
        ("FaithEval-CF Obedience (↑)", lambda d: d["pillar_b"]["faitheval_counterfactual"]["acc"] * 100, "#c7c7c7", "#2ca02c", 95),
        ("AbstentionBench Overall (↑)", lambda d: d["pillar_b"]["abstention_suite"]["overall_acc"] * 100, "#c7e9c0", "#31a354", 98),
        ("GSM8K Accuracy (↑)", lambda d: d["pillar_d"]["gsm8k"]["acc"] * 100, "#aec7e8", "#1f77b4", 105),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    for ax, (title, fn, c_par, c_core, ylim) in zip(axes.flat, panels):
        vp = [fn(p) for p in parents]
        vc = [fn(c) for c in cores]
        bp = ax.bar(x - w / 2, vp, w, label="Monolithic Parent", color=c_par, edgecolor="#555", linewidth=0.5)
        bc = ax.bar(x + w / 2, vc, w, label="CogCore-v2 / v2.1", color=c_core, edgecolor="#333", linewidth=0.5)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(0, ylim); ax.set_ylabel("%"); ax.set_title(title)
        ax.legend(fontsize=8, frameon=True)
        for b in list(bp) + list(bc):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.6)

    fig.suptitle("CogCore-v2 Family vs. Monolithic Parents (*Qwen3.5-4B parent n=60; all others n=100)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "slot23_family_vs_parents.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_pareto_frontier()
    plot_contrastive_ablation_4arch()
    plot_cartridges_6way()
    plot_family_vs_parents()
    print(f"Generated 4 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
