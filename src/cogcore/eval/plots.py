"""Headless Matplotlib plotting utilities for WP1-WP3 diagnostic figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_pmin_curve(
    results: Sequence[dict[str, Any]] | Path | str,
    out_path: Path | str,
) -> Path:
    """Plot P_min trivia decay vs. reasoning retention, faithfulness, and throughput."""
    if isinstance(results, (str, Path)):
        rows = json.loads(Path(results).read_text(encoding="utf-8"))
    else:
        rows = list(results)

    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(str(row["method"]), []).append(row)

    has_em = any("closed_book_trivia_em" in r for r in rows)
    n_panels = 3 if has_em else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.5), dpi=140)
    if n_panels == 2:
        ax_acc, ax_speed = axes
        ax_cf = None
    else:
        ax_acc, ax_cf, ax_speed = axes

    for method, items in sorted(by_method.items()):
        items = sorted(items, key=lambda r: float(r["prune_ratio"]))
        ratios = [float(r["prune_ratio"]) * 100.0 for r in items]
        tok_s = [float(r.get("tokens_per_sec", 0.0)) for r in items]

        if has_em:
            trivia = [float(r.get("closed_book_trivia_em", 0.0)) for r in items]
            deduct = [float(r.get("in_context_deduction_em", 0.0)) for r in items]
            multihop = [float(r.get("memory_grounded_em", 0.0)) for r in items]
            ax_acc.plot(ratios, deduct, marker="o", linewidth=2.0, label=f"{method} (deduction)")
            ax_acc.plot(ratios, multihop, marker="^", linewidth=1.6, linestyle="-.", label=f"{method} (grounded)")
            ax_acc.plot(ratios, trivia, marker="s", linestyle="--", alpha=0.8, label=f"{method} (trivia)")

            if ax_cf is not None:
                faith = [float(r.get("counterfactual_faithfulness", 0.0)) for r in items]
                override = [float(r.get("parametric_override_rate", 0.0)) for r in items]
                ax_cf.plot(ratios, faith, marker="o", linewidth=2.0, label=f"{method} (faithful)")
                ax_cf.plot(ratios, override, marker="x", linestyle="--", alpha=0.75, label=f"{method} (override)")
        else:
            trivia = [float(r.get("closed_book_trivia_score", 0.0)) for r in items]
            reason = [float(r.get("reasoning_score", 0.0)) for r in items]
            ax_acc.plot(ratios, reason, marker="o", linewidth=2.0, label=f"{method} (reasoning)")
            ax_acc.plot(ratios, trivia, marker="s", linestyle="--", alpha=0.75, label=f"{method} (trivia)")

        ax_speed.plot(ratios, tok_s, marker="^", linewidth=2.0, label=method)

    ax_acc.set_title("P_min Curve: Trivia vs. Reasoning")
    ax_acc.set_xlabel("MLP Neurons Pruned (%)")
    ax_acc.set_ylabel("Exact Match" if has_em else "Normalized Score")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(fontsize=7)

    if ax_cf is not None:
        ax_cf.set_title("Counterfactual Faithfulness vs. Override")
        ax_cf.set_xlabel("MLP Neurons Pruned (%)")
        ax_cf.set_ylabel("Rate")
        ax_cf.grid(True, alpha=0.3)
        ax_cf.legend(fontsize=7)

    ax_speed.set_title("Physical Compaction Throughput")
    ax_speed.set_xlabel("MLP Neurons Pruned (%)")
    ax_speed.set_ylabel("Tokens / sec")
    ax_speed.grid(True, alpha=0.3)
    ax_speed.legend(fontsize=7)

    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)
    return dest


def plot_wp2_diagnostics(summary: dict[str, Any], out_path: Path | str) -> Path:
    """Plot WP2 Pareto frontier, compute-matched CoT vs. latent loops, and depth by difficulty."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=140)
    ax_pareto, ax_cmp, ax_depth = axes

    # Panel 1: Pareto frontier (Accuracy vs. Mean Executed Depth T_bar)
    pareto = summary.get("pareto_points", [])
    if pareto:
        fixed = [p for p in pareto if p.get("kind") == "fixed"]
        adaptive = [p for p in pareto if p.get("kind") == "adaptive"]
        if fixed:
            fixed = sorted(fixed, key=lambda x: x["mean_depth"])
            ax_pareto.plot(
                [x["mean_depth"] for x in fixed],
                [x["accuracy"] for x in fixed],
                marker="s",
                linestyle="--",
                linewidth=2.0,
                label="Fixed depth T=1..T_max",
            )
        if adaptive:
            adaptive = sorted(adaptive, key=lambda x: x["mean_depth"])
            ax_pareto.plot(
                [x["mean_depth"] for x in adaptive],
                [x["accuracy"] for x in adaptive],
                marker="o",
                linewidth=2.2,
                label="Adaptive halting (tau sweep)",
            )
    ax_pareto.set_title("Pareto: Accuracy vs. Mean Depth")
    ax_pareto.set_xlabel("Mean Executed Loops (T_bar)")
    ax_pareto.set_ylabel("Overall Accuracy")
    ax_pareto.grid(True, alpha=0.3)
    ax_pareto.legend(fontsize=8)

    # Panel 2: Compute-matched comparison (Accuracy vs. ms/example)
    controls = summary.get("controls", {})
    for name, row in controls.items():
        ax_cmp.scatter(
            row.get("ms_per_example", 0.0),
            row.get("overall_accuracy", 0.0),
            s=90,
            label=f"{name} ({row.get('mean_rel_flops', 1.0):.2f}x FLOPs)",
        )
        ax_cmp.annotate(
            name,
            (row.get("ms_per_example", 0.0), row.get("overall_accuracy", 0.0)),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    ax_cmp.set_title("Compute-Matched: Latent Loops vs. CoT")
    ax_cmp.set_xlabel("Wall-Clock Latency (ms / example)")
    ax_cmp.set_ylabel("Overall Accuracy")
    ax_cmp.grid(True, alpha=0.3)
    ax_cmp.legend(fontsize=7)

    # Panel 3: Token-level executed depth by difficulty d
    by_diff = summary.get("adaptive_by_difficulty", {})
    if by_diff:
        diffs = sorted(int(k) for k in by_diff.keys())
        gen_d = [float(by_diff[str(d)]["mean_gen_depth"]) for d in diffs]
        prm_d = [float(by_diff[str(d)]["mean_prompt_depth"]) for d in diffs]
        ax_depth.plot(diffs, gen_d, marker="o", linewidth=2.0, label="Generated answer tokens")
        ax_depth.plot(diffs, prm_d, marker="^", linestyle="--", linewidth=1.8, label="Prompt filler tokens")
    ax_depth.set_title("Executed Depth by Difficulty & Token Role")
    ax_depth.set_xlabel("Reasoning Hops (d)")
    ax_depth.set_ylabel("Mean Executed Loops")
    ax_depth.grid(True, alpha=0.3)
    ax_depth.legend(fontsize=8)

    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)
    return dest


def plot_wp3_diagnostics(summary: dict[str, Any], out_path: Path | str) -> Path:
    """Plot WP3 before-vs-after accuracy by task, GRPO training curves, and depth Pareto frontier."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=140)
    ax_bar, ax_curve, ax_pareto = axes

    # Panel 1: Before vs. After RLVR accuracy by task
    before_tasks = summary.get("before", {}).get("by_task", {})
    after_tasks = summary.get("after", {}).get("by_task", {})
    tasks = sorted(set(before_tasks.keys()) | set(after_tasks.keys()))
    if tasks:
        x = list(range(len(tasks)))
        w = 0.36
        b_vals = [float(before_tasks.get(t, {}).get("accuracy", 0.0)) for t in tasks]
        a_vals = [float(after_tasks.get(t, {}).get("accuracy", 0.0)) for t in tasks]
        ax_bar.bar([i - w / 2 for i in x], b_vals, width=w, label="Before RLVR")
        ax_bar.bar([i + w / 2 for i in x], a_vals, width=w, label="After RLVR")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(tasks, rotation=20, ha="right", fontsize=8)
    ax_bar.set_ylim(0.0, 1.05)
    ax_bar.set_title("WP3: Accuracy by Task (Before vs. After)")
    ax_bar.set_ylabel("Accuracy")
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.legend(fontsize=8)

    # Panel 2: GRPO reward & adaptive depth trajectory
    hist = summary.get("train_history", [])
    if hist:
        steps = [int(r["step"]) for r in hist]
        rews = [float(r["mean_reward"]) for r in hist]
        pass_r = [float(r["pass_rate"]) for r in hist]
        depths = [float(r["mean_gen_depth"]) for r in hist]
        ax_curve.plot(steps, rews, marker="o", markersize=3, linewidth=1.8, label="Mean reward")
        ax_curve.plot(steps, pass_r, marker="s", markersize=3, linewidth=1.8, label="Pass rate")
        ax2 = ax_curve.twinx()
        ax2.plot(steps, depths, color="tab:green", linestyle="--", linewidth=1.6, label="Mean gen depth")
        ax2.set_ylabel("Mean Gen Depth", color="tab:green")
    ax_curve.set_title("WP3 GRPO Trajectory")
    ax_curve.set_xlabel("GRPO Step")
    ax_curve.set_ylabel("Reward / Pass Rate")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(loc="lower right", fontsize=8)

    # Panel 3: Depth Pareto Before vs. After RLVR
    for label, section_key, style in (
        ("Before RLVR", "before", "--"),
        ("After RLVR", "after", "-"),
    ):
        pareto = summary.get(section_key, {}).get("pareto_points", [])
        if pareto:
            pts = sorted(pareto, key=lambda p: p["mean_depth"])
            ax_pareto.plot(
                [p["mean_depth"] for p in pts],
                [p["accuracy"] for p in pts],
                marker="o",
                linestyle=style,
                linewidth=2.0,
                label=label,
            )
    ax_pareto.set_title("Accuracy vs. Mean Depth Pareto")
    ax_pareto.set_xlabel("Mean Executed Loops")
    ax_pareto.set_ylabel("Accuracy")
    ax_pareto.grid(True, alpha=0.3)
    ax_pareto.legend(fontsize=8)

    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)
    return dest
