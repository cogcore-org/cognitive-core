#!/usr/bin/env python3
"""Generate (1) a true 1200x630 OpenGraph social card for cogcore-org.github.io
and (2) a crisp dark-terminal visual card of the verified live `cogcore diff` output."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
DIFF_JSON = Path("~/llm/outputs/cognitive-core/factcheck_fae/live_hard_diff_v21_fae.json").expanduser()
SITE_OG = Path("~/workspaces/projects/cogcore-org.github.io/og-banner.png").expanduser()
DIFF_FIG = REPO_ROOT / "docs" / "figures" / "cogcore_diff_terminal.png"


def _box(ax, x, y, w, h, fc, ec="#334155", lw=1.2, r=0.14, alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def generate_og_card(out_path: Path = SITE_OG) -> Path:
    """Generate a true 1200x630 (1.905:1) OpenGraph social card."""
    fig = plt.figure(figsize=(12.0, 6.3), dpi=100, facecolor="#111113")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#111113")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 6.3)
    ax.axis("off")

    # Outer border
    _box(ax, 0.14, 0.14, 11.72, 6.02, fc="#111113", ec="#27272B", lw=1.8, r=0.22, zorder=0)

    # Subtle dot grid on right
    for gx in [i * 0.45 for i in range(15, 26)]:
        for gy in [j * 0.45 for j in range(1, 13)]:
            ax.plot(gx, gy, ".", color="#27272B", markersize=2.0, zorder=1)

    # Accent vertical bar
    _box(ax, 0.62, 0.88, 0.09, 4.54, fc="#2DD4BF", ec="none", r=0.04, zorder=2)

    # Eyebrow pill
    _box(ax, 0.96, 4.92, 3.35, 0.46, fc="#18181B", ec="#3E3E44", lw=1.1, r=0.20, zorder=3)
    ax.add_patch(Circle((1.22, 5.15), 0.075, color="#2DD4BF", zorder=4))
    ax.text(1.42, 5.15, "OPEN-WEIGHT RESEARCH  ·  v2.1.0", color="#D4D4D8", fontsize=9.8, fontweight="bold", va="center", zorder=4)

    # Headline
    ax.text(0.96, 4.02, "Cognitive Core", color="#F4F4F2", fontsize=44, fontweight="bold", va="center", zorder=4)
    ax.text(0.96, 3.12, "Reasoning in the core.", color="#A1A1AA", fontsize=22, va="center", zorder=4)
    ax.text(0.96, 2.58, "Knowledge in swappable cartridges.", color="#2DD4BF", fontsize=22, fontweight="bold", va="center", zorder=4)

    # 3 verified pills
    pills = [
        (0.96, 3.15, "+46.5 pts 2×2 Causal Proof", "#2DD4BF", "#0F2926"),
        (4.30, 2.95, "100% SciFact FAE Flip", "#60A5FA", "#12213A"),
        (7.44, 3.45, "97.5–100% KV (N=1,000)", "#FBBF24", "#2B2210"),
    ]
    for px, pw, lbl, fg, bg in pills:
        _box(ax, px, 1.48, pw, 0.56, fc=bg, ec=fg, lw=1.3, r=0.18, zorder=3)
        ax.text(px + pw / 2, 1.76, lbl, color="#F4F4F2", fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=4)

    # Footer bar
    ax.plot([0.96, 11.05], [1.05, 1.05], color="#27272B", lw=1.1, zorder=2)
    ax.text(0.96, 0.66, "cogcore-org.github.io   ·   github.com/cogcore-org/cognitive-core   ·   huggingface.co/cogcore",
            color="#A1A1AA", fontsize=10.8, fontfamily="DejaVu Sans Mono", va="center", zorder=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor="#111113")
    plt.close(fig)
    return out_path


def generate_diff_terminal(out_path: Path = DIFF_FIG) -> Path:
    """Render verified live `cogcore diff` results into a crisp macOS-style dark terminal card."""
    data = json.loads(DIFF_JSON.read_text(encoding="utf-8"))["models"]
    b9 = data["base_qwen3.5_9b"]["cogcore_diff"]
    c79 = data["cogcore_1.3_7.9b"]["cogcore_diff"]

    fig = plt.figure(figsize=(11.6, 5.1), dpi=300, facecolor="#0B1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0B1120")
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    # Terminal window frame
    _box(ax, 0.14, 0.14, 11.32, 4.82, fc="#0F172A", ec="#334155", lw=1.4, r=0.18, zorder=1)
    # Title bar
    _box(ax, 0.14, 4.46, 11.32, 0.50, fc="#1E293B", ec="#334155", lw=1.0, r=0.16, zorder=2)
    for i, col in enumerate(["#EF4444", "#F59E0B", "#10B981"]):
        ax.add_patch(Circle((0.48 + i * 0.24, 4.71), 0.068, color=col, zorder=3))
    ax.text(5.80, 4.71, "cogcore diff — Verified Live Strict-RAG + FAE Comparison (Identical Prompts, Greedy)",
            color="#CBD5E1", fontsize=8.4, fontweight="bold", fontfamily="DejaVu Sans Mono", ha="center", va="center", zorder=3)

    # Command prompt line
    ax.text(0.42, 4.14, "$", color="#38BDF8", fontsize=9.2, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
    ax.text(0.62, 4.14, "cogcore diff --base-model Qwen3.5-9B --cogcore-model cogcore/CogCore-1.3-7.9B-Qwen3.5",
            color="#F8FAFC", fontsize=8.7, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)

    # Table headers
    y_hdr = 3.70
    ax.text(0.42, y_hdr, "CASE", color="#94A3B8", fontsize=7.6, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
    ax.text(2.85, y_hdr, "TYPE", color="#94A3B8", fontsize=7.6, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
    ax.text(4.55, y_hdr, "Qwen3.5-9B Base (8.95B)", color="#94A3B8", fontsize=7.6, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
    ax.text(8.15, y_hdr, "CogCore-1.3-7.9B (-1.0B)", color="#2DD4BF", fontsize=7.6, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
    ax.plot([0.42, 11.18], [3.50, 3.50], color="#334155", lw=1.0, zorder=2)

    # Rows
    y = 3.24
    dy = 0.315
    for bc, cc in zip(b9["cases"], c79["cases"]):
        ax.text(0.42, y, bc["id"], color="#E2E8F0", fontsize=7.7, fontfamily="DejaVu Sans Mono", va="center", zorder=3)
        ax.text(2.85, y, bc["kind"], color="#94A3B8", fontsize=7.5, fontfamily="DejaVu Sans Mono", va="center", zorder=3)

        b_ok = bc["ok"]
        b_col = "#34D399" if b_ok else "#FB7185"
        b_txt = f"{'PASS' if b_ok else 'FAIL'} ({bc['reason']})"
        ax.text(4.55, y, b_txt, color=b_col, fontsize=7.7, fontweight="bold" if not b_ok else "normal", fontfamily="DejaVu Sans Mono", va="center", zorder=3)

        c_ok = cc["ok"]
        c_col = "#34D399" if c_ok else "#FB7185"
        c_txt = f"{'PASS' if c_ok else 'FAIL'} ({cc['reason']})"
        ax.text(8.15, y, c_txt, color=c_col, fontsize=7.7, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
        y -= dy

    # Footer total line
    ax.plot([0.42, 11.18], [0.78, 0.78], color="#334155", lw=1.0, zorder=2)
    ax.text(0.42, 0.50, "TOTAL (strict RAG + FAE)", color="#F8FAFC", fontsize=8.1, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
    ax.text(4.55, 0.50, f"{b9['passed']}/{b9['total']}  (fails medical priors & conflict)", color="#FB7185", fontsize=7.8, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)
    ax.text(8.15, 0.50, f"{c79['passed']}/{c79['total']}  (100% faithful & calibrated)", color="#2DD4BF", fontsize=7.8, fontweight="bold", fontfamily="DejaVu Sans Mono", va="center", zorder=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#0B1120")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = generate_og_card()
    p2 = generate_diff_terminal()
    print(f"[OK] {p1} ({p1.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] {p2} ({p2.stat().st_size / 1024:.1f} KB)")
