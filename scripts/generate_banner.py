#!/usr/bin/env python3
"""Generate a crisp 300-DPI dark obsidian hero banner for the Cognitive Core GitHub README."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parents[1] / "docs" / "figures" / "cogcore_banner.png"


def _rounded(ax, x, y, w, h, fc, ec="#334155", lw=1.2, r=0.14, alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color="#64748B", lw=1.5, ls="-", rad=0.0, zorder=3):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)


def generate_banner(out_path: Path = OUT_PATH) -> Path:
    fig = plt.figure(figsize=(12.0, 3.2), dpi=300, facecolor="#0B1120")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0B1120")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    # Outer crisp frame
    _rounded(ax, 0.08, 0.08, 11.84, 3.04, fc="#0B1120", ec="#1E293B", lw=1.6, r=0.18, zorder=0)

    # Subtle architectural dot grid on right half
    for gx in [i * 0.4 for i in range(16, 30)]:
        for gy in [j * 0.4 for j in range(1, 8)]:
            ax.plot(gx, gy, ".", color="#1E293B", markersize=1.6, zorder=1)

    # Subtle accent bar on left
    _rounded(ax, 0.48, 0.52, 0.07, 2.16, fc="#38BDF8", ec="none", r=0.035, zorder=2)

    # Soft glow circle behind right schematic
    glow = plt.Circle((9.15, 1.62), 1.55, color="#0EA5E9", alpha=0.055, zorder=1)
    ax.add_patch(glow)
    glow2 = plt.Circle((10.45, 2.25), 0.95, color="#10B981", alpha=0.055, zorder=1)
    ax.add_patch(glow2)

    # Left typography
    ax.text(
        0.78, 2.48,
        "OPEN-WEIGHT BOOKLESS REASONING ENGINE",
        color="#38BDF8", fontsize=8.4, fontweight="bold",
        fontfamily="DejaVu Sans", va="center", ha="left", zorder=4,
    )
    ax.text(
        0.76, 1.84,
        "Cognitive Core",
        color="#F8FAFC", fontsize=33.5, fontweight="bold",
        fontfamily="DejaVu Sans", va="center", ha="left", zorder=4,
    )
    ax.text(
        0.78, 1.24,
        "Decoupled Reasoning Cores  ·  Swappable Knowledge Cartridges",
        color="#94A3B8", fontsize=11.0, fontweight="normal",
        fontfamily="DejaVu Sans", va="center", ha="left", zorder=4,
    )

    # 3 sleek stat pills (verified v2.1 / CogCore-1.3 numbers)
    pills = [
        (0.78, 2.02, "+46.5 pts 2×2 Causal Proof", "#10B981", "#064E3B"),
        (2.90, 1.92, "100% SciFact FAE Flip", "#38BDF8", "#0C4A6E"),
        (4.92, 2.18, "97.5–100% KV (N=1,000)", "#A78BFA", "#2E1065"),
    ]
    for px, pw, label, fg, bg in pills:
        _rounded(ax, px, 0.56, pw, 0.36, fc=bg, ec=fg, lw=1.0, r=0.14, alpha=0.92, zorder=3)
        ax.text(
            px + pw / 2, 0.74, label,
            color="#F1F5F9", fontsize=7.6, fontweight="bold",
            fontfamily="DejaVu Sans", va="center", ha="center", zorder=4,
        )

    # Vertical hairline separator
    ax.plot([7.28, 7.28], [0.44, 2.76], color="#1E293B", lw=1.1, zorder=2)

    # Right schematic: Query -> 3-Way Router -> Bookless Core <-> Swappable Cartridges / Abstain
    # Query box
    _rounded(ax, 7.56, 1.38, 0.92, 0.52, fc="#111827", ec="#475569", lw=1.1, r=0.10)
    ax.text(8.02, 1.64, "Query", color="#E2E8F0", fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=4)

    # 3-Way Router box
    _rounded(ax, 8.76, 1.24, 1.18, 0.80, fc="#0F172A", ec="#38BDF8", lw=1.35, r=0.12)
    ax.text(9.35, 1.75, "3-Way", color="#38BDF8", fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(9.35, 1.50, "Router", color="#E2E8F0", fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=4)

    # Top: Bookless Core
    _rounded(ax, 10.28, 2.12, 1.34, 0.62, fc="#0C2438", ec="#38BDF8", lw=1.4, r=0.12)
    ax.text(10.95, 2.52, "Bookless Core", color="#F8FAFC", fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(10.95, 2.29, "2.4B – 7.9B  (Drop-In)", color="#7DD3FC", fontsize=6.4, ha="center", va="center", zorder=4)

    # Middle: Cartridge A / B (pluggable)
    _rounded(ax, 10.28, 1.30, 1.34, 0.62, fc="#06281F", ec="#10B981", lw=1.4, r=0.12)
    ax.text(10.95, 1.70, "Cartridge A / B", color="#ECFDF5", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(10.95, 1.47, ".cartridge · .kvcart", color="#6EE7B7", fontsize=6.3, ha="center", va="center", zorder=4)

    # Bottom: Strict Abstain
    _rounded(ax, 10.28, 0.48, 1.34, 0.60, fc="#23121E", ec="#F43F5E", lw=1.25, r=0.12)
    ax.text(10.95, 0.87, "Strict Abstain", color="#FFE4E6", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(10.95, 0.64, "0-Token Guard", color="#FDA4AF", fontsize=6.3, ha="center", va="center", zorder=4)

    # Small arrows
    _arrow(ax, 8.48, 1.64, 8.76, 1.64, color="#94A3B8", lw=1.35)
    _arrow(ax, 9.94, 1.84, 10.28, 2.38, color="#38BDF8", lw=1.35, rad=-0.08)
    _arrow(ax, 9.94, 1.64, 10.28, 1.62, color="#10B981", lw=1.35)
    _arrow(ax, 9.94, 1.42, 10.28, 0.80, color="#F43F5E", lw=1.25, rad=0.08)

    # Bidirectional plug between Core & Cartridge
    _arrow(ax, 10.95, 1.92, 10.95, 2.12, color="#34D399", lw=1.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#0B1120")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_banner()
    print(f"[OK] {p} ({p.stat().st_size / 1024:.1f} KB)")
