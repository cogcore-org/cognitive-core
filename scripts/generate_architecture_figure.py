#!/usr/bin/env python3
"""Generate a publication-grade 300-DPI human-readable architecture diagram for Cognitive Core."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parents[1] / "docs" / "figures" / "cogcore_architecture.png"


def _box(ax, x, y, w, h, fc, ec, lw=1.35, r=0.14, alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color, lw=1.7, rad=0.0, ls="-", zorder=3):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.6",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(a)


def _pill(ax, x, y, w, h, text, fc, ec, tc, fs=6.8, bold=True, zorder=5):
    _box(ax, x, y, w, h, fc=fc, ec=ec, lw=0.9, r=0.10, zorder=zorder)
    ax.text(
        x + w / 2, y + h / 2, text,
        color=tc, fontsize=fs, fontweight="bold" if bold else "normal",
        ha="center", va="center", zorder=zorder + 1,
    )


def generate_architecture_figure(out_path: Path = OUT_PATH) -> Path:
    fig = plt.figure(figsize=(13.6, 6.2), dpi=300, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Outer crisp card frame (legible on both GitHub light & dark themes)
    _box(ax, 0.10, 0.10, 13.40, 6.00, fc="#F8FAFC", ec="#CBD5E1", lw=1.5, r=0.18, zorder=0)

    # Header
    ax.text(
        0.48, 5.74, "COGNITIVE CORE ARCHITECTURE",
        color="#0284C7", fontsize=8.5, fontweight="bold", ha="left", va="center",
    )
    ax.text(
        0.48, 5.42, "Bookless Reasoning Engine + Swappable External Knowledge",
        color="#0F172A", fontsize=17.0, fontweight="bold", ha="left", va="center",
    )
    ax.text(
        13.12, 5.56, "Drop-in: Ollama · llama.cpp · vLLM · transformers · MCP",
        color="#64748B", fontsize=8.0, fontweight="bold", ha="right", va="center",
    )

    # ==================== TOP CONTRAST STRIP ====================
    # Left: Standard Dense LLM
    _box(ax, 0.48, 4.30, 6.08, 0.84, fc="#FEF2F2", ec="#FCA5A5", lw=1.25, r=0.12, zorder=2)
    _pill(ax, 0.66, 4.78, 1.88, 0.25, "STANDARD DENSE LLM", "#FEE2E2", "#EF4444", "#B91C1C", fs=6.3)
    ax.text(
        0.68, 4.53,
        "Facts + Reasoning tangled in shared MLP weights  →  stale priors override new docs & waste capacity.",
        color="#7F1D1D", fontsize=7.65, ha="left", va="center", zorder=4,
    )

    # Right: Cognitive Core
    _box(ax, 6.96, 4.30, 6.16, 0.84, fc="#ECFDF5", ec="#6EE7B7", lw=1.25, r=0.12, zorder=2)
    _pill(ax, 7.14, 4.78, 2.52, 0.25, "COGNITIVE CORE  (\"CPU + HARD DRIVE\")", "#D1FAE5", "#10B981", "#047857", fs=6.3)
    ax.text(
        7.16, 4.53,
        "Uniform −20% to −38% MLP trim evicts trivia  +  pluggable cartridges  →  0.0% override, instant hot-swap.",
        color="#064E3B", fontsize=7.65, ha="left", va="center", zorder=4,
    )

    # Section divider label
    ax.text(
        0.48, 3.96, "HOW IT HANDLES THREE REAL QUERIES AT RUNTIME",
        color="#475569", fontsize=7.5, fontweight="bold", ha="left", va="center",
    )
    ax.plot([3.95, 13.12], [3.96, 3.96], color="#E2E8F0", lw=1.1, zorder=1)

    # ==================== COLUMN HEADERS ====================
    col_lbls = [
        (1.62, "1. USER QUERY"),
        (4.12, "2. 3-WAY ROUTER"),
        (6.72, "3. EXTERNAL MEMORY"),
        (9.38, "4. BOOKLESS CORE"),
        (11.98, "5. VERIFIED OUTPUT"),
    ]
    for cx, txt in col_lbls:
        ax.text(cx, 3.68, txt, color="#64748B", fontsize=6.7, fontweight="bold", ha="center", va="center")

    # ==================== CENTRAL ROUTER HUB ====================
    _box(ax, 3.30, 0.56, 1.64, 2.86, fc="#0F172A", ec="#0284C7", lw=1.7, r=0.16, zorder=3)
    ax.text(4.12, 2.48, "3-Way", color="#38BDF8", fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(4.12, 2.18, "Router", color="#F8FAFC", fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(4.12, 1.84, "0.1 ms pre-LLM gate", color="#94A3B8", fontsize=6.8, ha="center", va="center", zorder=5)
    ax.plot([3.58, 4.66], [1.62, 1.62], color="#334155", lw=1.0, zorder=4)
    ax.text(4.12, 1.38, "• Pure Logic?", color="#7DD3FC", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(4.12, 1.13, "• Match Cartridge?", color="#6EE7B7", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(4.12, 0.88, "• Missing / OOD?", color="#FDA4AF", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=5)

    # ==================== LANE 1: PURE REASONING BYPASS (TOP, BLUE) ====================
    y1, h = 2.66, 0.78
    _box(ax, 0.42, y1 - 0.06, 2.40, h + 0.12, fc="#EFF6FF", ec="#93C5FD", lw=1.2, r=0.12)
    ax.text(1.62, y1 + 0.50, "Math / Code / Logic", color="#1D4ED8", fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(1.62, y1 + 0.25, "\"What is 17 × 24?\"", color="#0F172A", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=4)

    _box(ax, 5.56, y1, 2.32, h, fc="#EFF6FF", ec="#60A5FA", lw=1.2, r=0.12)
    ax.text(6.72, y1 + 0.49, "Bypass Memory  (0 ms)", color="#1D4ED8", fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(6.72, y1 + 0.25, "No retrieval · unplugged core", color="#334155", fontsize=6.7, ha="center", va="center", zorder=4)

    _box(ax, 8.26, y1, 2.24, h, fc="#0C2438", ec="#0284C7", lw=1.35, r=0.12)
    ax.text(9.38, y1 + 0.49, "Bookless Core", color="#F8FAFC", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(9.38, y1 + 0.25, "2.4B–7.9B  ·  direct <think>", color="#7DD3FC", fontsize=6.5, ha="center", va="center", zorder=4)

    _box(ax, 10.88, y1 - 0.04, 2.22, h + 0.08, fc="#FFFFFF", ec="#3B82F6", lw=1.35, r=0.12)
    ax.text(11.99, y1 + 0.50, "\"408\"", color="#1E3A8A", fontsize=11.0, fontweight="bold", ha="center", va="center", zorder=4)
    _pill(ax, 11.06, y1 + 0.08, 1.86, 0.23, "92% GSM8K · 90% ARC-C", "#DBEAFE", "#60A5FA", "#1E40AF", fs=5.95)

    _arrow(ax, 2.82, y1 + h / 2, 3.30, y1 + h / 2, "#2563EB", lw=1.7)
    _arrow(ax, 4.94, y1 + h / 2, 5.56, y1 + h / 2, "#2563EB", lw=1.7)
    _arrow(ax, 7.88, y1 + h / 2, 8.26, y1 + h / 2, "#2563EB", lw=1.7)
    _arrow(ax, 10.50, y1 + h / 2, 10.88, y1 + h / 2, "#2563EB", lw=1.7)

    # ==================== LANE 2: SWAPPABLE CARTRIDGE (MIDDLE, EMERALD) ====================
    y2 = 1.60
    _box(ax, 0.42, y2 - 0.06, 2.40, h + 0.12, fc="#ECFDF5", ec="#6EE7B7", lw=1.2, r=0.12)
    ax.text(1.62, y2 + 0.50, "Amended Policy / Fact", color="#047857", fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(1.62, y2 + 0.25, "\"Breach reporting window?\"", color="#0F172A", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=4)

    _box(ax, 5.56, y2, 2.32, h, fc="#ECFDF5", ec="#10B981", lw=1.45, r=0.12)
    ax.text(6.72, y2 + 0.51, "Policy 2025 ↔ Policy 2026", color="#065F46", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(6.72, y2 + 0.26, ".cartridge RAG  |  .kvcart (≤96 MB)", color="#047857", fontsize=6.4, ha="center", va="center", zorder=4)

    _box(ax, 8.26, y2, 2.24, h, fc="#06281F", ec="#10B981", lw=1.45, r=0.12)
    ax.text(9.38, y2 + 0.51, "Bookless Core", color="#F8FAFC", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(9.38, y2 + 0.26, "Evidence-only grounding", color="#6EE7B7", fontsize=6.4, ha="center", va="center", zorder=4)

    _box(ax, 10.88, y2 - 0.04, 2.22, h + 0.08, fc="#FFFFFF", ec="#10B981", lw=1.4, r=0.12)
    ax.text(11.99, y2 + 0.52, "\"24 hours\" (2026 SLA)", color="#065F46", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=4)
    _pill(ax, 10.98, y2 + 0.08, 2.02, 0.23, "0% Override · 100% FAE", "#D1FAE5", "#34D399", "#065F46", fs=5.95)

    _arrow(ax, 2.82, y2 + h / 2, 3.30, y2 + h / 2, "#059669", lw=1.8)
    _arrow(ax, 4.94, y2 + h / 2, 5.56, y2 + h / 2, "#059669", lw=1.8)
    _arrow(ax, 7.88, y2 + h / 2, 8.26, y2 + h / 2, "#059669", lw=1.8)
    _arrow(ax, 10.50, y2 + h / 2, 10.88, y2 + h / 2, "#059669", lw=1.8)

    # ==================== LANE 3: STRICT ABSTAIN (BOTTOM, ROSE) ====================
    y3 = 0.56
    _box(ax, 0.42, y3 - 0.06, 2.40, h + 0.12, fc="#FFF1F2", ec="#FDA4AF", lw=1.2, r=0.12)
    ax.text(1.62, y3 + 0.50, "Missing / Contradictory", color="#BE123C", fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(1.62, y3 + 0.25, "\"Personal crypto policy?\"", color="#0F172A", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=4)

    _box(ax, 5.56, y3, 4.94, h, fc="#FFF1F2", ec="#F43F5E", lw=1.35, r=0.12)
    ax.text(8.03, y3 + 0.49, "Strict Abstain Guard  (0-Token Short-Circuit)", color="#9F1239", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(8.03, y3 + 0.25, "Skips core decoding when required evidence is absent from mounted cartridge", color="#881337", fontsize=6.65, ha="center", va="center", zorder=4)

    _box(ax, 10.88, y3 - 0.04, 2.22, h + 0.08, fc="#FFFFFF", ec="#F43F5E", lw=1.35, r=0.12)
    ax.text(11.99, y3 + 0.52, "\"Insufficient evidence\"", color="#9F1239", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=4)
    _pill(ax, 10.98, y3 + 0.08, 2.02, 0.23, "0% Bleed · 2.7% False Abst.", "#FFE4E6", "#FB7185", "#9F1239", fs=5.85)

    _arrow(ax, 2.82, y3 + h / 2, 3.30, y3 + h / 2, "#E11D48", lw=1.7)
    _arrow(ax, 4.94, y3 + h / 2, 5.56, y3 + h / 2, "#E11D48", lw=1.7)
    _arrow(ax, 10.50, y3 + h / 2, 10.88, y3 + h / 2, "#E11D48", lw=1.7)

    # Bottom caption strip
    ax.text(
        6.80, 0.28,
        "Verified across Qwen3.5 (7.2B/7.9B), Qwen3 (3.5B), and Llama-3.2 (2.8B)  ·  100% drop-in weights  ·  Zero stale-memory bleed on hot-swap",
        color="#64748B", fontsize=7.0, ha="center", va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#F8FAFC")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_architecture_figure()
    print(f"[OK] {p} ({p.stat().st_size / 1024:.1f} KB)")
