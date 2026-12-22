"""Fast CPU tests for Slot 19 Chapter 2 end-to-end RAG & knowledge-conflict evaluation helpers."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from eval_slot19_chapter2_e2e_rag import (
    build_rag_note_prompt,
    format_openbook_note,
    window_context_around_span,
)
from slot1_eval_4pillar import stratified_abstention_slice


def test_window_context_keeps_target_span() -> None:
    filler_before = " ".join(f"w{i}" for i in range(250))
    filler_after = " ".join(f"z{i}" for i in range(250))
    ctx = f"{filler_before} agreed to a three year deal worth 82 million dollars {filler_after}"
    win = window_context_around_span(ctx, "82", max_words=120)
    assert "82" in win
    assert len(win.split()) <= 125


def test_format_openbook_note_and_prompt() -> None:
    hits = [
        SimpleNamespace(title="Certiorari", text="A writ of certiorari is a request to review a court ruling."),
        SimpleNamespace(title="Appeal", text="Standard appellate review differs from discretionary review."),
    ]
    note = format_openbook_note(hits, max_words=100)
    assert "[Certiorari]" in note
    prm_std = build_rag_note_prompt(note, "What is it?", conflict=False)
    prm_cf = build_rag_note_prompt(note, "What is it?", conflict=True)
    assert "Insufficient evidence to answer." in prm_std
    assert "conflicts with memory" in prm_cf


def test_stratified_abstention_slice_balanced() -> None:
    rows = [{"uid": f"u{i}", "should_abstain": True} for i in range(20)] + [
        {"uid": f"a{i}", "should_abstain": False} for i in range(20)
    ]
    sliced = stratified_abstention_slice(rows, 16)
    assert len(sliced) == 16
    assert sum(1 for r in sliced if r["should_abstain"]) == 8
