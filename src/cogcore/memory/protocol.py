"""Retrieve-vs.-abstain text protocol tags, prompt formatting, and parser."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from cogcore.memory.fts_index import SearchResult

SEARCH_OPEN = "<search>"
SEARCH_CLOSE = "</search>"
EVIDENCE_OPEN = "<evidence>"
EVIDENCE_CLOSE = "</evidence>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
ABSTAIN_TAG = "<abstain/>"

_SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_ABSTAIN_RE = re.compile(r"<abstain\s*/?>", re.IGNORECASE)


@dataclass(slots=True)
class ParsedAction:
    kind: str  # "search" | "answer" | "abstain" | "raw"
    content: str


def parse_model_action(text: str) -> ParsedAction:
    """Parse the model's emitted action tag in priority order."""
    if m := _SEARCH_RE.search(text):
        return ParsedAction(kind="search", content=m.group(1).strip())
    if _ABSTAIN_RE.search(text):
        return ParsedAction(kind="abstain", content="")
    if m := _ANSWER_RE.search(text):
        return ParsedAction(kind="answer", content=m.group(1).strip())
    return ParsedAction(kind="raw", content=text.strip())


def format_evidence(results: Sequence[SearchResult], max_chars_per_hit: int = 320) -> str:
    """Format retrieved passages into a bounded <evidence>...</evidence> block."""
    if not results:
        return f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}"
    lines = []
    for idx, res in enumerate(results, start=1):
        snippet = res.text.strip()
        if max_chars_per_hit > 0 and len(snippet) > max_chars_per_hit:
            snippet = snippet[: max_chars_per_hit - 3].rstrip() + "..."
        lines.append(f"[{idx}] {res.title}: {snippet}")
    return f"{EVIDENCE_OPEN}\n" + "\n".join(lines) + f"\n{EVIDENCE_CLOSE}"


def build_rag_prompt(question: str, evidence_blocks: Sequence[str] | None = None) -> str:
    """Build a standardized prompt for retrieve-or-abstain episodes."""
    parts = [
        "Answer the question using only retrieved evidence or provided context. "
        "Emit <search>query</search> to look up facts, <answer>final answer</answer> "
        "when supported, or <abstain/> if evidence is missing or contradictory.",
        f"Question: {question}",
    ]
    if evidence_blocks:
        parts.extend(evidence_blocks)
    return "\n".join(parts)
