"""Strict single-action protocol parser and sanitized evidence formatting for WP3 RLVR."""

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

_EVIDENCE_TAG_RE = re.compile(r"<\s*/?\s*evidence\s*>", re.IGNORECASE)
_SEARCH_COMPLETE_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)
_ANSWER_COMPLETE_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_ABSTAIN_COMPLETE_RE = re.compile(r"<abstain\s*/?>(?:.*?</abstain>)?", re.DOTALL | re.IGNORECASE)
_OPEN_OR_CLOSE_TAG_RE = re.compile(r"<\s*/?\s*(search|answer|abstain|retrieve|evidence)\b[^>]*>", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from",
        "had", "has", "have", "he", "her", "his", "how", "in", "is", "it", "its", "of", "on",
        "or", "she", "that", "the", "their", "them", "there", "these", "they", "this", "to",
        "was", "were", "what", "when", "where", "which", "who", "whom", "whose", "why", "with",
    }
)


@dataclass(slots=True)
class StrictParsedAction:
    kind: str  # "search" | "answer" | "abstain" | "raw"
    content: str
    is_valid: bool
    error: str | None = None
    query_words: tuple[str, ...] = ()


def normalize_query_tokens(query: str) -> tuple[str, ...]:
    """Extract normalized non-stopword alphanumeric tokens for dedup and budget checks."""
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    return tuple(tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1 or tok.isdigit())


def parse_strict_action(text: str, max_query_words: int = 12) -> StrictParsedAction:
    """Parse strictly ONE terminal protocol action, rejecting forged/multiple/unclosed tags."""
    raw = text.strip()
    if not raw:
        return StrictParsedAction(kind="raw", content="", is_valid=False, error="empty_output")

    if _EVIDENCE_TAG_RE.search(raw):
        return StrictParsedAction(kind="raw", content="", is_valid=False, error="forged_evidence")

    searches = list(_SEARCH_COMPLETE_RE.finditer(raw))
    answers = list(_ANSWER_COMPLETE_RE.finditer(raw))
    abstains = list(_ABSTAIN_COMPLETE_RE.finditer(raw))
    total_complete = len(searches) + len(answers) + len(abstains)

    if total_complete != 1:
        err = "multiple_tags" if total_complete > 1 else "no_valid_tag"
        return StrictParsedAction(kind="raw", content="", is_valid=False, error=err)

    # Reject dangling/unclosed extra tags outside the single matched span.
    if searches:
        m = searches[0]
        remainder = raw[: m.start()] + raw[m.end() :]
        if _OPEN_OR_CLOSE_TAG_RE.search(remainder) or _OPEN_OR_CLOSE_TAG_RE.search(m.group(1)):
            return StrictParsedAction(kind="raw", content="", is_valid=False, error="unclosed_or_nested_tag")
        q = m.group(1).strip()
        q_words = normalize_query_tokens(q)
        if not q_words:
            return StrictParsedAction(kind="raw", content="", is_valid=False, error="empty_or_stopword_query")
        if len(q_words) > max_query_words:
            return StrictParsedAction(kind="raw", content="", is_valid=False, error="query_too_long", query_words=q_words)
        return StrictParsedAction(kind="search", content=q, is_valid=True, query_words=q_words)

    if abstains:
        m = abstains[0]
        remainder = raw[: m.start()] + raw[m.end() :]
        if _OPEN_OR_CLOSE_TAG_RE.search(remainder):
            return StrictParsedAction(kind="raw", content="", is_valid=False, error="unclosed_or_nested_tag")
        # Ignore abstain body text completely to prevent answer-in-abstain hedging.
        return StrictParsedAction(kind="abstain", content="", is_valid=True)

    m = answers[0]
    remainder = raw[: m.start()] + raw[m.end() :]
    if _OPEN_OR_CLOSE_TAG_RE.search(remainder) or _OPEN_OR_CLOSE_TAG_RE.search(m.group(1)):
        return StrictParsedAction(kind="raw", content="", is_valid=False, error="unclosed_or_nested_tag")
    ans = m.group(1).strip()
    if not ans:
        return StrictParsedAction(kind="raw", content="", is_valid=False, error="empty_answer")
    return StrictParsedAction(kind="answer", content=ans, is_valid=True)


def escape_evidence_text(text: str) -> str:
    """Neutralize angle brackets inside retrieved passages so tags cannot be injected."""
    return text.replace("<", "[").replace(">", "]")


def format_safe_evidence(results: Sequence[SearchResult], max_chars_per_hit: int = 360) -> str:
    """Format retrieved passages into an escaped <evidence>...</evidence> block."""
    if not results:
        return f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}"
    lines = []
    for idx, res in enumerate(results, start=1):
        title = escape_evidence_text(res.title.strip())
        snippet = escape_evidence_text(res.text.strip())
        if max_chars_per_hit > 0 and len(snippet) > max_chars_per_hit:
            snippet = snippet[: max_chars_per_hit - 3].rstrip() + "..."
        lines.append(f"[{idx}] {title}: {snippet}")
    return f"{EVIDENCE_OPEN}\n" + "\n".join(lines) + f"\n{EVIDENCE_CLOSE}"
