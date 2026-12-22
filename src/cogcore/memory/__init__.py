"""Disk-backed external memory index and retrieve/abstain protocol helpers."""

from cogcore.memory.fts_index import Passage, SearchResult, SQLiteFTSIndex
from cogcore.memory.protocol import (
    ABSTAIN_TAG,
    ANSWER_CLOSE,
    ANSWER_OPEN,
    EVIDENCE_CLOSE,
    EVIDENCE_OPEN,
    SEARCH_CLOSE,
    SEARCH_OPEN,
    ParsedAction,
    build_rag_prompt,
    format_evidence,
    parse_model_action,
)

__all__ = [
    "ABSTAIN_TAG",
    "ANSWER_CLOSE",
    "ANSWER_OPEN",
    "EVIDENCE_CLOSE",
    "EVIDENCE_OPEN",
    "ParsedAction",
    "Passage",
    "SEARCH_CLOSE",
    "SEARCH_OPEN",
    "SQLiteFTSIndex",
    "SearchResult",
    "build_rag_prompt",
    "format_evidence",
    "parse_model_action",
]
