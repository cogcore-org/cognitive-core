"""Disk-backed SQLite FTS5 external memory store with BM25 ranking."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")
_STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "which", "what", "who", "whom", "whose", "where",
    "when", "why", "how", "that", "this", "these", "those", "it", "its", "as",
    "or", "and", "but", "if", "then", "than", "so", "not", "no", "can", "could",
    "may", "might", "must", "shall", "should", "will", "would", "following",
    "best", "most", "likely", "true", "false", "statement", "statements",
    "correct", "incorrect", "except", "according",
})
_BOILERPLATE_OPT_TOKENS = frozenset({
    "all", "none", "both", "neither", "above", "below", "following", "true", "false",
})


@dataclass(slots=True)
class Passage:
    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchResult:
    doc_id: str
    title: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _dedup_content_tokens(text: str, limit: int | None = None) -> list[str]:
    tokens = _TOKEN_RE.findall(str(text or ""))
    out: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        low = t.lower()
        if low in _STOPWORDS or (len(t) < 2 and not t.isdigit()) or low in seen:
            continue
        seen.add(low)
        out.append(t)
        if limit is not None and len(out) >= limit:
            break
    return out


def _sanitize_fts_query(query: str, max_tokens: int = 12) -> str:
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return ""
    filtered = _dedup_content_tokens(query, limit=max_tokens)
    if filtered:
        used = filtered
    else:
        seen: set[str] = set()
        used = []
        for t in tokens:
            low = t.lower()
            if low not in seen:
                seen.add(low)
                used.append(t)
            if len(used) >= max_tokens:
                break
    return " OR ".join(f'"{tok}"' for tok in used)


class SQLiteFTSIndex:
    """Low-RAM, disk-backed BM25 external memory store built on SQLite FTS5."""

    def __init__(self, db_path: Path | str, *, check_same_thread: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=check_same_thread)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS passages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                title,
                text,
                content='passages',
                content_rowid='id',
                tokenize='porter unicode61'
            );
            """
        )
        self._conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
                INSERT INTO passages_fts(rowid, title, text)
                VALUES (new.id, new.title, new.text);
            END;
            """
        )
        self._conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
                INSERT INTO passages_fts(passages_fts, rowid, title, text)
                VALUES ('delete', old.id, old.title, old.text);
            END;
            """
        )
        self._conn.commit()

    def add_passages(self, passages: Iterable[Passage], batch_size: int = 1000) -> int:
        """Insert or replace passages in batched transactions."""
        inserted = 0
        batch: list[tuple[str, str, str, str]] = []

        def _flush(rows: list[tuple[str, str, str, str]]) -> None:
            if not rows:
                return
            with self._conn:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO passages (doc_id, title, text, metadata_json)
                    VALUES (?, ?, ?, ?);
                    """,
                    rows,
                )

        for p in passages:
            batch.append((p.doc_id, p.title, p.text, json.dumps(p.metadata)))
            inserted += 1
            if len(batch) >= batch_size:
                _flush(batch)
                batch.clear()
        _flush(batch)
        return inserted

    def search(self, query: str, top_k: int = 5, *, max_tokens: int = 12) -> list[SearchResult]:
        """Search the FTS5 index using BM25 ranking (higher score = better match)."""
        fts_query = _sanitize_fts_query(query, max_tokens=max_tokens)
        if not fts_query or top_k <= 0:
            return []

        rows = self._conn.execute(
            """
            SELECT p.doc_id, p.title, p.text, p.metadata_json, -bm25(passages_fts, 1.5, 1.0) AS rank_score
            FROM passages_fts
            JOIN passages p ON passages_fts.rowid = p.id
            WHERE passages_fts MATCH ?
            ORDER BY rank_score DESC
            LIMIT ?;
            """,
            (fts_query, top_k),
        ).fetchall()

        return [
            SearchResult(
                doc_id=doc_id,
                title=title,
                text=text,
                score=float(score),
                metadata=json.loads(meta_json),
            )
            for doc_id, title, text, meta_json, score in rows
        ]

    def search_title_exact(self, phrase: str, top_k: int = 2) -> list[SearchResult]:
        """Exact title phrase match in FTS5 for short entity/concept names, with title-AND fallback."""
        tokens = _TOKEN_RE.findall(phrase)
        if not (1 <= len(tokens) <= 6) or top_k <= 0:
            return []
        phrase_str = " ".join(tokens)
        sql = """
            SELECT p.doc_id, p.title, p.text, p.metadata_json, -bm25(passages_fts, 1.5, 1.0) AS rank_score
            FROM passages_fts
            JOIN passages p ON passages_fts.rowid = p.id
            WHERE passages_fts MATCH ?
            ORDER BY rank_score DESC
            LIMIT ?;
        """
        rows: list[Any] = []
        try:
            rows = self._conn.execute(sql, (f'title:"{phrase_str}"', top_k)).fetchall()
            if not rows:
                filtered = _dedup_content_tokens(phrase, limit=5)
                if 2 <= len(filtered) <= 5:
                    and_q = " AND ".join(f'title:"{tok}"' for tok in filtered)
                    rows = self._conn.execute(sql, (and_q, top_k)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            SearchResult(
                doc_id=doc_id,
                title=title,
                text=text,
                score=float(score),
                metadata=json.loads(meta_json),
            )
            for doc_id, title, text, meta_json, score in rows
        ]

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM passages;").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SQLiteFTSIndex":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def search_mcq_with_candidates(
    fts: SQLiteFTSIndex,
    question: str,
    choices: Sequence[str],
    top_k: int = 4,
    cand_cap: int = 24,
) -> tuple[list[SearchResult], list[tuple[SearchResult, float]]]:
    """Pure-FTS5 option-aware MCQ retrieval returning top_k results and full RRF-sorted candidate list."""
    if top_k <= 0:
        return [], []
    base_k = max(top_k * 6, cand_cap)
    rrf_scores: dict[str, float] = {}
    doc_store: dict[str, SearchResult] = {}

    def _accumulate(hits: Sequence[SearchResult], weight: float) -> None:
        best_rank: dict[str, int] = {}
        for rk, h in enumerate(hits):
            if h.doc_id not in best_rank:
                best_rank[h.doc_id] = rk
            if h.doc_id not in doc_store:
                doc_store[h.doc_id] = h
        for did, rk in best_rank.items():
            rrf_scores[did] = rrf_scores.get(did, 0.0) + weight / (60.0 + rk + 1)

    for opt in choices:
        opt_str = str(opt or "").strip()
        if not opt_str:
            continue
        opt_toks = _TOKEN_RE.findall(opt_str)
        if not opt_toks or all(t.isdigit() or t.lower() in _BOILERPLATE_OPT_TOKENS or t.lower() in _STOPWORDS for t in opt_toks):
            continue
        if 1 <= len(opt_toks) <= 5:
            t_hits = fts.search_title_exact(opt_str, top_k=2)
            _accumulate(t_hits, 0.9)

    q_hits = fts.search(question, top_k=base_k, max_tokens=12)
    _accumulate(q_hits, 1.4)

    ordered_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)
    ranked_pairs = [
        (
            SearchResult(
                doc_store[did].doc_id,
                doc_store[did].title,
                doc_store[did].text,
                round(rrf_scores[did], 6),
                dict(doc_store[did].metadata),
            ),
            rrf_scores[did],
        )
        for did in ordered_ids
    ]
    return [h for h, _ in ranked_pairs[:top_k]], ranked_pairs


def search_mcq_fts(
    fts: SQLiteFTSIndex,
    question: str,
    choices: Sequence[str],
    top_k: int = 4,
) -> list[SearchResult]:
    """Torch-free option-aware FTS5 + exact-title MCQ retrieval fused via RRF."""
    top_hits, _ = search_mcq_with_candidates(fts, question, choices, top_k=top_k)
    return top_hits
