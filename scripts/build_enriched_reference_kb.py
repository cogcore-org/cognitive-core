#!/usr/bin/env python3
"""Build a reference-only, leakage-quarantined external knowledge DB (OpenStax + MedRAG + Wiki body)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterator

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex

_WS_RE = re.compile(r"\s+")
_SKIP_OPENSTAX_SECTIONS = frozenset({
    "preface",
    "about openstax",
    "about the authors",
    "acknowledgments",
    "review questions",
    "multiple choice",
    "critical thinking",
    "conceptual questions",
    "problems",
    "exercises",
    "self-check questions",
    "test prep",
    "answer key",
    "references",
    "further reading",
})
_SKIP_WIKI_PARAS = frozenset({
    "see also",
    "references",
    "external links",
    "further reading",
    "notes",
    "bibliography",
    "sources",
})
_NON_EVAL_FILENAMES = (
    "wiki_stream_chunks",
    "general_instruct_replay",
    "distill_corpus",
    "teacher_cot",
    "_train",
)


def _norm(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "").strip().lower())


def _chunk_prose(text: str, max_chars: int = 600, min_chunk: int = 80) -> list[str]:
    clean = _WS_RE.sub(" ", str(text or "").strip())
    if len(clean) < min_chunk:
        return []
    if len(clean) <= max_chars:
        return [clean]
    chunks: list[str] = []
    pos = 0
    n = len(clean)
    while pos < n:
        end = min(n, pos + max_chars)
        if end < n:
            split_at = clean.rfind(". ", pos + min_chunk, end)
            if split_at != -1:
                end = split_at + 1
            else:
                ws = clean.rfind(" ", pos + min_chunk, end)
                if ws != -1:
                    end = ws
        piece = clean[pos:end].strip()
        if len(piece) >= min_chunk:
            chunks.append(piece)
        elif chunks and len(chunks[-1]) + 1 + len(piece) <= max_chars + 120:
            chunks[-1] = f"{chunks[-1]} {piece}".strip()
        pos = end
        while pos < n and clean[pos] == " ":
            pos += 1
    return chunks


class EvalLeakFilter:
    """Fast exact + 80-char substring collision filter against benchmark evaluation splits."""

    def __init__(self, eval_prefixes: list[str] | set[str]) -> None:
        self._shingle_map: dict[str, list[str]] = {}
        self._short_prefixes: list[str] = []
        seen: set[str] = set()
        for raw in eval_prefixes:
            ek = _norm(raw)[:80]
            if len(ek) < 50 or ek in seen:
                continue
            seen.add(ek)
            words = ek.split()
            if len(words) >= 7:
                # Interior 5 words cannot be split across chunk/boundary characters
                anchor = " ".join(words[1:6])
                self._shingle_map.setdefault(anchor, []).append(ek)
            else:
                self._short_prefixes.append(ek)
        self.num_keys = len(seen)

    @classmethod
    def from_eval_dir(cls, eval_dir: Path) -> "EvalLeakFilter":
        prefixes: set[str] = set()
        if not eval_dir.exists():
            return cls(prefixes)
        for p in sorted(eval_dir.glob("*.jsonl")):
            if any(tok in p.name for tok in _NON_EVAL_FILENAMES):
                continue
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for key in ("question", "prompt", "problem", "narrative", "query"):
                        val = _norm(row.get(key, ""))
                        if len(val) >= 50:
                            prefixes.add(val[:80])
        return cls(prefixes)

    def contains_leak(self, text: str) -> bool:
        if self.num_keys == 0:
            return False
        nt = _norm(text)
        if len(nt) < 50:
            return False
        for ek in self._short_prefixes:
            if ek in nt:
                return True
        if self._shingle_map:
            words = nt.split()
            for i in range(0, max(0, len(words) - 4)):
                sh = " ".join(words[i : i + 5])
                cands = self._shingle_map.get(sh)
                if cands:
                    for ek in cands:
                        if ek in nt:
                            return True
        return False


def _parse_chapters(raw_chapters: Any) -> list[dict[str, Any]]:
    if isinstance(raw_chapters, list):
        return raw_chapters
    if not isinstance(raw_chapters, str) or not raw_chapters.strip():
        return []
    try:
        parsed = json.loads(raw_chapters)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        pass
    try:
        parsed = ast.literal_eval(raw_chapters)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def extract_openstax_passages(
    row: dict[str, Any],
    art_idx: int,
    *,
    max_chars: int = 600,
    eval_filter: EvalLeakFilter | None = None,
    stats: dict[str, int] | None = None,
) -> list[Passage]:
    """Extract clean English textbook paragraphs from HuggingFaceTB/openstax_paragraphs."""
    lang = str(row.get("language") or "").strip().lower()
    if lang and lang != "en":
        return []
    book_title = str(row.get("book_title") or f"OpenStax Book {art_idx}").strip()
    chapters = _parse_chapters(row.get("chapters"))
    out: list[Passage] = []
    para_counter = 0

    for ch in chapters:
        if not isinstance(ch, dict):
            continue
        sections = ch.get("sections") or []
        for sec in sections:
            if not isinstance(sec, dict):
                continue
            sec_title = str(sec.get("title") or "").strip()
            if sec_title.lower() in _SKIP_OPENSTAX_SECTIONS:
                continue
            raw_para = str(sec.get("paragraph") or "").strip()
            if len(raw_para) < 80:
                continue
            full_title = f"{book_title}: {sec_title}" if sec_title else book_title
            for chunk in _chunk_prose(raw_para, max_chars=max_chars, min_chunk=80):
                if eval_filter is not None and eval_filter.contains_leak(chunk):
                    if stats is not None:
                        stats["dropped_leak_collisions"] = stats.get("dropped_leak_collisions", 0) + 1
                    continue
                para_counter += 1
                out.append(
                    Passage(
                        doc_id=f"openstax_{art_idx}_{para_counter}",
                        title=full_title,
                        text=chunk,
                        metadata={"source": "openstax", "book": book_title},
                    )
                )
    return out


def extract_medrag_passages(
    row: dict[str, Any],
    row_idx: int,
    *,
    max_chars: int = 600,
    eval_filter: EvalLeakFilter | None = None,
    stats: dict[str, int] | None = None,
) -> list[Passage]:
    """Extract clean textbook passages from MedRAG/textbooks."""
    raw_id = str(row.get("id") or f"row_{row_idx}").strip()
    title = str(row.get("title") or "Medical Textbook").strip()
    raw_text = str(row.get("content") or row.get("contents") or "").strip()
    out: list[Passage] = []
    for c_i, chunk in enumerate(_chunk_prose(raw_text, max_chars=max_chars, min_chunk=60)):
        if eval_filter is not None and eval_filter.contains_leak(chunk):
            if stats is not None:
                stats["dropped_leak_collisions"] = stats.get("dropped_leak_collisions", 0) + 1
            continue
        out.append(
            Passage(
                doc_id=f"medrag_{raw_id}_{c_i}",
                title=title,
                text=chunk,
                metadata={"source": "medrag_textbooks"},
            )
        )
    return out


def extract_wiki_body_passages(
    row: dict[str, Any],
    art_idx: int,
    *,
    max_paras: int = 5,
    max_chars: int = 600,
    eval_filter: EvalLeakFilter | None = None,
    stats: dict[str, int] | None = None,
) -> list[Passage]:
    """Extract substantial Wikipedia body paragraphs (skipping lead paragraph 0 and boilerplate sections)."""
    title = str(row.get("title") or "").strip()
    txt = str(row.get("text") or "").strip()
    if not title or len(txt) < 120:
        return []
    raw_paras = [p.strip() for p in txt.split("\n") if p.strip()]
    if len(raw_paras) <= 1:
        return []

    out: list[Passage] = []
    kept = 0
    for p_idx, p_txt in enumerate(raw_paras[1:], start=1):
        if kept >= max_paras:
            break
        low = p_txt.lower().rstrip(":")
        if low in _SKIP_WIKI_PARAS:
            if low in {"references", "external links", "further reading"}:
                break
            continue
        if len(p_txt) < 120:
            continue
        for c_i, chunk in enumerate(_chunk_prose(p_txt, max_chars=max_chars, min_chunk=100)[:1]):
            if eval_filter is not None and eval_filter.contains_leak(chunk):
                if stats is not None:
                    stats["dropped_leak_collisions"] = stats.get("dropped_leak_collisions", 0) + 1
                continue
            kept += 1
            out.append(
                Passage(
                    doc_id=f"wikibody_{art_idx}_{p_idx}_{c_i}",
                    title=title,
                    text=chunk,
                    metadata={"source": "wikipedia_body"},
                )
            )
    return out


def build_enriched_kb(
    *,
    out_db: Path,
    base_db: Path | None,
    eval_dir: Path,
    include_openstax: bool,
    include_medrag: bool,
    wiki_body_articles: int = 0,
    wiki_body_paras_per_article: int = 5,
    batch_size: int = 5000,
) -> dict[str, Any]:
    from datasets import load_dataset

    t0 = time.perf_counter()
    eval_filter = EvalLeakFilter.from_eval_dir(eval_dir)
    print(f"[EnrichedKB] Loaded EvalLeakFilter with {eval_filter.num_keys} normalized eval prefixes from {eval_dir}", flush=True)

    out_db = out_db.expanduser()
    out_db.parent.mkdir(parents=True, exist_ok=True)
    db_tmp = out_db.with_name(f".{out_db.stem}_new.db")
    for p in (db_tmp, Path(f"{db_tmp}-wal"), Path(f"{db_tmp}-shm")):
        if p.exists():
            p.unlink()

    if base_db is not None:
        base_p = base_db.expanduser()
        if not base_p.exists():
            raise FileNotFoundError(f"--base-db not found: {base_p}")
        print(f"[EnrichedKB] Cloning base DB {base_p} -> {db_tmp}...", flush=True)
        shutil.copy2(base_p, db_tmp)

    stats: dict[str, int] = {
        "openstax": 0,
        "medrag_textbooks": 0,
        "wikipedia_body": 0,
        "dropped_leak_collisions": 0,
    }

    def _iter_passages() -> Iterator[Passage]:
        if include_openstax:
            print("[EnrichedKB] Streaming HuggingFaceTB/openstax_paragraphs...", flush=True)
            ds_os = load_dataset("HuggingFaceTB/openstax_paragraphs", split="train", streaming=True)
            for idx_os, row in enumerate(ds_os):
                for pas in extract_openstax_passages(row, idx_os, eval_filter=eval_filter, stats=stats):
                    stats["openstax"] += 1
                    yield pas
            print(f"[EnrichedKB] OpenStax finished: {stats['openstax']:,} passages", flush=True)

        if include_medrag:
            print("[EnrichedKB] Streaming MedRAG/textbooks...", flush=True)
            ds_med = load_dataset("MedRAG/textbooks", split="train", streaming=True)
            for idx_m, row in enumerate(ds_med):
                for pas in extract_medrag_passages(row, idx_m, eval_filter=eval_filter, stats=stats):
                    stats["medrag_textbooks"] += 1
                    yield pas
                if (idx_m + 1) % 25000 == 0:
                    print(f"[EnrichedKB] MedRAG streamed {idx_m + 1:,} rows -> {stats['medrag_textbooks']:,} passages", flush=True)
            print(f"[EnrichedKB] MedRAG finished: {stats['medrag_textbooks']:,} passages", flush=True)

        if wiki_body_articles > 0:
            print(f"[EnrichedKB] Streaming up to {wiki_body_articles:,} English Wikipedia body articles...", flush=True)
            ds_w = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
            for idx_w, row in enumerate(ds_w):
                if idx_w >= wiki_body_articles:
                    break
                for pas in extract_wiki_body_passages(
                    row, idx_w, max_paras=wiki_body_paras_per_article, eval_filter=eval_filter, stats=stats
                ):
                    stats["wikipedia_body"] += 1
                    yield pas
                if (idx_w + 1) % 50000 == 0:
                    print(f"[EnrichedKB] Wiki body streamed {idx_w + 1:,} articles -> {stats['wikipedia_body']:,} passages", flush=True)
            print(f"[EnrichedKB] Wiki body finished: {stats['wikipedia_body']:,} passages", flush=True)

    with SQLiteFTSIndex(db_tmp) as idx:
        idx._conn.execute("PRAGMA synchronous=OFF;")
        idx._conn.execute("PRAGMA temp_store=MEMORY;")
        idx._conn.execute("PRAGMA cache_size=-262144;")
        total_inserted = idx.add_passages(_iter_passages(), batch_size=batch_size)
        total_db_passages = int(idx._conn.execute("SELECT COUNT(*) FROM passages;").fetchone()[0])
        idx._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        idx._conn.execute("PRAGMA journal_mode=DELETE;")
        idx._conn.execute("PRAGMA synchronous=NORMAL;")
        idx._conn.commit()

    for sidecar in (Path(f"{db_tmp}-wal"), Path(f"{db_tmp}-shm")):
        if sidecar.exists():
            sidecar.unlink()
    db_tmp.replace(out_db)

    manifest = {
        "out_db": str(out_db),
        "base_db": str(base_db.expanduser()) if base_db else None,
        "eval_filter_keys": eval_filter.num_keys,
        "counts_by_source": {
            "openstax": stats["openstax"],
            "medrag_textbooks": stats["medrag_textbooks"],
            "wikipedia_body": stats["wikipedia_body"],
        },
        "dropped_leak_collisions": stats["dropped_leak_collisions"],
        "total_inserted_passages": total_inserted,
        "total_db_passages": total_db_passages,
        "db_size_mb": round(out_db.stat().st_size / (1024 * 1024), 2),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    manifest_path = out_db.with_name(f"{out_db.name}.manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-db", type=Path, required=True)
    parser.add_argument("--base-db", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=Path("~/data/cognitive-core/slot1_eval_ref"))
    parser.add_argument("--include-openstax", action="store_true")
    parser.add_argument("--include-medrag", action="store_true")
    parser.add_argument("--wiki-body-articles", type=int, default=0)
    parser.add_argument("--wiki-body-paras-per-article", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=5000)
    args = parser.parse_args()

    build_enriched_kb(
        out_db=args.out_db,
        base_db=args.base_db,
        eval_dir=args.eval_dir.expanduser(),
        include_openstax=args.include_openstax,
        include_medrag=args.include_medrag,
        wiki_body_articles=args.wiki_body_articles,
        wiki_body_paras_per_article=args.wiki_body_paras_per_article,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
