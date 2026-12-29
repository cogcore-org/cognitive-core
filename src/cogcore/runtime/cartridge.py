"""Portable .cartridge SQLite format, pack/inspect helpers, hot-swap manager, and Mode 3D 3-way router."""

from __future__ import annotations

import html
import json
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import numpy as np

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex, SearchResult

ABSTAIN_TEXT = "Insufficient evidence to answer."

_BYPASS_REASONING_RE = re.compile(
    r"(?i)(?:"
    r"^\s*(?:calculate|compute|solve|evaluate|simplify|factor|derive|prove|differentiate|integrate)\b"
    r"|^\s*what\s+is\s+[-+0-9().\s*/^%+x×÷]+\??\s*$"
    r"|^\s*write\s+(?:a\s+|an\s+)?(?:python|bash|sql|javascript|typescript|rust|go|c\+\+|java|regex|function|script|code|unit\s+test)\b"
    r"|^\s*(?:implement|refactor|debug|fix\s+this\s+code|convert\s+this\s+code)\b"
    r"|```"
    r")"
)
_SUPPORTED_SUFFIXES = frozenset(
    {
        # Documents & structured data
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".jsonl",
        ".json",
        ".csv",
        ".html",
        ".xml",
        ".pdf",
        # Source code & configs
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".sh",
        ".sql",
        ".yaml",
        ".yml",
        ".toml",
    }
)
_SKIP_DIRS = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)


def _strip_html(raw: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    return re.sub(r"\s+", " ", html.unescape(cleaned)).strip()


def _extract_pdf_text_pure_python(data: bytes) -> str:
    """Lightweight stdlib fallback for uncompressed PDF literal text blocks."""
    chunks: list[str] = []
    for block in re.findall(rb"BT\b(.*?)ET\b", data, flags=re.DOTALL):
        for lit in re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", block):
            txt = lit.replace(rb"\(", b"(").replace(rb"\)", b")").replace(rb"\\", b"\\")
            decoded = txt.decode("latin-1", errors="ignore").strip()
            if decoded:
                chunks.append(decoded)
        for arr in re.findall(rb"\[(.*?)\]\s*TJ", block, flags=re.DOTALL):
            parts = []
            for lit in re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr):
                txt = lit.replace(rb"\(", b"(").replace(rb"\)", b")").replace(rb"\\", b"\\")
                parts.append(txt.decode("latin-1", errors="ignore"))
            joined = "".join(parts).strip()
            if joined:
                chunks.append(joined)
    return "\n".join(chunks).strip()


def _extract_pdf_text(path: Path) -> str:
    """Extract text from PDF using pypdf, PyMuPDF, pdftotext, or a stdlib fallback."""
    # 1. pypdf
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(path))
        text = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages).strip()
        if text:
            return text
    except ImportError:
        pass
    except Exception:
        pass

    # 2. PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(path))
        try:
            text = "\n\n".join(page.get_text("text").strip() for page in doc).strip()
        finally:
            doc.close()
        if text:
            return text
    except ImportError:
        pass
    except Exception:
        pass

    # 3. poppler pdftotext
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        try:
            proc = subprocess.run(
                [pdftotext, str(path), "-"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass

    # 4. Lightweight stdlib literal-string extractor
    raw_bytes = path.read_bytes()
    fallback = _extract_pdf_text_pure_python(raw_bytes)
    if fallback:
        return fallback

    raise RuntimeError(
        f"Could not extract text from PDF '{path.name}'. Install 'pypdf' (`pip install pypdf`) "
        "or 'poppler-utils' (`pdftotext`) for compressed/complex PDFs."
    )


def _chunk_words(text: str, chunk_words: int = 180, overlap_words: int = 30) -> list[str]:
    words = text.split()
    if not words:
        return []
    if chunk_words <= 0 or len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(1, chunk_words - max(0, overlap_words))
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_words]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
    return chunks


def _collect_files(sources: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for src in sources:
        p = Path(src).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Source path not found: {p}")
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
        else:
            for child in sorted(p.rglob("*")):
                rel_parts = set(child.relative_to(p).parts[:-1])
                if rel_parts & _SKIP_DIRS:
                    continue
                if child.is_file() and child.suffix.lower() in _SUPPORTED_SUFFIXES:
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(child)
    return files


def _extract_passages_from_file(
    path: Path,
    *,
    chunk_words: int = 180,
    overlap_words: int = 30,
) -> list[Passage]:
    suffix = path.suffix.lower()
    passages: list[Passage] = []
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                title = str(rec.get("title") or rec.get("question") or f"{path.stem}#{line_no}").strip()
                if "text" in rec and str(rec["text"]).strip():
                    body = str(rec["text"]).strip()
                elif "content" in rec and str(rec["content"]).strip():
                    body = str(rec["content"]).strip()
                elif "context" in rec and str(rec["context"]).strip():
                    body = str(rec["context"]).strip()
                else:
                    continue
                base_id = str(rec.get("doc_id") or rec.get("id") or f"{path.stem}:{line_no}")
                meta = {k: v for k, v in rec.items() if k not in {"title", "text", "content", "context"}}
                meta["source_file"] = path.name
                chunks = _chunk_words(body, chunk_words=chunk_words, overlap_words=overlap_words)
                for idx, chunk in enumerate(chunks):
                    doc_id = base_id if len(chunks) == 1 else f"{base_id}#{idx}"
                    passages.append(Passage(doc_id=doc_id, title=title, text=chunk, metadata=meta))
    elif suffix == ".pdf":
        raw_text = _extract_pdf_text(path).strip()
        if not raw_text:
            return []
        title = path.stem.replace("_", " ").replace("-", " ").strip() or path.name
        chunks = _chunk_words(raw_text, chunk_words=chunk_words, overlap_words=overlap_words)
        for idx, chunk in enumerate(chunks):
            passages.append(
                Passage(
                    doc_id=f"{path.name}#{idx}",
                    title=title,
                    text=chunk,
                    metadata={"source_file": path.name, "format": "pdf", "chunk_index": idx},
                )
            )
    else:
        raw_text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw_text:
            return []
        if suffix in {".html", ".xml"}:
            raw_text = _strip_html(raw_text)
            if not raw_text:
                return []
        title = path.stem.replace("_", " ").replace("-", " ").strip() or path.name
        if suffix in {".md", ".markdown"}:
            for ln in raw_text.splitlines():
                stripped = ln.strip()
                if stripped.startswith("#"):
                    heading = stripped.lstrip("#").strip()
                    if heading:
                        title = heading
                        break
        elif suffix == ".json":
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    raw_text = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in parsed.items())
            except Exception:
                pass
        chunks = _chunk_words(raw_text, chunk_words=chunk_words, overlap_words=overlap_words)
        for idx, chunk in enumerate(chunks):
            passages.append(
                Passage(
                    doc_id=f"{path.name}#{idx}",
                    title=title,
                    text=chunk,
                    metadata={"source_file": path.name, "format": suffix.lstrip("."), "chunk_index": idx},
                )
            )
    return passages


def _ensure_cartridge_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cartridge_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS passage_vectors (
            doc_id TEXT PRIMARY KEY,
            vec BLOB NOT NULL
        );
        """
    )
    conn.commit()


def pack_cartridge(
    sources: Sequence[Path | str],
    output_path: Path | str,
    *,
    name: str,
    description: str = "",
    chunk_words: int = 180,
    overlap_words: int = 30,
    embed: bool = False,
    model_id: str = "BAAI/bge-small-en-v1.5",
) -> dict[str, Any]:
    """Pack text, markdown, JSONL files, or directories into a portable .cartridge SQLite file."""
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    files = _collect_files([Path(s) for s in sources])
    all_passages: list[Passage] = []
    for f in files:
        all_passages.extend(_extract_passages_from_file(f, chunk_words=chunk_words, overlap_words=overlap_words))

    with SQLiteFTSIndex(out) as idx:
        _ensure_cartridge_tables(idx._conn)
        if all_passages:
            idx.add_passages(all_passages)

        emb_dim = 0
        used_emb_model = ""
        if embed and all_passages:
            try:
                import numpy as np
            except ImportError as exc:
                raise ImportError(
                    'Dense vector cartridges require numpy. Install with: pip install "cogcore[vectors]"'
                ) from exc
            from cogcore.memory.hybrid_index import encode_texts_bge

            texts = [f"{p.title}\n{p.text}" for p in all_passages]
            vecs = encode_texts_bge(texts, model_id=model_id, device="cpu", local_files_only=True)
            emb_dim = int(vecs.shape[1]) if vecs.ndim == 2 and vecs.shape[0] > 0 else 0
            used_emb_model = model_id
            with idx._conn:
                idx._conn.executemany(
                    "INSERT OR REPLACE INTO passage_vectors(doc_id, vec) VALUES (?, ?);",
                    [(p.doc_id, np.asarray(v, dtype=np.float32).tobytes()) for p, v in zip(all_passages, vecs)],
                )

        meta = {
            "name": name,
            "description": description,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_count": str(len(files)),
            "chunk_count": str(len(all_passages)),
            "chunk_words": str(int(chunk_words)),
            "overlap_words": str(int(overlap_words)),
            "embedding_model": used_emb_model,
            "embedding_dim": str(emb_dim),
            "format_version": "1",
        }
        with idx._conn:
            idx._conn.executemany(
                "INSERT OR REPLACE INTO cartridge_meta(key, value) VALUES (?, ?);",
                list(meta.items()),
            )
    return inspect_cartridge(out)


def inspect_cartridge(path: Path | str) -> dict[str, Any]:
    """Read metadata, chunk count, vector count, and size of a .cartridge file."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Cartridge not found: {p}")
    conn = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True)
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        meta: dict[str, str] = {}
        if "cartridge_meta" in tables:
            meta = {k: v for k, v in conn.execute("SELECT key, value FROM cartridge_meta;").fetchall()}
        chunk_count = int(conn.execute("SELECT COUNT(*) FROM passages;").fetchone()[0]) if "passages" in tables else 0
        vector_count = (
            int(conn.execute("SELECT COUNT(*) FROM passage_vectors;").fetchone()[0])
            if "passage_vectors" in tables
            else 0
        )
    finally:
        conn.close()
    return {
        "path": str(p.resolve()),
        "name": meta.get("name", p.stem),
        "description": meta.get("description", ""),
        "created_at": meta.get("created_at", ""),
        "source_count": int(meta.get("source_count", "0") or 0),
        "chunk_count": chunk_count,
        "vector_count": vector_count,
        "embedding_model": meta.get("embedding_model", ""),
        "embedding_dim": int(meta.get("embedding_dim", "0") or 0),
        "size_mb": round(p.stat().st_size / (1024 * 1024), 4),
    }


def _load_vectors(conn: sqlite3.Connection) -> tuple[list[str], np.ndarray | None]:
    tables = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
    }
    if "passage_vectors" not in tables:
        return [], None
    rows = conn.execute("SELECT doc_id, vec FROM passage_vectors ORDER BY doc_id;").fetchall()
    if not rows:
        return [], None
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            'Dense vector cartridges require numpy. Install with: pip install "cogcore[vectors]"'
        ) from exc
    doc_ids = [r[0] for r in rows]
    mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows], axis=0)
    return doc_ids, mat


class CartridgeManager:
    """Thread-safe hot-swap controller holding at most one mounted .cartridge with zero state bleed."""

    def __init__(self, query_encoder=None) -> None:
        self._lock = threading.Lock()
        self._index: SQLiteFTSIndex | None = None
        self._info: dict[str, Any] | None = None
        self._doc_ids: list[str] = []
        self._embeddings: np.ndarray | None = None
        self._query_encoder = query_encoder
        self._swaps = 0

    def _close_locked(self) -> None:
        if self._index is not None:
            try:
                self._index.close()
            finally:
                self._index = None
        self._info = None
        self._doc_ids = []
        self._embeddings = None

    def mount(self, path: Path | str) -> dict[str, Any]:
        """Atomically unplug any active cartridge and mount a new .cartridge file."""
        p = Path(path).expanduser()
        info = inspect_cartridge(p)
        t0 = time.perf_counter()
        new_idx = SQLiteFTSIndex(p.resolve(), check_same_thread=False)
        doc_ids, emb = _load_vectors(new_idx._conn)
        with self._lock:
            self._close_locked()
            self._index = new_idx
            self._info = info
            self._doc_ids = doc_ids
            self._embeddings = emb
            self._swaps += 1
            swap_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {**info, "swap_ms": swap_ms, "mounted": True}

    def unplug(self) -> dict[str, Any]:
        """Unmount any active cartridge and clear all in-memory handles/vectors."""
        with self._lock:
            prev = self._info["name"] if self._info is not None else None
            self._close_locked()
            return {"mounted": False, "previous": prev}

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._info is None:
                return {"mounted": False, "cartridge": None, "swaps": self._swaps}
            return {"mounted": True, "cartridge": dict(self._info), "swaps": self._swaps}

    def query(self, query: str, *, top_k: int = 4, mode: str = "auto") -> list[SearchResult]:
        """Search the currently mounted cartridge. Returns [] when unplugged."""
        if top_k <= 0 or not query or not query.strip():
            return []
        with self._lock:
            if self._index is None:
                return []
            use_dense = (
                mode in {"hybrid", "dense"}
                or (mode == "auto" and self._embeddings is not None and self._query_encoder is not None)
            )
            if not use_dense or self._embeddings is None or self._query_encoder is None or not self._doc_ids:
                return self._index.search(query, top_k=top_k)

            try:
                import numpy as np
            except ImportError as exc:
                raise ImportError(
                    'Dense vector cartridges require numpy. Install with: pip install "cogcore[vectors]"'
                ) from exc
            cand_k = max(top_k * 6, 20)
            bm25_hits = self._index.search(query, top_k=cand_k) if mode != "dense" else []
            q_vec = np.asarray(self._query_encoder(query), dtype=np.float32).reshape(-1)
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm > 1e-8:
                q_vec = q_vec / q_norm
            sims = self._embeddings @ q_vec
            top_idx = np.argsort(-sims)[:cand_k]

            if mode == "dense":
                dids = [self._doc_ids[int(i)] for i in top_idx[:top_k]]
                fetched = self._fetch_by_ids_locked(dids)
                return [
                    SearchResult(
                        doc_id=did,
                        title=fetched[did][0],
                        text=fetched[did][1],
                        score=float(sims[int(i)]),
                        metadata=fetched[did][2],
                    )
                    for i, did in zip(top_idx[:top_k], dids)
                    if did in fetched
                ]

            rrf_k = 60.0
            scores: dict[str, float] = {}
            for rank, h in enumerate(bm25_hits, start=1):
                scores[h.doc_id] = scores.get(h.doc_id, 0.0) + 1.0 / (rrf_k + rank)
            for rank, i in enumerate(top_idx, start=1):
                did = self._doc_ids[int(i)]
                scores[did] = scores.get(did, 0.0) + 1.0 / (rrf_k + rank)
            ranked = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_k]
            fetched = self._fetch_by_ids_locked(ranked)
            return [
                SearchResult(
                    doc_id=did,
                    title=fetched[did][0],
                    text=fetched[did][1],
                    score=float(scores[did]),
                    metadata=fetched[did][2],
                )
                for did in ranked
                if did in fetched
            ]

    def _fetch_by_ids_locked(self, doc_ids: Sequence[str]) -> dict[str, tuple[str, str, dict[str, Any]]]:
        if self._index is None or not doc_ids:
            return {}
        placeholders = ",".join("?" for _ in doc_ids)
        rows = self._index._conn.execute(
            f"SELECT doc_id, title, text, metadata_json FROM passages WHERE doc_id IN ({placeholders});",
            tuple(doc_ids),
        ).fetchall()
        return {did: (title, txt, json.loads(mj)) for did, title, txt, mj in rows}

    def close(self) -> None:
        with self._lock:
            self._close_locked()


_ROUTER_STOPWORDS = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was", "one",
        "our", "out", "has", "have", "from", "with", "that", "this", "what", "who", "where", "when",
        "which", "why", "how", "does", "did", "into", "about", "there", "their", "been", "will",
        "would", "could", "should", "must", "may", "might", "upon", "under", "over", "more", "most",
        "policy", "agreement", "document", "section", "clause", "rule", "rules", "info", "tell",
        "give", "show", "explain", "describe", "according", "often", "many", "much", "per",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower()) if t not in _ROUTER_STOPWORDS}


def route_query(
    query: str,
    manager: CartridgeManager,
    *,
    top_k: int = 4,
    min_bm25_abs: float = 0.0,
    min_term_coverage: float = 0.5,
) -> dict[str, Any]:
    """Deterministic Mode 3D 3-way router: BYPASS_REASONING | MOUNT_CARTRIDGE | STRICT_ABSTAIN."""
    t0 = time.perf_counter()
    text = (query or "").strip()
    if not text:
        return {
            "route": "STRICT_ABSTAIN",
            "hits": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if _BYPASS_REASONING_RE.search(text):
        return {
            "route": "BYPASS_REASONING",
            "hits": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    hits = manager.query(text, top_k=top_k)
    # SQLite FTS5 MATCH requires >= 1 token hit, which can over-trigger on generic words
    # (e.g., "policy" or "personal"). Require substantive content-token coverage.
    if hits and (min_bm25_abs <= 0.0 or abs(float(hits[0].score)) >= float(min_bm25_abs)):
        q_toks = _content_tokens(text)
        if not q_toks:
            return {
                "route": "STRICT_ABSTAIN",
                "hits": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        evidence_toks = _content_tokens(" ".join(f"{h.title} {h.text}" for h in hits))
        matched = len(q_toks & evidence_toks)
        required = 1 if len(q_toks) <= 1 else max(2, int(len(q_toks) * min_term_coverage + 0.999))
        if matched >= required:
            return {
                "route": "MOUNT_CARTRIDGE",
                "hits": hits,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    return {
        "route": "STRICT_ABSTAIN",
        "hits": [],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
