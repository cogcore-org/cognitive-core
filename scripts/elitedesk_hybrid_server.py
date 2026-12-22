#!/usr/bin/env python3
"""Zero-dependency stdlib HTTP Hybrid (SQLite FTS5 BM25 + Cosine math.sumprod RRF) server for elitedesk."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")


def _sanitize_fts_query(query: str) -> str:
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def _load_npy_float32(path: Path) -> tuple[list[tuple[float, ...]], int, int]:
    """Minimal NumPy .npy v1/v2 float32 reader using stdlib struct only."""
    with path.open("rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Not a .npy file: {path}")
        major, minor = struct.unpack("BB", fh.read(2))
        hlen = struct.unpack("<H", fh.read(2))[0] if major == 1 else struct.unpack("<I", fh.read(4))[0]
        header = fh.read(hlen).decode("latin1")
        m_shape = re.search(r"'shape'\s*:\s*\((\d+),\s*(\d+)\)", header)
        if not m_shape:
            raise ValueError(f"Unexpected .npy shape in {header!r}")
        rows, cols = int(m_shape.group(1)), int(m_shape.group(2))
        raw = fh.read(rows * cols * 4)
        vecs = [struct.unpack(f"<{cols}f", raw[i * cols * 4 : (i + 1) * cols * 4]) for i in range(rows)]
        return vecs, rows, cols


class StdlibHybridServerState:
    def __init__(self, data_dir: Path, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(data_dir / "2wiki_memory.db"), check_same_thread=False)
        self.conn.execute("PRAGMA query_only = ON;")
        self.doc_cache: dict[str, tuple[str, str]] = {}
        for did, title, txt in self.conn.execute("SELECT doc_id, title, text FROM passages;").fetchall():
            self.doc_cache[did] = (title, txt)
        self.doc_ids: list[str] = json.loads((data_dir / "2wiki_doc_ids.json").read_text(encoding="utf-8"))
        self.vecs, self.n_rows, self.dim = _load_npy_float32(data_dir / "2wiki_bge_small.npy")

    def search(
        self,
        query: str,
        q_vec: list[float] | None,
        top_k: int = 2,
        mode: str = "hybrid",
        min_dense_sim: float | None = None,
    ) -> list[dict[str, Any]]:
        if top_k <= 0 or not query.strip():
            return []
        cand_k = max(top_k * 8, 25)
        fts_q = _sanitize_fts_query(query)
        bm25_ids: list[str] = []
        if fts_q and mode in {"bm25", "hybrid"}:
            with self._lock:
                rows = self.conn.execute(
                    """
                    SELECT p.doc_id
                    FROM passages_fts
                    JOIN passages p ON passages_fts.rowid = p.id
                    WHERE passages_fts MATCH ?
                    ORDER BY -bm25(passages_fts, 1.5, 1.0) DESC
                    LIMIT ?;
                    """,
                    (fts_q, top_k if mode == "bm25" else cand_k),
                ).fetchall()
            bm25_ids = [r[0] for r in rows]

        if mode == "bm25" or not q_vec:
            return [
                {"doc_id": did, "title": self.doc_cache[did][0], "text": self.doc_cache[did][1], "score": 1.0 / (i + 1)}
                for i, did in enumerate(bm25_ids[:top_k])
                if did in self.doc_cache
            ]

        q_tup = tuple(float(x) for x in q_vec)
        sumprod = getattr(math, "sumprod", None)
        if sumprod is not None:
            sims = [(sumprod(v, q_tup), idx) for idx, v in enumerate(self.vecs)]
        else:
            sims = [(sum(a * b for a, b in zip(v, q_tup)), idx) for idx, v in enumerate(self.vecs)]
        sims.sort(key=lambda x: x[0], reverse=True)
        if min_dense_sim is not None and sims and float(sims[0][0]) < float(min_dense_sim):
            return []
        dense_top = sims[:cand_k]

        if mode == "dense":
            return [
                {
                    "doc_id": self.doc_ids[idx],
                    "title": self.doc_cache[self.doc_ids[idx]][0],
                    "text": self.doc_cache[self.doc_ids[idx]][1],
                    "score": float(sc),
                }
                for sc, idx in dense_top[:top_k]
            ]

        scores: dict[str, float] = {}
        for rank, did in enumerate(bm25_ids, start=1):
            scores[did] = scores.get(did, 0.0) + 1.0 / float(self.rrf_k + rank)
        for rank, (_sc, idx) in enumerate(dense_top, start=1):
            did = self.doc_ids[idx]
            scores[did] = scores.get(did, 0.0) + 1.0 / float(self.rrf_k + rank)

        ranked = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_k]
        return [
            {
                "doc_id": did,
                "title": self.doc_cache[did][0],
                "text": self.doc_cache[did][1],
                "score": float(scores[did]),
            }
            for did in ranked
            if did in self.doc_cache
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()

    state = StdlibHybridServerState(args.data_dir.expanduser())

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "docs": len(state.doc_cache), "vecs": state.n_rows}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/search":
                self.send_response(404)
                self.end_headers()
                return
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8"))
            min_dense_sim = payload.get("min_dense_sim")
            hits = state.search(
                str(payload.get("query", "")),
                payload.get("q_vec"),
                top_k=int(payload.get("top_k", 2)),
                mode=str(payload.get("mode", "hybrid")),
                min_dense_sim=float(min_dense_sim) if min_dense_sim is not None else None,
            )
            body = json.dumps(hits).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"StdlibHybridServer ready on {args.host}:{args.port} docs={len(state.doc_cache)} vecs={state.n_rows}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        state.conn.close()


if __name__ == "__main__":
    main()
