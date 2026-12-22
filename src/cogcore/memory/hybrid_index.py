"""PoC 6: Hybrid External Memory (SQLite FTS5 BM25 + Dense Embeddings via RRF + Optional HTTP Server)."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex, SearchResult, search_mcq_with_candidates


def encode_texts_bge(
    texts: list[str],
    model_id: str = "BAAI/bge-small-en-v1.5",
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    local_files_only: bool = True,
) -> np.ndarray:
    """Encode strings into L2-normalized float32 embeddings using cached BGE-small."""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    mod = AutoModel.from_pretrained(model_id, local_files_only=local_files_only).to(device)
    mod.eval()
    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = tok(chunk, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            out = mod(**enc)
            emb = out.last_hidden_state[:, 0, :].float()
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            vecs.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 384), dtype=np.float32)


class HybridMemoryIndex:
    """Combines SQLiteFTSIndex (BM25) and L2-normalized dense embeddings with Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        db_path: Path | str,
        embeddings: np.ndarray | None = None,
        doc_ids: list[str] | None = None,
        query_encoder=None,
        rrf_k: int = 60,
    ) -> None:
        self.fts = SQLiteFTSIndex(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self.rrf_k = int(rrf_k)
        self.query_encoder = query_encoder
        self.embeddings = embeddings.astype(np.float32) if embeddings is not None else None
        self.doc_ids = list(doc_ids) if doc_ids is not None else []
        self._doc_cache: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for did, title, txt, meta_json in self.fts._conn.execute(
            "SELECT doc_id, title, text, metadata_json FROM passages;"
        ).fetchall():
            self._doc_cache[did] = (title, txt, json.loads(meta_json))

    def search(
        self,
        query: str,
        top_k: int = 2,
        mode: str = "hybrid",
        min_dense_sim: float | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0 or not query.strip():
            return []
        if mode == "bm25" or self.embeddings is None or self.query_encoder is None or not self.doc_ids:
            with self._lock:
                return self.fts.search(query, top_k=top_k)

        cand_k = max(top_k * 8, 25)
        with self._lock:
            bm25_hits = self.fts.search(query, top_k=cand_k) if mode == "hybrid" else []
            q_vec = self.query_encoder(query).astype(np.float32).reshape(-1)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 1e-8:
            q_vec = q_vec / q_norm
        sims = self.embeddings @ q_vec
        top_dense_idx = np.argsort(-sims)[:cand_k]
        if min_dense_sim is not None and len(top_dense_idx) > 0:
            if float(sims[int(top_dense_idx[0])]) < float(min_dense_sim):
                return []

        if mode == "dense":
            out_d: list[SearchResult] = []
            for idx in top_dense_idx[:top_k]:
                did = self.doc_ids[int(idx)]
                title, txt, meta = self._doc_cache[did]
                out_d.append(SearchResult(doc_id=did, title=title, text=txt, score=float(sims[int(idx)]), metadata=meta))
            return out_d

        # RRF fusion
        scores: dict[str, float] = {}
        for rank, h in enumerate(bm25_hits, start=1):
            scores[h.doc_id] = scores.get(h.doc_id, 0.0) + 1.0 / float(self.rrf_k + rank)
        for rank, idx in enumerate(top_dense_idx, start=1):
            did = self.doc_ids[int(idx)]
            scores[did] = scores.get(did, 0.0) + 1.0 / float(self.rrf_k + rank)

        ranked_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_k]
        out: list[SearchResult] = []
        for did in ranked_ids:
            title, txt, meta = self._doc_cache[did]
            out.append(SearchResult(doc_id=did, title=title, text=txt, score=float(scores[did]), metadata=meta))
        return out

    def close(self) -> None:
        self.fts.close()

    def __enter__(self) -> "HybridMemoryIndex":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def start_hybrid_http_server(index: HybridMemoryIndex, host: str = "127.0.0.1", port: int = 0) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Launch a lightweight stdlib HTTP search server wrapping HybridMemoryIndex."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "docs": index.fts.count()}).encode("utf-8")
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
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            hits = index.search(
                str(payload.get("query", "")),
                top_k=int(payload.get("top_k", 2)),
                mode=str(payload.get("mode", "hybrid")),
            )
            body = json.dumps(
                [{"doc_id": h.doc_id, "title": h.title, "text": h.text, "score": h.score} for h in hits]
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer((host, port), _Handler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    return srv, thr


class RemoteHybridClient:
    """Thin HTTP client implementing .search(query, top_k, mode) against a Hybrid HTTP server."""

    def __init__(self, base_url: str, mode: str = "hybrid", timeout: float = 10.0, query_encoder=None) -> None:
        self.base_url = base_url.rstrip("/")
        self.mode = mode
        self.timeout = timeout
        self.query_encoder = query_encoder

    def search(self, query: str, top_k: int = 2, mode: str | None = None) -> list[SearchResult]:
        eff_mode = mode or self.mode
        payload: dict[str, Any] = {"query": query, "top_k": top_k, "mode": eff_mode}
        if self.query_encoder is not None and eff_mode in {"dense", "hybrid"}:
            payload["q_vec"] = [float(x) for x in self.query_encoder(query)]
        req = urllib.request.Request(
            f"{self.base_url}/search",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
        return [
            SearchResult(doc_id=r["doc_id"], title=r["title"], text=r["text"], score=float(r["score"]))
            for r in rows
        ]


class HybridKnowledgeIndex:
    """Convenience loader for disk-backed FTS5 + float16 BGE vector files (`*_vectors.pt`)."""

    def __init__(
        self,
        db_path: Path | str,
        vec_path: Path | str | None = None,
        *,
        embed_model_id: str = "BAAI/bge-small-en-v1.5",
        device: str | torch.device | None = None,
        rerank_when_no_vectors: bool = True,
        rerank_candidates: int = 40,
        min_dense_sim: float = 0.0,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        self.vec_path = Path(vec_path).expanduser() if vec_path else self.db_path.with_name(f"{self.db_path.stem}_vectors.pt")
        self.fts = SQLiteFTSIndex(self.db_path, check_same_thread=False)
        self.fts._conn.execute("PRAGMA query_only = ON;")
        self._has_dense = self.vec_path.exists()
        self._rerank_candidates = max(1, int(rerank_candidates))
        self._min_dense_sim = float(min_dense_sim)
        self._embs: torch.Tensor | None = None
        self._rowids: torch.Tensor | None = None
        self._tok = None
        self._enc = None
        self._dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self._has_dense:
            from transformers import AutoModel, AutoTokenizer

            payload = torch.load(str(self.vec_path), map_location="cpu", weights_only=True)
            self._embs = payload["embeddings"].to(self._dev)
            self._rowids = payload["rowids"].long().cpu()
            used_model = payload.get("embed_model_id", embed_model_id)
            self._tok = AutoTokenizer.from_pretrained(used_model, local_files_only=True)
            self._enc = AutoModel.from_pretrained(used_model, dtype=torch.float16, local_files_only=True).to(self._dev).eval()
        elif rerank_when_no_vectors:
            try:
                from transformers import AutoModel, AutoTokenizer

                self._tok = AutoTokenizer.from_pretrained(embed_model_id, local_files_only=True)
                self._enc = AutoModel.from_pretrained(embed_model_id, dtype=torch.float16, local_files_only=True).to(self._dev).eval()
            except Exception:
                self._tok = None
                self._enc = None

    @torch.no_grad()
    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        assert self._tok is not None and self._enc is not None
        enc = self._tok(texts, return_tensors="pt", truncation=True, max_length=256, padding=True).to(self._dev)
        out = self._enc(**enc)
        q = out.last_hidden_state[:, 0, :].float()
        return torch.nn.functional.normalize(q, dim=-1).to(torch.float16)

    @torch.no_grad()
    def _encode_query(self, query: str) -> torch.Tensor:
        return self._encode_texts([query]).squeeze(0)

    def _fetch_by_rowids(self, rowids: list[int]) -> dict[int, tuple[str, str, str, dict[str, Any]]]:
        if not rowids:
            return {}
        placeholders = ",".join("?" for _ in rowids)
        rows = self.fts._conn.execute(
            f"SELECT id, doc_id, title, text, metadata_json FROM passages WHERE id IN ({placeholders});",
            rowids,
        ).fetchall()
        return {int(rid): (did, title, txt, json.loads(meta)) for rid, did, title, txt, meta in rows}

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        if top_k <= 0:
            return []
        cand_k = max(top_k * 10, self._rerank_candidates) if (not self._has_dense and self._enc is not None) else max(top_k * 3, 12)
        bm25_hits = self.fts.search(query, top_k=cand_k)
        if self._has_dense and self._embs is not None and self._rowids is not None:
            q_vec = self._encode_query(query)
            sims = torch.mv(self._embs, q_vec).float()
            k_dense = min(max(top_k * 3, 12), int(sims.numel()))
            top_vals, top_pos = torch.topk(sims, k=k_dense, largest=True)
            dense_rowids = [int(self._rowids[int(p)].item()) for p in top_pos.tolist()]
            fetched = self._fetch_by_rowids(dense_rowids)

            rrf_scores: dict[str, float] = {}
            doc_store: dict[str, SearchResult] = {}
            dense_sims: dict[str, float] = {}
            for rank, r in enumerate(bm25_hits):
                rrf_scores[r.doc_id] = rrf_scores.get(r.doc_id, 0.0) + 1.0 / (60.0 + rank + 1)
                doc_store[r.doc_id] = r
            for rank, rid in enumerate(dense_rowids):
                rec = fetched.get(rid)
                if rec is None:
                    continue
                did, title, txt, meta = rec
                sim_val = float(top_vals[rank].item())
                dense_sims[did] = sim_val
                if self._min_dense_sim > 0.0 and sim_val < self._min_dense_sim:
                    continue
                rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.2 / (60.0 + rank + 1)
                if did not in doc_store:
                    doc_store[did] = SearchResult(did, title, txt, sim_val, {**meta, "dense_sim": round(sim_val, 4)})
                else:
                    doc_store[did].metadata["dense_sim"] = round(sim_val, 4)

            if self._min_dense_sim > 0.0:
                eligible = [d for d in rrf_scores if dense_sims.get(d, 0.0) >= self._min_dense_sim]
                if eligible:
                    ranked = sorted(eligible, key=lambda d: rrf_scores[d], reverse=True)[:top_k]
                else:
                    return []
            else:
                ranked = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[:top_k]
            return [
                SearchResult(did, doc_store[did].title, doc_store[did].text, round(rrf_scores[did], 6), doc_store[did].metadata)
                for did in ranked
            ]

        if self._enc is not None and self._tok is not None and bm25_hits:
            q_vec = self._encode_query(query)
            doc_texts = [f"{h.title}: {h.text[:400]}" for h in bm25_hits]
            d_vecs = self._encode_texts(doc_texts)
            sims = torch.mv(d_vecs.float(), q_vec.float())
            dense_order = sorted(range(len(bm25_hits)), key=lambda i: float(sims[i].item()), reverse=True)
            dense_ranks = {idx: rk for rk, idx in enumerate(dense_order)}

            scored: list[tuple[float, int, float]] = []
            for bm_rk, h in enumerate(bm25_hits):
                sim_val = float(sims[bm_rk].item())
                if self._min_dense_sim > 0.0 and sim_val < self._min_dense_sim:
                    continue
                rrf = 1.0 / (60.0 + bm_rk + 1) + 1.5 / (60.0 + dense_ranks[bm_rk] + 1)
                scored.append((rrf, bm_rk, sim_val))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [
                SearchResult(
                    bm25_hits[idx].doc_id,
                    bm25_hits[idx].title,
                    bm25_hits[idx].text,
                    round(rrf, 6),
                    {**bm25_hits[idx].metadata, "dense_sim": round(sim_val, 4)},
                )
                for rrf, idx, sim_val in scored[:top_k]
            ]

        return bm25_hits[:top_k]

    def search_mcq(self, question: str, choices: Sequence[str], top_k: int = 4) -> list[SearchResult]:
        """Option-aware MCQ retrieval using FTS5+exact-title RRF, optionally reranked by BGE dense sim."""
        if top_k <= 0:
            return []
        cand_cap = max(top_k * 6, 24)
        top_fts, ranked_cands = search_mcq_with_candidates(
            self.fts,
            question,
            choices,
            top_k=top_k,
            cand_cap=cand_cap,
        )
        cands = ranked_cands[:cand_cap]
        if self._enc is None or self._tok is None or not cands:
            return top_fts

        mcq_q = f"{question} Options: {'; '.join(str(c) for c in choices if str(c).strip())}"
        q_vec = self._encode_query(mcq_q)
        doc_texts = [f"{h.title}: {h.text[:400]}" for h, _ in cands]
        d_vecs = self._encode_texts(doc_texts)
        sims = torch.mv(d_vecs.float(), q_vec.float())
        dense_order = sorted(range(len(cands)), key=lambda i: float(sims[i].item()), reverse=True)
        dense_ranks = {idx: rk for rk, idx in enumerate(dense_order)}

        fused: list[tuple[float, int, float]] = []
        for idx, (_hit, fts_rrf) in enumerate(cands):
            sim_val = float(sims[idx].item())
            if self._min_dense_sim > 0.0 and sim_val < self._min_dense_sim:
                continue
            total = float(fts_rrf) + 1.5 / (60.0 + dense_ranks[idx] + 1)
            fused.append((total, idx, sim_val))
        fused.sort(key=lambda x: x[0], reverse=True)
        return [
            SearchResult(
                cands[idx][0].doc_id,
                cands[idx][0].title,
                cands[idx][0].text,
                round(score, 6),
                {**cands[idx][0].metadata, "dense_sim": round(sim_val, 4)},
            )
            for score, idx, sim_val in fused[:top_k]
        ]

    def close(self) -> None:
        self.fts.close()
        self._embs = None

    def __enter__(self) -> "HybridKnowledgeIndex":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
