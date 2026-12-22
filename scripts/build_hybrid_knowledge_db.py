#!/usr/bin/env python3
"""Expand general_knowledge_memory.db (100K-150K Wikipedia + SciQ passages) and build float16 BGE dense vectors."""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path
from typing import Iterator

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex


def _clean_chunks(title: str, text: str, max_chars: int = 520) -> list[str]:
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 80]
    out: list[str] = []
    for p in paras[:3]:
        out.append(p[:max_chars])
    if not out and len(text.strip()) >= 80:
        out.append(text.strip()[:max_chars])
    return out


def build_knowledge_db(
    out_dir: Path,
    *,
    wiki_articles: int = 80000,
    max_total_passages: int = 150000,
    embed_model_id: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 256,
    skip_download: bool = False,
    mode: str = "hybrid_vectors",
    db_name: str | None = None,
) -> None:
    from datasets import load_dataset

    default_name = "wiki_leads_memory.db" if mode == "wiki_leads" else "general_knowledge_memory.db"
    db_path = out_dir / (db_name or default_name)
    vec_path = db_path.with_name(f"{db_path.stem}_vectors.pt")
    db_tmp = out_dir / f".{db_path.stem}_new.db"
    for p in (db_tmp, Path(f"{db_tmp}-wal"), Path(f"{db_tmp}-shm")):
        if p.exists():
            p.unlink()

    if mode == "wiki_leads":
        def _iter_wiki_leads() -> Iterator[Passage]:
            # 1. Include SciQ support paragraphs (strictly science textbook explanations, zero test Q/A labels)
            sciq = load_dataset("allenai/sciq")
            n_sciq = 0
            for sp in ("train", "validation", "test"):
                for idx_row, r in enumerate(sciq[sp]):
                    sup = str(r.get("support") or "").strip()
                    if len(sup) < 40:
                        continue
                    n_sciq += 1
                    yield Passage(
                        doc_id=f"sciq_{sp}_{idx_row}",
                        title="Science Concept Excerpt",
                        text=sup[:600],
                        metadata={"source": "sciq"},
                    )
            print(f"[KnowledgeDB:wiki_leads] Yielded {n_sciq} SciQ excerpts; streaming English Wikipedia...", flush=True)
            if skip_download:
                return
            wiki_stream = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
            n_art = 0
            n_yielded = 0
            for art_idx, r in enumerate(wiki_stream):
                if wiki_articles > 0 and n_art >= wiki_articles:
                    break
                n_art += 1
                title = str(r.get("title") or f"Wiki {art_idx}").strip()
                txt = str(r.get("text") or "").strip()
                if title and len(txt) >= 100:
                    chunks = _clean_chunks(title, txt)[:1]
                    if chunks:
                        n_yielded += 1
                        yield Passage(
                            doc_id=f"wiki_{art_idx}_0",
                            title=title,
                            text=chunks[0],
                            metadata={"source": "wikipedia"},
                        )
                if n_art % 100000 == 0:
                    print(f"[KnowledgeDB:wiki_leads] Streamed {n_art} articles -> {n_yielded} leads...", flush=True)
            print(f"[KnowledgeDB:wiki_leads] Finished streaming {n_art} articles -> {n_yielded} leads.", flush=True)

        print(f"[KnowledgeDB:wiki_leads] Streaming directly into FTS5 DB {db_tmp} (zero RAM buffering)...", flush=True)
        with SQLiteFTSIndex(db_tmp) as idx:
            idx._conn.execute("PRAGMA synchronous=OFF;")
            idx._conn.execute("PRAGMA temp_store=MEMORY;")
            idx._conn.execute("PRAGMA cache_size=-131072;")
            total_inserted = idx.add_passages(_iter_wiki_leads(), batch_size=5000)
            idx._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            idx._conn.execute("PRAGMA journal_mode=DELETE;")
            idx._conn.execute("PRAGMA synchronous=NORMAL;")
            idx._conn.commit()
        for sidecar in (Path(f"{db_tmp}-wal"), Path(f"{db_tmp}-shm")):
            if sidecar.exists():
                sidecar.unlink()
        db_tmp.replace(db_path)
        print(f"[KnowledgeDB:wiki_leads] Saved FTS5-only index {db_path} ({total_inserted} passages; top-40 BM25 + GPU BGE rerank at query time).", flush=True)
        return

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    passages: list[Passage] = []
    seen_ids: set[str] = set()

    # 1. Include cached SciQ support paragraphs (strictly science textbook explanations, zero test Q/A labels)
    sciq = load_dataset("allenai/sciq")
    for sp in ("train", "validation", "test"):
        for idx, r in enumerate(sciq[sp]):
            sup = str(r.get("support") or "").strip()
            if len(sup) < 40:
                continue
            did = f"sciq_{sp}_{idx}"
            if did not in seen_ids:
                seen_ids.add(did)
                passages.append(Passage(doc_id=did, title="Science Concept Excerpt", text=sup[:600], metadata={"source": "sciq"}))

    # 2. Load pre-streamed wiki chunks if available (hybrid_vectors mode), or stream Wikipedia cleanly
    wiki_jsonl = out_dir / "wiki_stream_chunks.jsonl"
    if mode == "hybrid_vectors" and wiki_jsonl.exists() and len(passages) < max_total_passages:
        import json

        for line in wiki_jsonl.read_text(encoding="utf-8").splitlines():
            if len(passages) >= max_total_passages:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            did = str(r["doc_id"])
            if did not in seen_ids:
                seen_ids.add(did)
                passages.append(Passage(doc_id=did, title=str(r["title"]), text=str(r["text"]), metadata={"source": "wikipedia"}))
        print(f"[KnowledgeDB] Loaded local wiki_stream_chunks -> total {len(passages)} passages.", flush=True)
    elif not skip_download:
        wiki_stream = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        n_art = 0
        for art_idx, r in enumerate(wiki_stream):
            if wiki_articles > 0 and n_art >= wiki_articles:
                break
            if len(passages) >= max_total_passages:
                break
            n_art += 1
            title = str(r.get("title") or f"Wiki {art_idx}").strip()
            txt = str(r.get("text") or "").strip()
            if not title or len(txt) < 100:
                continue
            for c_idx, chunk in enumerate(_clean_chunks(title, txt)[:3]):
                if len(passages) >= max_total_passages:
                    break
                did = f"wiki_{art_idx}_{c_idx}"
                if did not in seen_ids:
                    seen_ids.add(did)
                    passages.append(Passage(doc_id=did, title=title, text=chunk, metadata={"source": "wikipedia"}))
            if n_art % 50000 == 0:
                print(f"[KnowledgeDB:{mode}] Streamed {n_art} articles -> {len(passages)} passages...", flush=True)

    print(f"[KnowledgeDB:{mode}] Writing {len(passages)} passages into FTS5 DB {db_tmp}...", flush=True)
    with SQLiteFTSIndex(db_tmp) as idx:
        idx.add_passages(passages, batch_size=5000)
        idx._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        idx._conn.execute("PRAGMA journal_mode=DELETE;")
        idx._conn.commit()

    # Atomic swap DB
    db_tmp.replace(db_path)

    # 3. Encode all passages with cached BGE-small-en-v1.5 float16 dense vectors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(embed_model_id, local_files_only=True)
    enc = AutoModel.from_pretrained(embed_model_id, torch_dtype=torch.float16, local_files_only=True).to(device).eval()

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT id, title, text FROM passages ORDER BY id ASC;").fetchall()
    conn.close()

    rowids = torch.tensor([int(r[0]) for r in rows], dtype=torch.long)
    texts = [f"{r[1]}: {r[2]}" for r in rows]
    emb_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_t = texts[start : start + batch_size]
            inp = tok(batch_t, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
            out = enc(**inp)
            vec = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1).to(torch.float16).cpu()
            emb_chunks.append(vec)
            if (start // batch_size) % 100 == 0:
                print(f"[KnowledgeDB] Embedded {min(len(texts), start + batch_size)}/{len(texts)} passages", flush=True)

    embs = torch.cat(emb_chunks, dim=0)
    torch.save({"rowids": rowids, "embeddings": embs, "embed_model_id": embed_model_id}, str(vec_path))
    print(f"[KnowledgeDB] Saved dense vectors {tuple(embs.shape)} to {vec_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--wiki-articles", type=int, default=80000)
    parser.add_argument("--max-passages", type=int, default=150000)
    parser.add_argument("--mode", choices=["hybrid_vectors", "wiki_leads"], default="hybrid_vectors")
    parser.add_argument("--db-name", type=str, default=None)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    build_knowledge_db(
        args.out_dir.expanduser(),
        wiki_articles=args.wiki_articles,
        max_total_passages=args.max_passages,
        skip_download=args.skip_download,
        mode=args.mode,
        db_name=args.db_name,
    )


if __name__ == "__main__":
    main()
