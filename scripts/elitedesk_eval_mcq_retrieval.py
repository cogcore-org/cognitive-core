#!/usr/bin/env python3
"""Benchmark option-aware MCQ FTS5 retrieval vs question-only baseline on elitedesk (CPU-only, no torch)."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

from cogcore.memory.fts_index import SearchResult, SQLiteFTSIndex, _TOKEN_RE, search_mcq_fts

_ALNUM_WS = re.compile(r"[^0-9a-z]+")


def _norm(text: str) -> str:
    return _ALNUM_WS.sub(" ", str(text or "").lower()).strip()


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rows.append(json.loads(ln))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _baseline_raw_or_search(fts: SQLiteFTSIndex, query: str, top_k: int = 4) -> list[SearchResult]:
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return []
    fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
    rows = fts._conn.execute(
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
        SearchResult(doc_id=did, title=title, text=txt, score=float(sc), metadata=json.loads(mj))
        for did, title, txt, mj, sc in rows
    ]


def _score_hits(hits: Sequence[SearchResult], gold_text: str, choices: Sequence[str]) -> dict[str, float]:
    titles_norm = [_norm(h.title) for h in hits]
    joined_all = _norm(" ".join(f"{h.title} {h.text[:500]}" for h in hits))
    g_norm = _norm(gold_text)
    c_norms = [_norm(c) for c in choices if len(_norm(c)) >= 3]

    gold_text_hit = float(len(g_norm) >= 3 and g_norm in joined_all)
    gold_title_hit = float(len(g_norm) >= 3 and any((g_norm in t or t in g_norm) for t in titles_norm if t))
    any_title_hit = float(
        any(len(c) >= 3 and any((c in t or t in c) for t in titles_norm if t) for c in c_norms)
    )
    return {
        "gold_text_hit": gold_text_hit,
        "gold_choice_title_hit": gold_title_hit,
        "any_choice_title_hit": any_title_hit,
    }


def _eval_dataset(
    fts: SQLiteFTSIndex,
    items: list[dict[str, Any]],
    *,
    dataset_name: str,
    top_k: int = 4,
    spotlight_idxs: tuple[int, ...] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    modes = ("baseline_raw_or", "stopword_q_only", "option_aware_mcq")
    agg: dict[str, dict[str, float]] = {
        m: {"gold_text_hit": 0.0, "gold_choice_title_hit": 0.0, "any_choice_title_hit": 0.0, "ms_sum": 0.0}
        for m in modes
    }
    spotlights: list[dict[str, Any]] = []

    for idx, it in enumerate(items):
        q = it["question"]
        choices = it["choices"]
        gold_text = it["gold_text"]
        per_mode_titles: dict[str, list[str]] = {}

        for m in modes:
            t0 = time.perf_counter()
            if m == "baseline_raw_or":
                hits = _baseline_raw_or_search(fts, q, top_k=top_k)
            elif m == "stopword_q_only":
                hits = fts.search(q, top_k=top_k)
            else:
                hits = search_mcq_fts(fts, q, choices, top_k=top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            sc = _score_hits(hits, gold_text, choices)
            for k in ("gold_text_hit", "gold_choice_title_hit", "any_choice_title_hit"):
                agg[m][k] += sc[k]
            agg[m]["ms_sum"] += elapsed_ms
            per_mode_titles[m] = [h.title for h in hits]

        if idx in spotlight_idxs:
            spotlights.append({
                "dataset": dataset_name,
                "idx": idx,
                "question": q[:180],
                "gold_text": gold_text,
                "titles": per_mode_titles,
            })

    n = float(max(1, len(items)))
    summary = {
        m: {
            "n": len(items),
            f"gold_text_hit@{top_k}": round(agg[m]["gold_text_hit"] / n, 4),
            f"gold_choice_title_hit@{top_k}": round(agg[m]["gold_choice_title_hit"] / n, 4),
            f"any_choice_title_hit@{top_k}": round(agg[m]["any_choice_title_hit"] / n, 4),
            "mean_ms": round(agg[m]["ms_sum"] / n, 2),
        }
        for m in modes
    }
    return summary, spotlights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=Path("~/data/cognitive-core/indexes/wiki_leads_full.db"))
    parser.add_argument("--eval-dir", type=Path, default=Path("~/data/cognitive-core/slot1_eval_ref"))
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=Path("~/data/cognitive-core/tracking/mcq_retrieval_ablation.json"))
    args = parser.parse_args()

    db_path = args.db_path.expanduser()
    eval_dir = args.eval_dir.expanduser()
    out_json = args.out_json.expanduser()

    arc_raw = _read_jsonl(eval_dir / "arc_challenge_test.jsonl", args.max_items)
    arc_items = []
    for r in arc_raw:
        lbls = r["choices_label"]
        txts = r["choices_text"]
        g_idx = lbls.index(r["answerKey"]) if r["answerKey"] in lbls else 0
        arc_items.append({"question": r["question"], "choices": txts, "gold_text": txts[g_idx]})

    mmlu_raw = _read_jsonl(eval_dir / "mmlu_redux_test.jsonl", args.max_items)
    mmlu_items = []
    for r in mmlu_raw:
        ch = r["choices"]
        g_idx = ord(str(r["answer_letter"]).strip().upper()[0]) - ord("A")
        g_idx = max(0, min(len(ch) - 1, g_idx))
        mmlu_items.append({"question": r["question"], "choices": ch, "gold_text": ch[g_idx]})

    with SQLiteFTSIndex(db_path, check_same_thread=False) as fts:
        fts._conn.execute("PRAGMA query_only = ON;")
        arc_sum, arc_spot = _eval_dataset(fts, arc_items, dataset_name="arc_challenge", top_k=args.top_k, spotlight_idxs=(0, 8))
        mmlu_sum, mmlu_spot = _eval_dataset(fts, mmlu_items, dataset_name="mmlu_redux", top_k=args.top_k, spotlight_idxs=(4, 5))

    report = {
        "db_path": str(db_path),
        "top_k": args.top_k,
        "arc_challenge": arc_sum,
        "mmlu_redux": mmlu_sum,
        "spotlights": arc_spot + mmlu_spot,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
