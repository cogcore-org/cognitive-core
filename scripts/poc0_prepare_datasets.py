#!/usr/bin/env python3
"""Block 0: Prepare compact offline datasets and cache BGE-small embeddings for the PoC Bake-Off."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def _prepare_gsm8k(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    from datasets import load_dataset

    ds_tr = load_dataset("openai/gsm8k", "main", split="train")
    ds_te = load_dataset("openai/gsm8k", "main", split="test")
    tr_list = list(ds_tr)
    te_list = list(ds_te)
    random.Random(seed).shuffle(tr_list)
    random.Random(seed + 1).shuffle(te_list)

    tr_rows = [
        {"uid": f"gsm8k_tr_{i:04d}", "question": str(r["question"]), "answer": str(r["answer"])}
        for i, r in enumerate(tr_list[:2000])
    ]
    te_rows = [
        {"uid": f"gsm8k_te_{i:04d}", "question": str(r["question"]), "answer": str(r["answer"])}
        for i, r in enumerate(te_list[:300])
    ]
    _write_jsonl(out_dir / "gsm8k_train.jsonl", tr_rows)
    _write_jsonl(out_dir / "gsm8k_test.jsonl", te_rows)
    return {"source": "openai/gsm8k:main", "train_count": len(tr_rows), "test_count": len(te_rows)}


def _extract_2wiki_or_musique(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    from datasets import load_dataset

    candidates = [
        ("framolfese/2WikiMultihopQA", None, "validation"),
        ("xanhho/2WikiMultihopQA", None, "validation"),
        ("bdsaglam/musique", None, "validation"),
    ]
    loaded = None
    used_repo = None
    last_err = None
    for repo, cfg, split in candidates:
        try:
            loaded = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            used_repo = repo
            break
        except Exception as exc:
            last_err = f"{repo}: {exc}"
            continue
    if loaded is None or used_repo is None:
        raise RuntimeError(f"All multihop QA candidates failed: {last_err}")

    rows = list(loaded)
    random.Random(seed + 2).shuffle(rows)
    selected = rows[:400]

    val_rows: list[dict[str, Any]] = []
    passages_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for idx, r in enumerate(selected):
        uid = str(r.get("id") or r.get("_id") or f"mw_{idx:04d}")
        question = str(r.get("question") or "").strip()
        answer = str(r.get("answer") or "").strip()
        aliases = [answer] if answer else []
        for alias_key in ("answer_aliases", "aliases"):
            raw_al = r.get(alias_key)
            if isinstance(raw_al, list):
                for a in raw_al:
                    s = str(a).strip()
                    if s and s not in aliases:
                        aliases.append(s)

        supp_titles: list[str] = []
        sf = r.get("supporting_facts")
        if isinstance(sf, dict) and isinstance(sf.get("title"), list):
            supp_titles = list(dict.fromkeys(str(t).strip() for t in sf["title"] if str(t).strip()))
        elif isinstance(sf, list):
            for entry in sf:
                if isinstance(entry, (list, tuple)) and entry:
                    t = str(entry[0]).strip()
                    if t and t not in supp_titles:
                        supp_titles.append(t)

        ctx = r.get("context")
        if isinstance(ctx, dict) and isinstance(ctx.get("title"), list) and isinstance(ctx.get("sentences"), list):
            for title, sents in zip(ctx["title"], ctx["sentences"]):
                t = str(title).strip()
                txt = " ".join(str(s).strip() for s in sents if str(s).strip())
                if t and txt:
                    key = (t, txt)
                    if key not in passages_by_key:
                        passages_by_key[key] = {
                            "doc_id": f"2w_{len(passages_by_key):05d}",
                            "title": t,
                            "text": txt,
                            "metadata": {"source": used_repo},
                        }
        elif isinstance(ctx, list):
            for item in ctx:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    t = str(item[0]).strip()
                    sents = item[1]
                    txt = " ".join(str(s).strip() for s in sents) if isinstance(sents, list) else str(sents).strip()
                    if t and txt:
                        key = (t, txt)
                        if key not in passages_by_key:
                            passages_by_key[key] = {
                                "doc_id": f"2w_{len(passages_by_key):05d}",
                                "title": t,
                                "text": txt,
                                "metadata": {"source": used_repo},
                            }
        elif isinstance(r.get("paragraphs"), list):
            for para in r["paragraphs"]:
                if isinstance(para, dict):
                    t = str(para.get("title") or "").strip()
                    txt = str(para.get("paragraph_text") or "").strip()
                    if para.get("is_supporting") and t and t not in supp_titles:
                        supp_titles.append(t)
                    if t and txt:
                        key = (t, txt)
                        if key not in passages_by_key:
                            passages_by_key[key] = {
                                "doc_id": f"2w_{len(passages_by_key):05d}",
                                "title": t,
                                "text": txt,
                                "metadata": {"source": used_repo},
                            }

        val_rows.append(
            {
                "uid": uid,
                "question": question,
                "answer": answer,
                "aliases": aliases,
                "supporting_titles": supp_titles,
            }
        )

    passages = list(passages_by_key.values())
    _write_jsonl(out_dir / "2wiki_val.jsonl", val_rows)
    _write_jsonl(out_dir / "2wiki_passages.jsonl", passages)
    return {"source": used_repo, "val_count": len(val_rows), "passage_count": len(passages)}


def _prepare_triviaqa(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rows = list(ds)
    random.Random(seed + 3).shuffle(rows)
    out_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(rows[:400]):
        ans_obj = r.get("answer") or {}
        ans = str(ans_obj.get("value") or "").strip() if isinstance(ans_obj, dict) else str(ans_obj).strip()
        raw_al = ans_obj.get("aliases") or [] if isinstance(ans_obj, dict) else []
        aliases = [ans] if ans else []
        for a in raw_al:
            s = str(a).strip()
            if s and s not in aliases:
                aliases.append(s)
        out_rows.append(
            {
                "uid": str(r.get("question_id") or f"tqa_{idx:04d}"),
                "question": str(r.get("question") or "").strip(),
                "answer": ans,
                "aliases": aliases,
            }
        )
    _write_jsonl(out_dir / "triviaqa_val.jsonl", out_rows)
    return {"source": "mandarjoshi/trivia_qa:rc.nocontext", "val_count": len(out_rows)}


def _cache_bge_small() -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id = "BAAI/bge-small-en-v1.5"
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModel.from_pretrained(model_id)
    mod.eval()
    with torch.no_grad():
        enc = tok("Cognitive core decoupled memory verification.", return_tensors="pt", truncation=True)
        out = mod(**enc)
        dim = int(out.last_hidden_state.shape[-1])
    return {"model_id": model_id, "hidden_dim": dim, "verified": True}


def main() -> None:
    out_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}

    for key, fn in (
        ("gsm8k", lambda: _prepare_gsm8k(out_dir)),
        ("2wiki", lambda: _extract_2wiki_or_musique(out_dir)),
        ("triviaqa", lambda: _prepare_triviaqa(out_dir)),
        ("bge_small", _cache_bge_small),
    ):
        try:
            manifest[key] = {"status": "ok", **fn()}
        except Exception as exc:
            manifest[key] = {"status": "error", "error": str(exc)}

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
