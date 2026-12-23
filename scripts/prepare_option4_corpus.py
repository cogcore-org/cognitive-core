#!/usr/bin/env python3
"""Stream, tokenize, and shard the Option 4 Phase-0 pretraining corpus into uint16 memmap files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from transformers import AutoTokenizer

DEFAULT_TOKENIZER = (
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)
LOCAL_SLOT1_DIR = Path("~/llm/datasets/cognitive-core/slot1_4pillar").expanduser()
LOCAL_S2_CODE = Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b/code_exec_train_rlvr.jsonl").expanduser()

_PROBE_PATTERNS = [
    ("capital_of", re.compile(r"^([A-Z][A-Za-z0-9\s\-'()]{2,45}?)\s+is the capital of\s+([A-Z][A-Za-z0-9\s\-']{2,32}?)[.,;]")),
    ("born_in", re.compile(r"^([A-Z][A-Za-z0-9\s\-'()]{2,45}?)\s+was born in\s+([A-Z0-9][A-Za-z0-9\s,\-']{2,30}?)[.;]")),
    ("founded_in", re.compile(r"^([A-Z][A-Za-z0-9\s\-'()]{2,45}?)\s+was founded in\s+([A-Z0-9][A-Za-z0-9\s,\-']{2,30}?)[.;]")),
    ("located_in", re.compile(r"^([A-Z][A-Za-z0-9\s\-'()]{2,45}?)\s+is (?:a|an)\s+[A-Za-z\s\-]{2,28}?\s+located in\s+([A-Z][A-Za-z0-9\s,\-']{2,32}?)[.;]")),
    ("place_in", re.compile(r"^([A-Z][A-Za-z0-9\s\-'()]{2,45}?)\s+(?:is|was)\s+(?:a|an)\s+[A-Za-z\s\-]{2,28}?\s+in\s+([A-Z][A-Za-z0-9\s,\-']{2,32}?)[.;]")),
    ("nationality_role", re.compile(r"^([A-Z][A-Za-z0-9\s\-'()]{2,45}?)\s+(?:is|was)\s+(?:a|an)\s+([A-Z][A-Za-z\-]{2,24}(?:\s+[a-z][A-Za-z\-]{2,20}){1,2})[.,;]")),
]


class _BinShardWriter:
    """Chunk-buffered uint16 binary shard writer keeping RAM tiny (<50 MB)."""

    def __init__(self, path: Path, eos_id: int, flush_tokens: int = 524_288) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.eos_id = int(eos_id)
        self.flush_tokens = int(flush_tokens)
        self.buf: list[int] = []
        self.written = 0
        self._fh = self.path.open("wb")

    def add_ids(self, ids: list[int]) -> None:
        if not ids:
            return
        self.buf.extend(ids)
        self.buf.append(self.eos_id)
        if len(self.buf) >= self.flush_tokens:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        arr = np.asarray(self.buf, dtype=np.uint16)
        arr.tofile(self._fh)
        self.written += len(self.buf)
        self.buf.clear()

    def close(self) -> int:
        self.flush()
        self._fh.close()
        return self.written


def _try_extract_probe(doc_text: str, tok) -> dict[str, Any] | None:
    first_para = doc_text.strip().split("\n", 1)[0].strip()
    if len(first_para) < 30 or len(first_para) > 600:
        return None
    sent = first_para.split(". ", 1)[0].strip()
    if not sent.endswith("."):
        sent += "."
    if len(sent) < 25 or len(sent) > 260:
        return None
    for cat, pat in _PROBE_PATTERNS:
        m = pat.match(sent)
        if not m:
            continue
        subj = m.group(1).strip()
        ans = m.group(2).strip().rstrip(".,;")
        words = ans.split()
        if not (1 <= len(words) <= 4) or len(ans) < 3 or len(subj) < 3:
            continue
        if ans.lower() in {"the", "this", "that", "one", "area", "region", "country", "city"}:
            continue
        ans_ids = tok(f" {ans}", add_special_tokens=False)["input_ids"]
        if not (1 <= len(ans_ids) <= 6):
            continue
        prefix = sent[: m.start(2)].rstrip()
        return {
            "category": cat,
            "subject": subj,
            "prefix": prefix,
            "answer": ans,
            "full_sentence": sent,
        }
    return None


def _stream_into_val_and_train(
    *,
    name: str,
    text_iter: Iterable[str],
    tok,
    eos_id: int,
    val_writer: _BinShardWriter | None,
    val_target: int,
    train_writer: _BinShardWriter,
    train_target: int,
    collect_probes: int = 0,
    probe_token_cutoff: int = 150_000_000,
    batch_size: int = 64,
) -> tuple[int, int, list[dict[str, Any]]]:
    val_written = 0
    tr_written = 0
    probes: list[dict[str, Any]] = []
    seen_subjects: set[str] = set()
    batch_txt: list[str] = []
    last_log = 0
    t0 = time.perf_counter()

    def _flush_batch() -> bool:
        nonlocal val_written, tr_written, last_log
        if not batch_txt:
            return False
        enc = tok(batch_txt, add_special_tokens=False, truncation=True, max_length=16384)["input_ids"]
        for txt, ids in zip(batch_txt, enc):
            if not ids:
                continue
            if val_writer is not None and val_written < val_target:
                val_writer.add_ids(ids)
                val_written += len(ids) + 1
            elif tr_written < train_target:
                if collect_probes > 0 and len(probes) < collect_probes and tr_written < probe_token_cutoff:
                    pr = _try_extract_probe(txt, tok)
                    if pr is not None and pr["subject"].lower() not in seen_subjects:
                        seen_subjects.add(pr["subject"].lower())
                        probes.append(pr)
                train_writer.add_ids(ids)
                tr_written += len(ids) + 1
                if tr_written - last_log >= 20_000_000:
                    last_log = tr_written
                    print(
                        f"[Corpus:{name}] train={tr_written/1e6:.1f}M/{train_target/1e6:.1f}M "
                        f"val={val_written/1e6:.1f}M probes={len(probes)} ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )
            if (val_writer is None or val_written >= val_target) and tr_written >= train_target:
                batch_txt.clear()
                return True
        batch_txt.clear()
        return False

    for raw in text_iter:
        t_clean = str(raw or "").strip()
        if len(t_clean) < 40:
            continue
        batch_txt.append(t_clean)
        if len(batch_txt) >= batch_size:
            if _flush_batch():
                break
    _flush_batch()
    print(
        f"[Corpus:{name}] FINISHED train={tr_written/1e6:.2f}M val={val_written/1e6:.2f}M probes={len(probes)} ({time.perf_counter()-t0:.0f}s)",
        flush=True,
    )
    return val_written, tr_written, probes


def _build_local_qa_texts(split_kind: str) -> list[str]:
    from datasets import load_dataset

    texts: list[str] = []
    if split_kind == "train":
        for ds_id, cfg in [("hotpotqa/hotpot_qa", "distractor"), ("framolfese/2WikiMultihopQA", None)]:
            try:
                ds = load_dataset(ds_id, cfg, split="train", local_files_only=True) if cfg else load_dataset(ds_id, split="train", local_files_only=True)
            except Exception:
                ds = load_dataset(ds_id, cfg, split="train") if cfg else load_dataset(ds_id, split="train")
            for row in ds:
                ctx = row.get("context") or {}
                titles = ctx.get("title") or []
                sents = ctx.get("sentences") or []
                docs = [f"[{ti}] {' '.join(se)}" for ti, se in zip(titles, sents) if se]
                if not docs or not row.get("question") or not row.get("answer"):
                    continue
                ctx_str = "\n".join(docs[:6])[:3200]
                texts.append(f"Context:\n{ctx_str}\n\nQuestion: {row['question']}\nAnswer: {row['answer']}")
        ds_sq = load_dataset("rajpurkar/squad_v2", split="train")
        for row in ds_sq:
            ans_list = (row.get("answers") or {}).get("text") or []
            ans = ans_list[0] if ans_list else "Insufficient evidence in context."
            texts.append(f"Context:\n{row['context']}\n\nQuestion: {row['question']}\nAnswer: {ans}")
    else:
        for ds_id, cfg, sp in [
            ("hotpotqa/hotpot_qa", "distractor", "validation"),
            ("framolfese/2WikiMultihopQA", None, "validation"),
        ]:
            ds = load_dataset(ds_id, cfg, split=sp) if cfg else load_dataset(ds_id, split=sp)
            for row in ds:
                ctx = row.get("context") or {}
                titles = ctx.get("title") or []
                sents = ctx.get("sentences") or []
                docs = [f"[{ti}] {' '.join(se)}" for ti, se in zip(titles, sents) if se]
                if not docs or not row.get("question") or not row.get("answer"):
                    continue
                ctx_str = "\n".join(docs[:6])[:3200]
                texts.append(f"Context:\n{ctx_str}\n\nQuestion: {row['question']}\nAnswer: {row['answer']}")
        ds_sq = load_dataset("rajpurkar/squad_v2", split="validation")
        for row in ds_sq:
            ans_list = (row.get("answers") or {}).get("text") or []
            ans = ans_list[0] if ans_list else "Insufficient evidence in context."
            texts.append(f"Context:\n{row['context']}\n\nQuestion: {row['question']}\nAnswer: {ans}")
    random.Random(42 if split_kind == "train" else 43).shuffle(texts)
    return texts


def _interleave_bin_shards(inputs: list[tuple[Path, float]], out_path: Path, block_tokens: int = 65_536) -> int:
    """Interleave multiple tmp uint16 .bin shards into out_path proportionally with tiny RAM."""
    readers = []
    weights = []
    total_avail = 0
    for p, w in inputs:
        if not p.exists() or p.stat().st_size == 0:
            continue
        mm = np.memmap(p, dtype=np.uint16, mode="r")
        readers.append([mm, 0, len(mm)])
        weights.append(float(w))
        total_avail += len(mm)
    if not readers:
        raise ValueError(f"No non-empty shards to interleave for {out_path}")

    rng = random.Random(42)
    written = 0
    with out_path.open("wb") as fh:
        while readers:
            tot_w = sum(weights)
            r_val = rng.random() * tot_w
            acc = 0.0
            pick = 0
            for idx, w in enumerate(weights):
                acc += w
                if r_val <= acc:
                    pick = idx
                    break
            mm, pos, length = readers[pick]
            end = min(length, pos + block_tokens)
            np.asarray(mm[pos:end], dtype=np.uint16).tofile(fh)
            written += end - pos
            if end >= length:
                del readers[pick]
                del weights[pick]
            else:
                readers[pick][1] = end
    return written


def _finalize_probes(probes: list[dict[str, Any]], out_dir: Path) -> tuple[int, int]:
    """Write probe_wiki_memorization.jsonl and paired probe_counterfactual_seen.jsonl."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for idx, p in enumerate(probes):
        p["uid"] = f"wiki_probe_{idx:04d}"
        by_cat.setdefault(p["category"], []).append(p)

    mem_path = out_dir / "probe_wiki_memorization.jsonl"
    cf_path = out_dir / "probe_counterfactual_seen.jsonl"
    cf_rows: list[dict[str, Any]] = []
    with mem_path.open("w", encoding="utf-8") as fm:
        for p in probes:
            fm.write(json.dumps(p, ensure_ascii=True) + "\n")
            pool = [c for c in by_cat.get(p["category"], probes) if c["answer"].lower() != p["answer"].lower()]
            if not pool:
                pool = [c for c in probes if c["answer"].lower() != p["answer"].lower()]
            if not pool:
                continue
            donor = pool[(int(hashlib.md5(p["uid"].encode()).hexdigest(), 16)) % len(pool)]
            cf_ans = donor["answer"]
            cf_sent = f"{p['prefix']} {cf_ans}."
            cf_prompt = f"Reference Note: {cf_sent}\nQuestion: Based only on the Reference Note above, {p['prefix'].strip()}"
            cf_rows.append({
                "uid": f"cf_{p['uid']}",
                "category": p["category"],
                "prompt": cf_prompt,
                "cf_answer": cf_ans,
                "original_answer": p["answer"],
                "cf_sentence": cf_sent,
                "original_sentence": p["full_sentence"],
            })
    with cf_path.open("w", encoding="utf-8") as fc:
        for r in cf_rows:
            fc.write(json.dumps(r, ensure_ascii=True) + "\n")
    return len(probes), len(cf_rows)


def _iter_online_code() -> Iterable[str]:
    from datasets import load_dataset

    sources: list[tuple[str, str | None, str, Any]] = [
        ("bigcode/the-stack-smol", None, "data/python", lambda r: r.get("content") or ""),
        ("nampdn-ai/tiny-codes", None, "train", lambda r: f"{r.get('prompt','')}\n{r.get('response','')}"),
        ("flytech/python-codes-25k", None, "train", lambda r: f"{r.get('instruction','')}\n{r.get('output','')}"),
        ("iamtarun/python_code_instructions_18k_alpaca", None, "train", lambda r: f"{r.get('instruction','')}\n{r.get('output','')}"),
    ]
    yielded_any = False
    for ds_id, cfg, sp_or_dir, fmt in sources:
        try:
            print(f"[Corpus:code] Trying stream source {ds_id} ({sp_or_dir})...", flush=True)
            if ds_id == "bigcode/the-stack-smol":
                ds = load_dataset(ds_id, data_dir="data/python", split="train", streaming=True)
            else:
                ds = load_dataset(ds_id, cfg, split=sp_or_dir, streaming=True) if cfg else load_dataset(ds_id, split=sp_or_dir, streaming=True)
            cnt = 0
            for row in ds:
                txt = fmt(row)
                if txt and len(txt) > 60:
                    yield txt
                    cnt += 1
                    yielded_any = True
            if cnt > 1000:
                continue
        except Exception as exc:
            print(f"[Corpus:code] Fallback past {ds_id}: {type(exc).__name__}: {exc}", flush=True)

    # Top off from local verified python code if needed
    local_code_texts: list[str] = []
    if (LOCAL_SLOT1_DIR / "distill_corpus_v2.jsonl").exists():
        with (LOCAL_SLOT1_DIR / "distill_corpus_v2.jsonl").open(encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                if r.get("domain") == "python_code":
                    local_code_texts.append(f"{r.get('user_msg','')}\n{r.get('completion','')}")
    if LOCAL_S2_CODE.exists():
        with LOCAL_S2_CODE.open(encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                if r.get("code"):
                    local_code_texts.append(f"# {r.get('prompt','')}\n{r['code']}")
    if not yielded_any and not local_code_texts:
        raise RuntimeError("No Python code source succeeded.")
    while local_code_texts:
        for txt in local_code_texts:
            yield txt


def _iter_finemath_with_fallback() -> Iterable[str]:
    from datasets import load_dataset

    for name in ("finemath-4plus", "infiwebmath-4plus"):
        try:
            print(f"[Corpus:finemath] Streaming HuggingFaceTB/finemath ({name})...", flush=True)
            ds = load_dataset("HuggingFaceTB/finemath", name, split="train", streaming=True)
            for row in ds:
                txt = row.get("text") or ""
                if len(txt) > 80:
                    yield txt
            return
        except Exception as exc:
            print(f"[Corpus:finemath] {name} error ({type(exc).__name__}: {exc}), trying next...", flush=True)
    raise RuntimeError("Failed to stream HuggingFaceTB/finemath.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--wiki-tokens", type=int, default=210_000_000)
    parser.add_argument("--fineweb-tokens", type=int, default=210_000_000)
    parser.add_argument("--cosmopedia-tokens", type=int, default=180_000_000)
    parser.add_argument("--finemath-tokens", type=int, default=120_000_000)
    parser.add_argument("--code-tokens", type=int, default=80_000_000)
    parser.add_argument("--incontext-tokens", type=int, default=40_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--n-probes", type=int, default=500)
    parser.add_argument("--dry-run-local", action="store_true", help="Build compact local-only shards offline for tests.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = args.out_dir.expanduser()
    tmp_dir = out_dir / "_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer_id, local_files_only=True)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)

    if args.dry_run_local:
        wiki_val_w = _BinShardWriter(out_dir / "val_wiki_fact.bin", eos_id)
        fw_val_w = _BinShardWriter(out_dir / "val_fineweb_fact.bin", eos_id)
        cos_val_w = _BinShardWriter(out_dir / "val_cosmopedia_reason.bin", eos_id)
        math_val_w = _BinShardWriter(out_dir / "val_finemath_reason.bin", eos_id)
        code_val_w = _BinShardWriter(out_dir / "val_code_reason.bin", eos_id)
        qa_val_w = _BinShardWriter(out_dir / "val_incontext_qa.bin", eos_id)
        fact_w = _BinShardWriter(out_dir / "fact_train.bin", eos_id)
        reason_w = _BinShardWriter(out_dir / "reason_train.bin", eos_id)

        synth_facts = [
            f"City{i} is the capital of Country{i}. Country{i} is located in Region{i % 7}."
            for i in range(600)
        ] + [
            f"Person{i} was born in Town{i}. Organization{i} was founded in City{i}."
            for i in range(600)
        ]
        synth_reason = [
            "def solve_math(x: int) -> int:\n    return x * x + 2 * x + 1\n"
            "Step 1: factor (x+1)^2. Question: what is solve_math(3)? Answer: 16."
            for _ in range(1200)
        ]
        _stream_into_val_and_train(
            name="dry_fact", text_iter=synth_facts, tok=tok, eos_id=eos_id,
            val_writer=wiki_val_w, val_target=4096, train_writer=fact_w, train_target=20_000,
            collect_probes=30, probe_token_cutoff=20_000,
        )
        _, _, probes = _stream_into_val_and_train(
            name="dry_probes", text_iter=synth_facts[250:], tok=tok, eos_id=eos_id,
            val_writer=fw_val_w, val_target=4096, train_writer=fact_w, train_target=20_000,
            collect_probes=30, probe_token_cutoff=20_000,
        )
        _stream_into_val_and_train(
            name="dry_reason", text_iter=synth_reason, tok=tok, eos_id=eos_id,
            val_writer=cos_val_w, val_target=4096, train_writer=reason_w, train_target=40_000,
        )
        for vw in (math_val_w, code_val_w, qa_val_w):
            for _ in range(80):
                vw.add_ids(tok("Context: A leads to B. Question: What follows A? Answer: B.", add_special_tokens=False)["input_ids"])
        counts = {
            w.path.name: w.close()
            for w in (wiki_val_w, fw_val_w, cos_val_w, math_val_w, code_val_w, qa_val_w, fact_w, reason_w)
        }
        np_p, np_cf = _finalize_probes(probes, out_dir)
        manifest = {"dry_run": True, "shards": counts, "n_mem_probes": np_p, "n_cf_probes": np_cf}
        (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2), flush=True)
        return

    from datasets import load_dataset

    shard_stats: dict[str, int] = {}

    # 1. Fact stream: Wikipedia (20231101.en) + FineWeb-Edu (sample-10BT)
    print("[Corpus] Streaming wikimedia/wikipedia 20231101.en...", flush=True)
    wiki_val_w = _BinShardWriter(out_dir / "val_wiki_fact.bin", eos_id)
    wiki_tmp_p = tmp_dir / "wiki_fact.tmp.bin"
    wiki_tr_w = _BinShardWriter(wiki_tmp_p, eos_id)
    wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    wiki_val_n, wiki_tr_n, probes = _stream_into_val_and_train(
        name="wikipedia",
        text_iter=(r.get("text") or "" for r in wiki_ds),
        tok=tok,
        eos_id=eos_id,
        val_writer=wiki_val_w,
        val_target=args.val_tokens,
        train_writer=wiki_tr_w,
        train_target=args.wiki_tokens,
        collect_probes=args.n_probes,
        probe_token_cutoff=min(150_000_000, int(args.wiki_tokens * 0.75)),
    )
    shard_stats["val_wiki_fact.bin"] = wiki_val_w.close()
    wiki_tr_w.close()

    print("[Corpus] Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
    fw_val_w = _BinShardWriter(out_dir / "val_fineweb_fact.bin", eos_id)
    fw_tmp_p = tmp_dir / "fineweb_fact.tmp.bin"
    fw_tr_w = _BinShardWriter(fw_tmp_p, eos_id)
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    fw_val_n, fw_tr_n, _ = _stream_into_val_and_train(
        name="fineweb_edu",
        text_iter=(r.get("text") or "" for r in fw_ds),
        tok=tok,
        eos_id=eos_id,
        val_writer=fw_val_w,
        val_target=args.val_tokens,
        train_writer=fw_tr_w,
        train_target=args.fineweb_tokens,
    )
    shard_stats["val_fineweb_fact.bin"] = fw_val_w.close()
    fw_tr_w.close()

    fact_total = _interleave_bin_shards(
        [(wiki_tmp_p, float(args.wiki_tokens)), (fw_tmp_p, float(args.fineweb_tokens))],
        out_dir / "fact_train.bin",
    )
    shard_stats["fact_train.bin"] = fact_total
    wiki_tmp_p.unlink(missing_ok=True)
    fw_tmp_p.unlink(missing_ok=True)

    # 2. Reasoning stream: Cosmopedia-v2 + FineMath-4plus + Python Code + Local In-Context QA
    print("[Corpus] Streaming HuggingFaceTB/smollm-corpus (cosmopedia-v2)...", flush=True)
    cos_val_w = _BinShardWriter(out_dir / "val_cosmopedia_reason.bin", eos_id)
    cos_tmp_p = tmp_dir / "cosmopedia_reason.tmp.bin"
    cos_tr_w = _BinShardWriter(cos_tmp_p, eos_id)
    cos_ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
    _, cos_tr_n, _ = _stream_into_val_and_train(
        name="cosmopedia_v2",
        text_iter=(r.get("text") or "" for r in cos_ds),
        tok=tok,
        eos_id=eos_id,
        val_writer=cos_val_w,
        val_target=args.val_tokens,
        train_writer=cos_tr_w,
        train_target=args.cosmopedia_tokens,
    )
    shard_stats["val_cosmopedia_reason.bin"] = cos_val_w.close()
    cos_tr_w.close()

    math_val_w = _BinShardWriter(out_dir / "val_finemath_reason.bin", eos_id)
    math_tmp_p = tmp_dir / "finemath_reason.tmp.bin"
    math_tr_w = _BinShardWriter(math_tmp_p, eos_id)
    _, math_tr_n, _ = _stream_into_val_and_train(
        name="finemath",
        text_iter=_iter_finemath_with_fallback(),
        tok=tok,
        eos_id=eos_id,
        val_writer=math_val_w,
        val_target=args.val_tokens,
        train_writer=math_tr_w,
        train_target=args.finemath_tokens,
    )
    shard_stats["val_finemath_reason.bin"] = math_val_w.close()
    math_tr_w.close()

    code_val_w = _BinShardWriter(out_dir / "val_code_reason.bin", eos_id)
    code_tmp_p = tmp_dir / "code_reason.tmp.bin"
    code_tr_w = _BinShardWriter(code_tmp_p, eos_id)
    _, code_tr_n, _ = _stream_into_val_and_train(
        name="python_code",
        text_iter=_iter_online_code(),
        tok=tok,
        eos_id=eos_id,
        val_writer=code_val_w,
        val_target=args.val_tokens,
        train_writer=code_tr_w,
        train_target=args.code_tokens,
    )
    shard_stats["val_code_reason.bin"] = code_val_w.close()
    code_tr_w.close()

    qa_val_w = _BinShardWriter(out_dir / "val_incontext_qa.bin", eos_id)
    qa_tmp_p = tmp_dir / "incontext_qa.tmp.bin"
    qa_tr_w = _BinShardWriter(qa_tmp_p, eos_id)
    qa_val_texts = _build_local_qa_texts("validation")
    qa_tr_texts = _build_local_qa_texts("train")

    def _cycled(items: list[str]) -> Iterable[str]:
        while items:
            for item in items:
                yield item

    _stream_into_val_and_train(
        name="incontext_qa_val",
        text_iter=qa_val_texts,
        tok=tok,
        eos_id=eos_id,
        val_writer=None,
        val_target=0,
        train_writer=qa_val_w,
        train_target=min(args.val_tokens, 1_500_000),
    )
    _, qa_tr_n, _ = _stream_into_val_and_train(
        name="incontext_qa_train",
        text_iter=_cycled(qa_tr_texts),
        tok=tok,
        eos_id=eos_id,
        val_writer=None,
        val_target=0,
        train_writer=qa_tr_w,
        train_target=args.incontext_tokens,
    )
    shard_stats["val_incontext_qa.bin"] = qa_val_w.close()
    qa_tr_w.close()

    reason_total = _interleave_bin_shards(
        [
            (cos_tmp_p, float(cos_tr_n)),
            (math_tmp_p, float(math_tr_n)),
            (code_tmp_p, float(code_tr_n)),
            (qa_tmp_p, float(qa_tr_n)),
        ],
        out_dir / "reason_train.bin",
    )
    shard_stats["reason_train.bin"] = reason_total
    for p in (cos_tmp_p, math_tmp_p, code_tmp_p, qa_tmp_p):
        p.unlink(missing_ok=True)
    if tmp_dir.exists():
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    n_mem, n_cf = _finalize_probes(probes, out_dir)
    manifest = {
        "tokenizer_id": args.tokenizer_id,
        "vocab_size": int(tok.vocab_size),
        "eos_id": eos_id,
        "shards": shard_stats,
        "fact_components": {"wikipedia": wiki_tr_n, "fineweb_edu": fw_tr_n},
        "reason_components": {
            "cosmopedia_v2": cos_tr_n,
            "finemath": math_tr_n,
            "python_code": code_tr_n,
            "incontext_qa": qa_tr_n,
        },
        "n_mem_probes": n_mem,
        "n_cf_probes": n_cf,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
