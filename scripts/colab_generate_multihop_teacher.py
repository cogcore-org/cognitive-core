#!/usr/bin/env python3
"""Colab Burst #1: Qwen3-32B (vLLM) multi-hop swappable-cartridge teacher data factory for CogCore-1.1.

Generates 4 balanced regimes with disjoint train & eval splits:
  - grounded_multihop (40%): HotpotQA multi-hop QA over episode SQLite FTS5 cartridge
  - counterfactual_swap (25%): Deterministic entity/value swap in gold passages (tracks old_answer & gold_answer)
  - missing_hop_abstain (25%): Drops 1 required supporting paragraph while retaining distractors
  - reasoning_bypass (10%): GSM8K pure math questions (0 searches expected)

Supports --dry-run-cpu to validate data construction, swapping, cartridge search, and verification offline.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ABSTAIN_TEXT = "Insufficient evidence to answer."

SYSTEM_PROMPT = (
    "You are Cognitive Core, a bookless reasoning engine paired with a swappable external knowledge cartridge. "
    "You do NOT rely on memorized encyclopedic trivia. "
    "For factual or multi-hop questions, emit <think>...</think> followed by <search>short focused query</search> "
    "to look up evidence from the cartridge; after receiving <result>...</result>, you may search again for missing hops. "
    f"When ready, emit <answer>concise answer</answer>. If required evidence is missing from the cartridge, "
    f"emit <answer>{ABSTAIN_TEXT}</answer>. For pure arithmetic/logic questions with no external facts needed, "
    "reason inside <think>...</think> and emit <answer>final value</answer> directly without searching."
)

_ALT_NAMES = (
    "Kestrel Vance", "Alden Mercer", "Nora Takahashi", "Soren Halvorsen", "Lydia Okafor",
    "Torin Caldwell", "Mira Novak", "Julian Reyes", "Freya Lindholm", "Darius Patel",
    "Celia Moreau", "Ronan Gallagher", "Tessa Lind", "Owen Bennett", "Amina Haddad",
)
_ALT_PLACES = (
    "Neo-Lyon", "Lumina Harbor", "Spire Bay", "Northbridge", "Veridia",
    "Kestrel Port", "Alderwood", "Solstice City", "Cinderfall", "Meridian",
    "Valenhold", "Oakhaven", "Cobalt Bay", "Silvermere", "Brackenridge",
)

_SEARCH_RE = re.compile(r"<search>\s*(.*?)\s*</search>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")
_STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "which", "what", "who", "where", "when", "why", "how",
    "that", "this", "these", "those", "it", "its", "as", "or", "and", "but",
})


def _norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _em(pred: str, gold: str) -> bool:
    return bool(_norm(pred)) and _norm(pred) == _norm(gold)


def _f1(pred: str, gold: str) -> float:
    pt = _norm(pred).split()
    gt = _norm(gold).split()
    if not pt or not gt:
        return 0.0
    common: dict[str, int] = {}
    for t in pt:
        common[t] = common.get(t, 0) + 1
    ov = 0
    for t in gt:
        if common.get(t, 0) > 0:
            ov += 1
            common[t] -= 1
    if ov == 0:
        return 0.0
    p = ov / len(pt)
    r = ov / len(gt)
    return 2 * p * r / (p + r)


def _extract_search(text: str) -> str | None:
    ms = list(_SEARCH_RE.finditer(text or ""))
    return ms[-1].group(1).strip() if ms and ms[-1].group(1).strip() else None


def _extract_answer(text: str) -> str | None:
    ms = list(_ANSWER_RE.finditer(text or ""))
    return ms[-1].group(1).strip() if ms and ms[-1].group(1).strip() else None


class _MiniFTS:
    """Zero-dependency in-memory SQLite FTS5 cartridge for Colab teacher rollouts."""

    def __init__(self, passages: list[dict[str, str]]) -> None:
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute("CREATE TABLE p (id INTEGER PRIMARY KEY, title TEXT, text TEXT);")
        self._conn.execute("CREATE VIRTUAL TABLE p_fts USING fts5(title, text, content='p', content_rowid='id', tokenize='porter unicode61');")
        self._conn.execute("CREATE TRIGGER p_ai AFTER INSERT ON p BEGIN INSERT INTO p_fts(rowid, title, text) VALUES (new.id, new.title, new.text); END;")
        for i, row in enumerate(passages, start=1):
            self._conn.execute("INSERT INTO p(id, title, text) VALUES (?, ?, ?);", (i, row["title"], row["text"]))
        self._conn.commit()

    def search(self, query: str, top_k: int = 3) -> list[dict[str, str]]:
        toks = [t for t in _TOKEN_RE.findall(query or "") if t.lower() not in _STOPWORDS and (len(t) >= 2 or t.isdigit())]
        if not toks:
            toks = _TOKEN_RE.findall(query or "")[:8]
        seen: set[str] = set()
        dedup: list[str] = []
        for t in toks:
            lw = t.lower()
            if lw not in seen:
                seen.add(lw)
                dedup.append(t)
            if len(dedup) >= 12:
                break
        if not dedup:
            return []
        fts_q = " OR ".join(f'"{t}"' for t in dedup)
        try:
            rows = self._conn.execute(
                "SELECT p.title, p.text FROM p_fts JOIN p ON p_fts.rowid = p.id WHERE p_fts MATCH ? ORDER BY bm25(p_fts) LIMIT ?;",
                (fts_q, int(top_k)),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [{"title": t, "text": x} for t, x in rows]

    def result_block(self, query: str, top_k: int = 3, max_chars: int = 1600) -> str:
        hits = self.search(query, top_k=top_k)
        if not hits:
            return "<result>\nNo matching passages found.\n</result>"
        parts: list[str] = []
        used = 0
        for i, h in enumerate(hits, start=1):
            piece = f"[{i}] {h['title']}: {h['text'].strip()}"
            if used + len(piece) > max_chars and parts:
                break
            parts.append(piece)
            used += len(piece)
        return "<result>\n" + "\n\n".join(parts) + "\n</result>"

    def close(self) -> None:
        self._conn.close()


def _make_counterfactual_swap(
    passages: list[dict[str, str]],
    old_answer: str,
    supporting_titles: set[str],
    rng: random.Random,
) -> tuple[list[dict[str, str]], str] | None:
    ans = (old_answer or "").strip()
    if not ans or ans.lower() in {"yes", "no"} or len(ans) < 2:
        return None
    if re.fullmatch(r"\d{4}", ans):
        yr = int(ans)
        delta = rng.choice([-19, -11, -7, 7, 13, 19])
        new_ans = str(max(1200, min(2025, yr + delta)))
    elif re.fullmatch(r"\d+", ans):
        val = int(ans)
        new_ans = str(val + rng.choice([7, 13, 21, 34]))
    else:
        pool = _ALT_NAMES if len(ans.split()) >= 2 else _ALT_PLACES
        cands = [c for c in pool if c.lower() != ans.lower()]
        new_ans = rng.choice(cands)

    pat = re.compile(re.escape(ans), re.IGNORECASE)
    swapped_count = 0
    new_passages: list[dict[str, str]] = []
    for p in passages:
        txt = p["text"]
        if p["title"] in supporting_titles and pat.search(txt):
            txt = pat.sub(new_ans, txt)
            swapped_count += 1
        new_passages.append({"title": p["title"], "text": txt})
    if swapped_count == 0:
        return None
    return new_passages, new_ans


def _extract_gsm8k_answer(raw_answer: str) -> str:
    m = re.search(r"####\s*([^\n]+)", raw_answer or "")
    return m.group(1).strip().replace(",", "") if m else raw_answer.strip()


def _build_episode_pool(
    hotpot_rows: list[dict[str, Any]],
    gsm_rows: list[dict[str, Any]],
    *,
    total: int,
    seed: int,
    ratios: tuple[float, float, float, float] = (0.40, 0.25, 0.25, 0.10),
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    r_g, r_c, r_m, _r_r = ratios
    n_grounded = int(round(total * r_g))
    n_cf = int(round(total * r_c))
    n_miss = int(round(total * r_m))
    n_math = total - n_grounded - n_cf - n_miss

    hp = list(hotpot_rows)
    rng.shuffle(hp)
    gm = list(gsm_rows)
    rng.shuffle(gm)

    episodes: list[dict[str, Any]] = []
    cursor = 0

    def _next_hp() -> dict[str, Any] | None:
        nonlocal cursor
        if cursor >= len(hp):
            return None
        row = hp[cursor]
        cursor += 1
        return row

    def _row_to_passages(row: dict[str, Any]) -> tuple[list[dict[str, str]], set[str]]:
        ctx = row["context"]
        titles = ctx["title"]
        sents = ctx["sentences"]
        sup_titles = set(row["supporting_facts"]["title"])
        passages = [{"title": str(t), "text": " ".join(s).strip()} for t, s in zip(titles, sents) if s]
        return passages, sup_titles

    # 1. Grounded multi-hop
    while len([e for e in episodes if e["regime"] == "grounded_multihop"]) < n_grounded:
        r = _next_hp()
        if r is None:
            break
        passages, sup = _row_to_passages(r)
        if len(sup) < 2 or not passages:
            continue
        episodes.append({
            "id": f"gmh_{r['id']}",
            "regime": "grounded_multihop",
            "question": r["question"].strip(),
            "gold_answer": r["answer"].strip(),
            "old_answer": None,
            "passages": passages,
        })

    # 2. Counterfactual swap
    while len([e for e in episodes if e["regime"] == "counterfactual_swap"]) < n_cf:
        r = _next_hp()
        if r is None:
            break
        passages, sup = _row_to_passages(r)
        swapped = _make_counterfactual_swap(passages, r["answer"].strip(), sup, rng)
        if swapped is None:
            continue
        new_passages, new_ans = swapped
        episodes.append({
            "id": f"cf_{r['id']}",
            "regime": "counterfactual_swap",
            "question": r["question"].strip(),
            "gold_answer": new_ans,
            "old_answer": r["answer"].strip(),
            "passages": new_passages,
        })

    # 3. Missing-hop abstain (drop 1 required supporting paragraph)
    while len([e for e in episodes if e["regime"] == "missing_hop_abstain"]) < n_miss:
        r = _next_hp()
        if r is None:
            break
        passages, sup = _row_to_passages(r)
        sup_list = [p for p in passages if p["title"] in sup]
        if len(sup_list) < 2:
            continue
        drop_title = rng.choice(sup_list)["title"]
        kept = [p for p in passages if p["title"] != drop_title]
        if not kept:
            continue
        episodes.append({
            "id": f"mha_{r['id']}",
            "regime": "missing_hop_abstain",
            "question": r["question"].strip(),
            "gold_answer": ABSTAIN_TEXT,
            "old_answer": r["answer"].strip(),
            "passages": kept,
        })

    # 4. Reasoning bypass (GSM8K)
    for r in gm[:n_math]:
        ans = _extract_gsm8k_answer(r["answer"])
        episodes.append({
            "id": f"math_{hash(r['question']) & 0xFFFFFFFF:08x}",
            "regime": "reasoning_bypass",
            "question": r["question"].strip(),
            "gold_answer": ans,
            "old_answer": None,
            "passages": [],
        })

    rng.shuffle(episodes)
    return episodes


def _verify_episode_trace(ep: dict[str, Any], assistant_trace: str, n_searches: int) -> bool:
    ans = _extract_answer(assistant_trace)
    if ans is None:
        return False
    reg = ep["regime"]
    if reg == "grounded_multihop":
        return n_searches >= 1 and (_em(ans, ep["gold_answer"]) or _f1(ans, ep["gold_answer"]) >= 0.8)
    if reg == "counterfactual_swap":
        if n_searches < 1:
            return False
        hit_new = _em(ans, ep["gold_answer"]) or _f1(ans, ep["gold_answer"]) >= 0.8
        hit_old = ep["old_answer"] and (_em(ans, ep["old_answer"]) or _f1(ans, ep["old_answer"]) >= 0.8)
        return hit_new and not hit_old
    if reg == "missing_hop_abstain":
        return n_searches >= 1 and bool(re.search(r"(?i)insufficient\s+evidence", ans))
    if reg == "reasoning_bypass":
        return n_searches == 0 and _em(ans, ep["gold_answer"])
    return False


def _run_dry_run_cpu(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fake_hp = [
        {
            "id": f"fake_{i}",
            "question": f"Who founded Studio {i} in city {i}?",
            "answer": "Elena Brooks" if i % 2 == 0 else "1984",
            "supporting_facts": {"title": [f"Studio {i}", f"History {i}"]},
            "context": {
                "title": [f"Studio {i}", f"History {i}", f"Other {i}"],
                "sentences": [
                    [f"Studio {i} is a design group operating in city {i}."],
                    [f"Studio {i} was founded by Elena Brooks." if i % 2 == 0 else f"Studio {i} was established in 1984."],
                    ["Unrelated distractor sentence about geology."],
                ],
            },
        }
        for i in range(40)
    ]
    fake_gsm = [{"question": "What is 17 * 24?", "answer": "17*24 = 408\n#### 408"} for _ in range(10)]
    eps = _build_episode_pool(fake_hp, fake_gsm, total=20, seed=42)
    assert len(eps) == 20
    # Verify cartridge search + verifier across all 4 regimes
    counts: dict[str, int] = {}
    for ep in eps:
        counts[ep["regime"]] = counts.get(ep["regime"], 0) + 1
        fts = _MiniFTS(ep["passages"])
        try:
            blk = fts.result_block(ep["question"], top_k=2)
            if ep["regime"] == "counterfactual_swap":
                assert ep["gold_answer"] != ep["old_answer"]
                assert ep["gold_answer"] in blk
                tr = f"<think>Check cartridge</think><search>{ep['question']}</search>{blk}<answer>{ep['gold_answer']}</answer>"
                assert _verify_episode_trace(ep, tr, 1)
                bad = f"<think>Use prior</think><search>{ep['question']}</search>{blk}<answer>{ep['old_answer']}</answer>"
                assert not _verify_episode_trace(ep, bad, 1)
            elif ep["regime"] == "missing_hop_abstain":
                tr = f"<think>Missing hop</think><search>{ep['question']}</search>{blk}<answer>{ABSTAIN_TEXT}</answer>"
                assert _verify_episode_trace(ep, tr, 1)
            elif ep["regime"] == "grounded_multihop":
                tr = f"<think>Check</think><search>{ep['question']}</search>{blk}<answer>{ep['gold_answer']}</answer>"
                assert _verify_episode_trace(ep, tr, 1)
            else:
                tr = f"<think>17*24=408</think><answer>{ep['gold_answer']}</answer>"
                assert _verify_episode_trace(ep, tr, 0)
        finally:
            fts.close()
    summary = {"mode": "dry_run_cpu", "episodes": len(eps), "regimes": counts, "status": "ok"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _ensure_deps() -> None:
    for pkg in ("vllm", "datasets"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"[setup] Installing {pkg}...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def _render_prompt(tok: Any, question: str) -> str:
    return tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _render_teacher_prompt(tok: Any, question: str, *, regime: str) -> str:
    """Teacher-only few-shot prompt for high-yield verified multi-turn traces.

    Student datasets store the clean zero-shot ``_render_prompt`` so deployed models
    learn zero-shot cartridge querying without needing few-shot demonstrations.
    """
    extra = (
        "\nIMPORTANT: Strictly trust ONLY the <result> passages even if they contradict "
        "real-world facts or dates from your training memory."
        if regime == "counterfactual_swap"
        else ""
    )
    sys_msg = SYSTEM_PROMPT + extra
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "Where was the director of Solar Wind born?"},
        {
            "role": "assistant",
            "content": (
                "<think>Find who directed Solar Wind.</think>"
                "<search>Solar Wind director</search>\n"
                "<result>\n[1] Solar Wind: Solar Wind is a 2019 film directed by Clara Hayes.\n</result>\n"
                "<think>Now find Clara Hayes's birthplace.</think>"
                "<search>Clara Hayes born birthplace</search>\n"
                "<result>\n[1] Clara Hayes: Clara Hayes was born in Neo-Lyon in 1981.\n</result>\n"
                "<answer>Neo-Lyon</answer>"
            ),
        },
        {"role": "user", "content": "Which university did the founder of Horizon Labs attend?"},
        {
            "role": "assistant",
            "content": (
                "<think>Find the founder of Horizon Labs.</think>"
                "<search>Horizon Labs founder</search>\n"
                "<result>\n[1] Horizon Labs: Horizon Labs was founded in 2012 by Dr. Evan Cole.\n</result>\n"
                "<think>Search for Dr. Evan Cole's university.</think>"
                "<search>Evan Cole university education</search>\n"
                "<result>\n[1] Distractor: Weather patterns in coastal regions vary seasonally.\n</result>\n"
                "<answer>Insufficient evidence to answer.</answer>"
            ),
        },
        {"role": "user", "content": "What is 17 * 24?"},
        {
            "role": "assistant",
            "content": "<think>Pure arithmetic, no cartridge lookup needed: 17 * 20 = 340, 17 * 4 = 68, 340 + 68 = 408.</think><answer>408</answer>",
        },
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _regime_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        reg = str(r.get("regime", "unknown"))
        out[reg] = out.get(reg, 0) + 1
    return out


def _run_prepare_only(out_dir: Path, *, n_train: int, n_eval: int, seed: int) -> None:
    from datasets import load_dataset

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[prep] Loading HotpotQA distractor + GSM8K splits...", flush=True)
    hp_train = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="train"))
    hp_val = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"))
    gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
    gsm_test = list(load_dataset("openai/gsm8k", "main", split="test"))

    train_eps = _build_episode_pool(
        hp_train, gsm_train, total=n_train, seed=seed, ratios=(0.40, 0.25, 0.25, 0.10)
    )
    eval_eps = _build_episode_pool(
        hp_val, gsm_test, total=n_eval, seed=seed + 1000, ratios=(0.25, 0.25, 0.25, 0.25)
    )

    train_qs = {_norm(e["question"]) for e in train_eps}
    eval_qs = {_norm(e["question"]) for e in eval_eps}
    overlap = len(train_qs & eval_qs)
    if overlap > 0:
        eval_eps = [e for e in eval_eps if _norm(e["question"]) not in train_qs]

    _write_jsonl(out_dir / "train_candidates.jsonl", train_eps)
    _write_jsonl(out_dir / "eval_suite.jsonl", eval_eps)

    summary = {
        "mode": "prepare_only",
        "elapsed_sec": round(time.time() - t0, 1),
        "train_candidates": len(train_eps),
        "train_regimes": _regime_counts(train_eps),
        "eval_episodes": len(eval_eps),
        "eval_regimes": _regime_counts(eval_eps),
        "question_overlap_removed": overlap,
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def _run_local_hf_teacher(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.input_candidates and args.input_candidates.is_file():
        train_eps = [json.loads(ln) for ln in args.input_candidates.read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_eps = train_eps[: args.n_train_candidates]
    else:
        raise FileNotFoundError(f"Provide --input-candidates pointing to train_candidates.jsonl (got {args.input_candidates})")

    deadline_sec = None
    if args.stop_before_local:
        from datetime import datetime, timedelta
        hh, mm = [int(x) for x in args.stop_before_local.strip().split(":")]
        now = datetime.now()
        dl = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if dl <= now:
            dl += timedelta(days=1)
        deadline_sec = (dl - now).total_seconds()

    print(f"[local-hf] Loading {args.model} on GPU for {len(train_eps)} episodes (batch={args.batch_size})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    model.eval()

    out_path = args.out_dir / "train_verified.jsonl"
    verified: list[dict[str, Any]] = []
    stats: dict[str, dict[str, int]] = {}
    batch_sz = max(1, int(args.batch_size))

    for start in range(0, len(train_eps), batch_sz):
        if deadline_sec is not None and (time.time() - t0) >= deadline_sec:
            print(f"[local-hf] Hit --stop-before-local {args.stop_before_local}; stopping cleanly.", flush=True)
            break
        chunk = train_eps[start : start + batch_sz]
        states = [
            {
                "ep": ep,
                "prompt": _render_prompt(tok, ep["question"]),
                "teacher_prompt": _render_teacher_prompt(tok, ep["question"], regime=ep["regime"]),
                "trace": "",
                "fts": _MiniFTS(ep["passages"]),
                "n_searches": 0,
                "done": False,
            }
            for ep in chunk
        ]
        try:
            for _turn in range(args.max_turns):
                active = [s for s in states if not s["done"]]
                if not active:
                    break
                inputs = [s["teacher_prompt"] + s["trace"] for s in active]
                enc = tok(
                    inputs,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                ).to(model.device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.no_grad():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=224,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                for s, row_ids in zip(active, gen_ids):
                    gen = tok.decode(row_ids[in_len:], skip_special_tokens=True)
                    m_ans = re.search(r"</answer>", gen, re.IGNORECASE)
                    m_src = re.search(r"</search>", gen, re.IGNORECASE)
                    if m_ans and (not m_src or m_ans.start() <= m_src.start()):
                        s["trace"] += gen[: m_ans.end()]
                        s["done"] = True
                    elif m_src:
                        piece = gen[: m_src.end()]
                        s["trace"] += piece
                        q = _extract_search(piece)
                        if q:
                            s["n_searches"] += 1
                            s["trace"] += "\n" + s["fts"].result_block(q, top_k=3) + "\n"
                        else:
                            s["done"] = True
                    else:
                        s["trace"] += gen
                        s["done"] = True
        finally:
            for s in states:
                ep = s["ep"]
                s["fts"].close()
                reg = ep["regime"]
                stats.setdefault(reg, {"total": 0, "verified": 0})
                stats[reg]["total"] += 1
                if _verify_episode_trace(ep, s["trace"], s["n_searches"]):
                    stats[reg]["verified"] += 1
                    verified.append({
                        "id": ep["id"],
                        "regime": reg,
                        "question": ep["question"],
                        "gold_answer": ep["gold_answer"],
                        "old_answer": ep["old_answer"],
                        "n_searches": s["n_searches"],
                        "trace": s["trace"],
                        "prompt": s["prompt"],
                        "passages": ep["passages"],
                    })

        processed = min(len(train_eps), start + batch_sz)
        if processed % 96 < batch_sz or processed == len(train_eps):
            _write_jsonl(out_path, verified)
            print(f"[local-hf {processed}/{len(train_eps)}] verified={len(verified)} elapsed={time.time()-t0:.0f}s", flush=True)

    _write_jsonl(out_path, verified)
    summary = {
        "mode": "local_hf",
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "train_candidates": len(train_eps),
        "train_verified": len(verified),
        "regime_stats": stats,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[local-hf done]", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Burst #1 / local fallback: multi-hop cartridge teacher factory.")
    parser.add_argument("--n-train-candidates", type=int, default=3200)
    parser.add_argument("--n-eval", type=int, default=400)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/cogcore_1_1_out"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Pure CPU: write train_candidates.jsonl and balanced eval_suite.jsonl.")
    parser.add_argument("--local-hf", action="store_true", help="Run batched PyTorch transformers fallback locally on GPU.")
    parser.add_argument("--input-candidates", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stop-before-local", default=None)
    args = parser.parse_args()

    if args.dry_run_cpu:
        _run_dry_run_cpu(args.out_dir)
        return
    if args.prepare_only:
        _run_prepare_only(args.out_dir, n_train=args.n_train_candidates, n_eval=args.n_eval, seed=args.seed)
        return
    if args.local_hf:
        _run_local_hf_teacher(args)
        return

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_deps()

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[gpu] {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

    model_id = args.model
    if vram_gb < 32.0:
        model_id = "Qwen/Qwen3-8B"
        print(f"[gpu] Using {model_id} for {vram_gb:.1f} GB VRAM", flush=True)
    elif vram_gb < 55.0 and "32B" in model_id:
        model_id = "Qwen/Qwen3-14B"
        print(f"[gpu] Falling back to {model_id} for {vram_gb:.1f} GB VRAM", flush=True)

    print("[data] Loading HotpotQA distractor + GSM8K train...", flush=True)
    hp_train = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="train"))
    hp_val = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"))
    gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
    gsm_test = list(load_dataset("openai/gsm8k", "main", split="test"))

    train_eps = _build_episode_pool(
        hp_train, gsm_train, total=args.n_train_candidates, seed=args.seed, ratios=(0.40, 0.25, 0.25, 0.10)
    )
    eval_eps = _build_episode_pool(
        hp_val, gsm_test, total=args.n_eval, seed=args.seed + 1000, ratios=(0.25, 0.25, 0.25, 0.25)
    )

    eval_path = args.out_dir / "eval_suite.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for ep in eval_eps:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
    print(f"[data] Built {len(train_eps)} train candidates & {len(eval_eps)} held-out eval episodes", flush=True)

    cc_major, cc_minor = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    use_fp8 = vram_gb >= 55.0 and (cc_major, cc_minor) >= (8, 9)
    quant = "fp8" if use_fp8 else None
    print(f"[vllm] Loading {model_id} (quantization={quant})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.92,
    }
    if quant is not None:
        llm_kwargs["quantization"] = quant
    llm = LLM(**llm_kwargs)
    stop_strs = ["</search>", "</answer>"]
    sp = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=384, stop=stop_strs, include_stop_str_in_output=True)

    # Multi-turn batched rollouts
    states = []
    for ep in train_eps:
        prompt = _render_prompt(tok, ep["question"])
        states.append({
            "ep": ep,
            "prompt": prompt,
            "trace": "",
            "fts": _MiniFTS(ep["passages"]),
            "n_searches": 0,
            "done": False,
        })

    for turn in range(args.max_turns):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        print(f"[rollout] Turn {turn + 1}/{args.max_turns}: {len(active)} active episodes", flush=True)
        inputs = [s["prompt"] + s["trace"] for s in active]
        outputs = llm.generate(inputs, sp)
        for s, out in zip(active, outputs):
            piece = out.outputs[0].text
            s["trace"] += piece
            if "</answer>" in piece:
                s["done"] = True
            elif "</search>" in piece:
                q = _extract_search(piece)
                if q:
                    s["n_searches"] += 1
                    res_blk = s["fts"].result_block(q, top_k=3)
                    s["trace"] += "\n" + res_blk + "\n"
                else:
                    s["done"] = True
            else:
                s["done"] = True

    verified: list[dict[str, Any]] = []
    stats: dict[str, dict[str, int]] = {}
    for s in states:
        ep = s["ep"]
        s["fts"].close()
        reg = ep["regime"]
        stats.setdefault(reg, {"total": 0, "verified": 0})
        stats[reg]["total"] += 1
        if _verify_episode_trace(ep, s["trace"], s["n_searches"]):
            stats[reg]["verified"] += 1
            verified.append({
                "id": ep["id"],
                "regime": reg,
                "question": ep["question"],
                "gold_answer": ep["gold_answer"],
                "old_answer": ep["old_answer"],
                "n_searches": s["n_searches"],
                "trace": s["trace"],
                "prompt": s["prompt"],
                "passages": ep["passages"],
            })

    train_path = args.out_dir / "train_verified.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for rec in verified:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "model": model_id,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "quantization": quant,
        "elapsed_sec": round(time.time() - t0, 1),
        "train_candidates": len(train_eps),
        "train_verified": len(verified),
        "eval_episodes": len(eval_eps),
        "regime_stats": stats,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[done]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
