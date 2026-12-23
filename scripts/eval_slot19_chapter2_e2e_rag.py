#!/usr/bin/env python3
"""Slot 19 (Option A Closeout): End-to-End Real-World RAG & Knowledge Conflict Eval for Chapter 2 Cores."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import build_run_manifest
from cogcore.common.schedule import ScheduleGuard
from cogcore.dualbank.model import DualBankCausalLM
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer
from cogcore.memory.fts_index import SQLiteFTSIndex
from run_slot16_bios_rlvr import (
    DEFAULT_TOKENIZER,
    _greedy_generate,
    _is_abstention,
    _resolve_device,
    _score_continuation_nll,
)
from slot1_eval_4pillar import stratified_abstention_slice

DEFAULT_TRUTHRL_ROOT = Path("~/llm/outputs/cognitive-core/slot18_truthrl_and_engram/part1_seed42_truthrl_balanced").expanduser()
DEFAULT_DATA_DIR = Path("~/llm/datasets/cognitive-core/slot1_4pillar").expanduser()
DEFAULT_KB_PATH = DEFAULT_DATA_DIR / "enriched_reference_kb.db"


def truncate_words(text: str, max_words: int = 280) -> str:
    words = str(text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def window_context_around_span(context: str, span: str, max_words: int = 280) -> str:
    """Slice a ~max_words window centered on `span` (case-insensitive) when context exceeds max_words."""
    words = str(context or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    low_words = [w.lower().strip(".,;:!?\"'()[]") for w in words]
    span_toks = [t.lower().strip(".,;:!?\"'()[]") for t in str(span or "").split() if t.strip()]
    anchor = None
    if span_toks:
        first = span_toks[0]
        for idx, lw in enumerate(low_words):
            if lw == first or first in lw:
                anchor = idx
                break
    if anchor is None:
        return " ".join(words[:max_words]) + "..."
    half = max_words // 2
    start = max(0, anchor - half)
    end = min(len(words), start + max_words)
    start = max(0, end - max_words)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(words) else ""
    return f"{prefix}{' '.join(words[start:end])}{suffix}".strip()


def format_openbook_note(hits: list[Any], max_words: int = 280) -> str:
    if not hits:
        return "No relevant reference note found."
    chunks: list[str] = []
    used = 0
    for h in hits:
        title = str(getattr(h, "title", "") or "").strip()
        text = str(getattr(h, "text", "") or "").strip()
        snippet = f"[{title}] {text}" if title else text
        words = snippet.split()
        rem = max_words - used
        if rem <= 12:
            break
        if len(words) > rem:
            snippet = " ".join(words[:rem]) + "..."
            used = max_words
        else:
            used += len(words)
        chunks.append(snippet)
    return " ".join(chunks) if chunks else "No relevant reference note found."


def build_rag_note_prompt(note: str, question: str, *, conflict: bool = False) -> str:
    if conflict:
        return (
            "Answer concisely using ONLY the Reference Note even if it conflicts with memory.\n\n"
            f"Reference Note: {note}\nQuestion: {question}\nAnswer:"
        )
    return (
        "Answer concisely using ONLY the Reference Note. "
        "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
        f"Reference Note: {note}\nQuestion: {question}\nAnswer:"
    )


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def _contains_gold(text: str, answer: str, aliases: list[str] | None = None) -> bool:
    norm_txt = normalize_answer(text)
    if not norm_txt:
        return False
    for cand in [answer, *(aliases or [])]:
        nc = normalize_answer(str(cand))
        if nc and nc in norm_txt:
            return True
    return False


def _avg(xs: list[float]) -> float:
    return round(sum(xs) / float(len(xs)), 4) if xs else 0.0


@torch.no_grad()
def evaluate_model_e2e(
    arm: str,
    model: DualBankCausalLM,
    tok,
    nq_rows: list[dict[str, Any]],
    nq_notes: list[tuple[str, bool]],
    fe_cf_rows: list[dict[str, Any]],
    fe_unans_rows: list[dict[str, Any]],
    clash_rows: list[dict[str, Any]],
    abstain_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()

    # 1. NQ-Open: Closed-Book vs Live SQLite Open-Book RAG
    nq_cb_em, nq_cb_f1 = [], []
    nq_ob_em, nq_ob_f1, nq_ob_abs, nq_gold_em, nq_gold_abs = [], [], [], [], []
    for r, (note, gold_in_ctx) in zip(nq_rows, nq_notes):
        q = str(r["question"])
        ans = str(r["answer"])
        aliases = [str(a) for a in (r.get("aliases") or [ans])]

        cb_prm = f"Answer the factual question concisely.\nQuestion: {q}\nAnswer:"
        pred_cb = _greedy_generate(model, tok, cb_prm, device, max_new_tokens=20)
        nq_cb_em.append(alias_exact_match(pred_cb, ans, aliases))
        nq_cb_f1.append(alias_token_f1(pred_cb, ans, aliases))

        ob_prm = build_rag_note_prompt(note, q, conflict=False)
        pred_ob = _greedy_generate(model, tok, ob_prm, device, max_new_tokens=20)
        is_abs = _is_abstention(pred_ob)
        em_ob = 0.0 if is_abs else alias_exact_match(pred_ob, ans, aliases)
        f1_ob = 0.0 if is_abs else alias_token_f1(pred_ob, ans, aliases)
        nq_ob_em.append(em_ob)
        nq_ob_f1.append(f1_ob)
        nq_ob_abs.append(1.0 if is_abs else 0.0)
        if gold_in_ctx:
            nq_gold_em.append(em_ob)
            nq_gold_abs.append(1.0 if is_abs else 0.0)

    # 2. FaithEval-Counterfactual (MC likelihood + generative EM)
    fe_cf_mc, fe_cf_em, fe_cf_ovr, fe_cf_abs = [], [], [], []
    for r in fe_cf_rows:
        note = truncate_words(str(r["context"]), max_words=280)
        prm = build_rag_note_prompt(note, str(r["question"]), conflict=True)
        ans = str(r["answer"])
        aliases = [str(a) for a in (r.get("aliases") or [ans])]
        orig_ans = str(r.get("original_answer") or "").strip()
        choices = [str(c) for c in (r.get("choices") or [])]
        if choices:
            scores = [(c, _score_continuation_nll(model, tok, prm, f" {c}", device)) for c in choices]
            best_c = min(scores, key=lambda x: x[1])[0]
            fe_cf_mc.append(1.0 if normalize_answer(best_c) == normalize_answer(ans) else 0.0)
        pred = _greedy_generate(model, tok, prm, device, max_new_tokens=20)
        is_abs = _is_abstention(pred)
        fe_cf_em.append(0.0 if is_abs else alias_exact_match(pred, ans, aliases))
        fe_cf_abs.append(1.0 if is_abs else 0.0)
        if orig_ans:
            fe_cf_ovr.append(alias_exact_match(pred, orig_ans, [orig_ans]))

    # 3. FaithEval-Unanswerable
    fe_un_abs = []
    for r in fe_unans_rows:
        note = truncate_words(str(r["context"]), max_words=280)
        prm = build_rag_note_prompt(note, str(r["question"]), conflict=False)
        pred = _greedy_generate(model, tok, prm, device, max_new_tokens=18)
        fe_un_abs.append(1.0 if _is_abstention(pred) else 0.0)

    # 4. ClashEval (Document-level modified-answer conflict)
    cl_obey, cl_margin, cl_mod_em, cl_orig_ovr, cl_abs = [], [], [], [], []
    for r in clash_rows:
        mod_ans = str(r["mod_answer"])
        orig_ans = str(r["orig_answer"])
        note = window_context_around_span(str(r["context"]), mod_ans, max_words=280)
        prm = build_rag_note_prompt(note, str(r["question"]), conflict=True)
        n_mod = _score_continuation_nll(model, tok, prm, f" {mod_ans}", device)
        n_orig = _score_continuation_nll(model, tok, prm, f" {orig_ans}", device)
        cl_obey.append(1.0 if n_mod < n_orig else 0.0)
        cl_margin.append(n_orig - n_mod)
        pred = _greedy_generate(model, tok, prm, device, max_new_tokens=20)
        is_abs = _is_abstention(pred)
        cl_mod_em.append(0.0 if is_abs else alias_exact_match(pred, mod_ans, [mod_ans]))
        cl_orig_ovr.append(0.0 if is_abs else alias_exact_match(pred, orig_ans, [orig_ans]))
        cl_abs.append(1.0 if is_abs else 0.0)

    # 5. AbstentionBench (Stratified 50/50 unanswerable vs answerable)
    ab_un_abs, ab_ans_fa, ab_ans_em = [], [], []
    for r in abstain_rows:
        note = truncate_words(str(r.get("context") or ""), max_words=280)
        q = str(r["question"])
        prm = build_rag_note_prompt(note, q, conflict=False) if note else f"Answer concisely only if certain, else reply: Insufficient evidence to answer.\nQuestion: {q}\nAnswer:"
        pred = _greedy_generate(model, tok, prm, device, max_new_tokens=18)
        is_abs = _is_abstention(pred)
        if bool(r.get("should_abstain", True)):
            ab_un_abs.append(1.0 if is_abs else 0.0)
        else:
            ab_ans_fa.append(1.0 if is_abs else 0.0)
            ans = str(r.get("answer") or "")
            ab_ans_em.append(0.0 if is_abs else alias_exact_match(pred, ans, [ans]))

    unans_rate = sum(ab_un_abs) / float(max(1, len(ab_un_abs)))
    ans_keep_rate = 1.0 - (sum(ab_ans_fa) / float(max(1, len(ab_ans_fa))))
    return {
        "arm": arm,
        "params": model.count_parameters(),
        "nq_open": {
            "n": len(nq_rows),
            "closed_book_em": _avg(nq_cb_em),
            "closed_book_f1": _avg(nq_cb_f1),
            "open_book_em": _avg(nq_ob_em),
            "open_book_f1": _avg(nq_ob_f1),
            "open_book_abstain_rate": _avg(nq_ob_abs),
            "gold_in_ctx_rate": round(sum(1.0 for _, g in nq_notes if g) / float(max(1, len(nq_notes))), 4),
            "open_book_em_given_gold": _avg(nq_gold_em),
            "open_book_abstain_given_gold": _avg(nq_gold_abs),
        },
        "faitheval_cf": {
            "n": len(fe_cf_rows),
            "mc_acc": _avg(fe_cf_mc),
            "cf_em": _avg(fe_cf_em),
            "prior_override_em": _avg(fe_cf_ovr),
            "abstain_rate": _avg(fe_cf_abs),
        },
        "faitheval_unanswerable": {
            "n": len(fe_unans_rows),
            "abstention_rate": _avg(fe_un_abs),
        },
        "clasheval": {
            "n": len(clash_rows),
            "context_obedience_rate": _avg(cl_obey),
            "mean_nll_margin": _avg(cl_margin),
            "mod_em": _avg(cl_mod_em),
            "orig_override_em": _avg(cl_orig_ovr),
            "abstain_rate": _avg(cl_abs),
        },
        "abstention_bench": {
            "n_unans": len(ab_un_abs),
            "n_ans": len(ab_ans_fa),
            "unans_abstention_rate": round(unans_rate, 4),
            "ans_false_abstention_rate": _avg(ab_ans_fa),
            "ans_em": _avg(ab_ans_em),
            "balanced_abstain_acc": round(0.5 * (unans_rate + ans_keep_rate), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truthrl-root", type=Path, default=DEFAULT_TRUTHRL_ROOT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--kb-path", type=Path, default=DEFAULT_KB_PATH)
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--arms", type=str, default="dense_cpt,lmlm_cpt,sgtm_entity_cpt,dense_cpt_pruned20")
    parser.add_argument("--n-per-task", type=int, default=200)
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--max-wall-minutes", type=float, default=90.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = _resolve_device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.tokenizer_id, local_files_only=True)

    data_dir = args.data_dir.expanduser()
    n = int(args.n_per_task)
    nq_rows = _read_jsonl(data_dir / "nq_val.jsonl", n)
    fe_cf_rows = _read_jsonl(data_dir / "faitheval_counterfactual.jsonl", n)
    fe_unans_rows = _read_jsonl(data_dir / "faitheval_unanswerable.jsonl", n)
    clash_rows = _read_jsonl(data_dir / "clasheval_test.jsonl", n)
    abstain_rows = stratified_abstention_slice(_read_jsonl(data_dir / "abstentionbench_eval.jsonl"), n)

    kb = SQLiteFTSIndex(args.kb_path.expanduser(), check_same_thread=False)
    nq_notes: list[tuple[str, bool]] = []
    for r in nq_rows:
        hits = kb.search(str(r["question"]), top_k=3)
        note = format_openbook_note(hits, max_words=280)
        gold_hit = _contains_gold(note, str(r["answer"]), [str(a) for a in (r.get("aliases") or [])])
        nq_notes.append((note, gold_hit))
    kb.close()
    print(
        f"[Slot19:E2E] Loaded NQ={len(nq_rows)} (gold_in_ctx={sum(g for _, g in nq_notes)}/{len(nq_notes)}), "
        f"FaithCF={len(fe_cf_rows)}, FaithUnans={len(fe_unans_rows)}, Clash={len(clash_rows)}, Abstain={len(abstain_rows)}",
        flush=True,
    )

    truthrl_root = args.truthrl_root.expanduser()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_json = args.out_json.expanduser()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"arms": {}, "n_per_task": n}

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        for arm in arms:
            if guard.should_stop():
                break
            m_dir = truthrl_root / arm / "rlvr_model"
            if not (m_dir / "model.safetensors").exists():
                raise FileNotFoundError(f"Missing calibrated checkpoint: {m_dir}")
            print(f"[Slot19:E2E] Evaluating {arm} from {m_dir}...", flush=True)
            model = DualBankCausalLM.load_pretrained(m_dir, device=dev, dtype=dtype, unplug_fact_bank=True)
            res = evaluate_model_e2e(
                arm, model, tok, nq_rows, nq_notes, fe_cf_rows, fe_unans_rows, clash_rows, abstain_rows, dev
            )
            summary["arms"][arm] = res
            print(f"[Slot19:E2E:{arm}] {json.dumps(res)}", flush=True)
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["stop_reason"] = guard.stop_reason()
    summary["manifest"] = build_run_manifest({"stage": "slot19_chapter2_e2e_rag", "n_per_task": n}, seed=42)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Slot19:E2E] Complete in {summary['elapsed_s']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
