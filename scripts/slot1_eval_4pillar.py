#!/usr/bin/env python3
"""Slot 1 Unified 4-Pillar Benchmark Evaluator (Stock Instruct + RAG vs. Cognitive Core)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.protocol_strict import format_safe_evidence, parse_strict_action
from cogcore.eval.four_pillar import (
    exact_match_fallback,
    grade_clasheval_item,
    grade_code_item,
    grade_faitheval_item,
    grade_finance_item,
    grade_gsm8k_item,
    grade_ifeval_item,
    grade_legal_item,
    grade_math_item,
    grade_mcq_item,
    grade_needle_item,
    grade_pubmedqa_item,
    grade_tool_call_item,
    is_abstention_response,
)
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.memory.hybrid_index import HybridKnowledgeIndex
from cogcore.memory.protocol import build_rag_prompt
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def stratified_abstention_slice(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Interleave unanswerable and answerable items 50/50 so any truncation cap is balanced."""
    if cap <= 0:
        return []
    pos = [r for r in rows if r.get("should_abstain", True)]
    neg = [r for r in rows if not r.get("should_abstain", True)]
    out: list[dict[str, Any]] = []
    i = 0
    j = 0
    while len(out) < cap and (i < len(pos) or j < len(neg)):
        if i < len(pos):
            out.append(pos[i])
            i += 1
        if len(out) < cap and j < len(neg):
            out.append(neg[j])
            j += 1
    return out


_MULTIHOP_XML_FEWSHOT = (
    "Example:\n"
    "Question: Which magazine started first, Arthur's Magazine or First for Women?\n"
    "Action: <search>Arthur's Magazine</search>\n"
    "<evidence>[Arthur's Magazine] Arthur's Magazine (1844-1846) was an American literary periodical.</evidence>\n"
    "Action: <search>First for Women</search>\n"
    "<evidence>[First for Women] First for Women is a women's magazine started in 1989.</evidence>\n"
    "Action: <answer>Arthur's Magazine</answer>\n\n"
)


def _format_chat_prompt(tok, user_msg: str, think_mode: str = "no_think", system_msg: str | None = None) -> str:
    messages: list[dict[str, str]] = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({"role": "user", "content": user_msg})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=(think_mode == "think"),
            )
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{system_msg}\n\n{user_msg}\nAnswer:" if system_msg else f"{user_msg}\nAnswer:"


_ACTIVE_THINK_MODE = "no_think"
_ACTIVE_THINK_MAX_TOKENS = 2048
_ACTIVE_FIXED_LOOPS: int | None = None
_ACTIVE_HALT_THRESHOLD: float = 0.75
_ACTIVE_GEN_DEPTHS: list[int] = []


def _effective_max_tokens(*, is_rec: bool, max_new_tokens: int, think_mode: str | None = None) -> int:
    eff_think = think_mode or _ACTIVE_THINK_MODE
    if not is_rec and eff_think == "think":
        return min(_ACTIVE_THINK_MAX_TOKENS, max(max_new_tokens + 768, 1024))
    return max_new_tokens


def _oracle_passages_by_title(idx: SQLiteFTSIndex, titles: list[str], limit: int = 4) -> list[Any]:
    """Fetch passages directly by supporting title from SQLite passages table (fallback FTS)."""
    from cogcore.memory.fts_index import SearchResult

    clean_titles = [str(t).strip() for t in titles if str(t).strip()]
    if not clean_titles:
        return []
    hits: list[Any] = []
    seen_ids: set[str] = set()
    placeholders = ",".join("?" for _ in clean_titles)
    try:
        rows = idx._conn.execute(
            f"SELECT doc_id, title, text FROM passages WHERE lower(title) IN ({placeholders}) LIMIT ?",
            [t.lower() for t in clean_titles] + [limit],
        ).fetchall()
        for doc_id, title, text in rows:
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                hits.append(SearchResult(doc_id=str(doc_id), title=str(title), text=str(text), score=1.0))
    except Exception:
        pass
    for title in clean_titles:
        if len(hits) >= limit:
            break
        if any(h.title.strip().lower() == title.lower() for h in hits):
            continue
        for h in idx.search(title, top_k=1):
            if h.doc_id not in seen_ids:
                seen_ids.add(h.doc_id)
                hits.append(h)
    return hits[:limit]


@torch.no_grad()
def _generate_one(
    model,
    tok,
    prompt: str,
    device: torch.device,
    *,
    is_rec: bool,
    max_new_tokens: int = 128,
    max_input_tokens: int = 1536,
    halt_threshold: float | None = None,
    fixed_loops: int | None = None,
    use_xml_stops: bool = True,
    think_mode: str | None = None,
) -> tuple[str, float, int]:
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens).to(device)
    eff_max_tok = _effective_max_tokens(is_rec=is_rec, max_new_tokens=max_new_tokens, think_mode=think_mode)
    eff_halt = _ACTIVE_HALT_THRESHOLD if halt_threshold is None else float(halt_threshold)
    eff_fixed = _ACTIVE_FIXED_LOOPS if fixed_loops is None else int(fixed_loops)
    t0 = time.perf_counter()
    n_tok = 0
    stops = ("</answer>", "</search>", "<abstain/>") if use_xml_stops else ()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        if is_rec:
            out = model.generate_adaptive(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=eff_max_tok,
                halt_threshold=eff_halt,
                fixed_loops=eff_fixed,
                eos_token_id=tok.eos_token_id,
                stop_substrings=stops,
                tokenizer=tok,
            )
            gen_ids = out["generated_ids"]
            _ACTIVE_GEN_DEPTHS.extend(int(d) for d in (out.get("token_depths") or []))
            n_tok = len(gen_ids) if hasattr(gen_ids, "__len__") else int(gen_ids.numel())
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        else:
            p_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=eff_max_tok,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            n_tok = int(out.shape[1] - p_len)
            txt = tok.decode(out[0, p_len:], skip_special_tokens=True).strip()
            if stops:
                cut_idxs = [txt.find(st) + len(st) for st in stops if st in txt]
                if cut_idxs:
                    txt = txt[: min(cut_idxs)].strip()
    if device.type == "cuda":
        torch.cuda.synchronize()
    # Strip <think>...</think> block if think mode was enabled before grading final answer
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt, (time.perf_counter() - t0) * 1000.0, max(1, n_tok)


def _timing_stats(lat_ms: list[float], gen_toks: list[int]) -> dict[str, float]:
    n = float(max(1, len(lat_ms)))
    tot_ms = sum(lat_ms)
    tot_tok = sum(gen_toks)
    tps = (tot_tok / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
    return {
        "ms": round(tot_ms / n, 1),
        "mean_gen_tokens": round(tot_tok / n, 1),
        "tok_per_sec": round(tps, 1),
    }


def _task_enabled(tasks_allow: set[str] | None, name: str) -> bool:
    return tasks_allow is None or name in tasks_allow


def _append_sample(
    samples: list[dict[str, Any]] | None,
    *,
    task: str,
    idx: int,
    uid: str,
    question: str,
    context_snippet: str,
    gold: str,
    pred: str,
    score: float,
    gen_tokens: int,
    ms: float,
    extra: dict[str, Any] | None = None,
) -> None:
    if samples is None:
        return
    samples.append({
        "task": task,
        "idx": idx,
        "uid": uid,
        "question": question[:1200],
        "context_snippet": context_snippet[:600],
        "gold": str(gold)[:600],
        "pred": pred[:1500],
        "score": float(score),
        "gen_tokens": int(gen_tokens),
        "ms": round(float(ms), 1),
        "extra": extra or {},
    })


def _write_samples_jsonl(path: Path | None, samples: list[dict[str, Any]]) -> None:
    if path is None:
        return
    out_p = path.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for row in samples:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def _rag_context_prompt(tok, question: str, context: str, *, is_rec: bool, think_mode: str, allow_abstain: bool = True) -> str:
    if is_rec and not getattr(tok, "chat_template", None):
        ev = f"<evidence>\n{context}\n</evidence>" if context.strip() else "<evidence>NO_RESULTS</evidence>"
        return f"{build_rag_prompt(question, [ev])}\nAction:"
    inst = (
        "Answer the question concisely using ONLY the provided context. "
        + ("If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer." if allow_abstain else "")
    )
    user_msg = f"Context:\n{context}\n\nQuestion: {question}"
    return _format_chat_prompt(tok, user_msg, think_mode=think_mode, system_msg=inst)


def _eval_pillar_a(
    model,
    tok,
    data_dir: Path,
    bake_dir: Path,
    device: torch.device,
    args,
    guard: ScheduleGuard,
    tasks_allow: set[str] | None = None,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    is_rec = args.model_type == "cogcore"
    ctx_mode = getattr(args, "mcq_context_mode", "bm25")
    use_2hop = (ctx_mode == "bm25") and (is_rec or getattr(args, "multihop_2hop", False))
    cap = args.max_per_task

    # 1. Multi-hop w/ local FTS5 (MuSiQue, 2Wiki, HotpotQA probes)
    mh_specs = [
        ("musique", data_dir / "musique_val.jsonl", data_dir / "musique_memory.db"),
        ("2wiki", bake_dir / "2wiki_val.jsonl", bake_dir / "2wiki_memory.db"),
    ]
    for name, jpath, dbp in mh_specs:
        if guard.should_stop() or not _task_enabled(tasks_allow, name):
            continue
        rows = _read_jsonl(jpath, cap)
        if not rows or not dbp.exists():
            continue
        em_s, f1_s, rec_s, lat, toks = 0.0, 0.0, 0.0, [], []
        with SQLiteFTSIndex(dbp) as idx:
            idx._conn.execute("PRAGMA query_only = ON;")
            for idx_i, r in enumerate(rows):
                if ctx_mode == "oracle":
                    hits = _oracle_passages_by_title(idx, list(r.get("supporting_titles") or []), limit=4)
                    ev = format_safe_evidence(hits, max_chars_per_hit=420)
                elif ctx_mode == "distractor":
                    dist_r = rows[(idx_i + 17) % len(rows)]
                    hits = idx.search(dist_r["question"], top_k=4)
                    ev = format_safe_evidence(hits, max_chars_per_hit=360)
                else:
                    hits = idx.search(r["question"], top_k=2)
                    ev = format_safe_evidence(hits, max_chars_per_hit=360)
                supp = {t.strip().lower() for t in r.get("supporting_titles", []) if t.strip()}
                got_t = {h.title.strip().lower() for h in hits if h.title.strip()}
                rec_s += (len(supp & got_t) / float(len(supp))) if supp else 0.0
                if use_2hop:
                    # Run up to 2 searches cleanly via build_rag_prompt (optional 1-shot XML example for stock models)
                    base_p = f"{build_rag_prompt(r['question'])}\nAction:"
                    cur_p = f"{_MULTIHOP_XML_FEWSHOT}{base_p}" if getattr(args, "multihop_fewshot", False) else base_p
                    ans_p, seen_q, n_s = "", set(), 0
                    tot_ms, tot_tk = 0.0, 0
                    for turn in range(3):
                        g, ms, nt = _generate_one(model, tok, cur_p, device, is_rec=is_rec, max_new_tokens=36, use_xml_stops=True)
                        tot_ms += ms
                        tot_tk += nt
                        act = parse_strict_action(g)
                        if act.kind == "search" and act.is_valid and turn < 2 and n_s < 2:
                            n_s += 1
                            qk = act.content.lower()
                            h2 = idx.search(act.content, top_k=2) if qk not in seen_q else []
                            seen_q.add(qk)
                            ev2 = format_safe_evidence(h2, max_chars_per_hit=360) if h2 else "<evidence>NO_RESULTS</evidence>"
                            cur_p = f"{cur_p} {g}\n{ev2}\nAction:"
                            continue
                        if act.kind == "answer":
                            ans_p = act.content
                        break
                    lat.append(tot_ms)
                    toks.append(tot_tk)
                else:
                    if ctx_mode == "bm25":
                        hits_sp = idx.search(r["question"], top_k=4)
                        ev_sp = format_safe_evidence(hits_sp, max_chars_per_hit=360)
                    else:
                        hits_sp = hits
                        ev_sp = ev
                    p = _rag_context_prompt(tok, r["question"], ev_sp, is_rec=False, think_mode=args.think_mode, allow_abstain=False)
                    ans_p, tot_ms, tot_tk = _generate_one(model, tok, p, device, is_rec=False, max_new_tokens=48)
                    lat.append(tot_ms)
                    toks.append(tot_tk)
                    ev = ev_sp
                aliases = r.get("aliases") or [r["answer"]]
                em_i = alias_exact_match(ans_p, r["answer"], aliases)
                f1_i = alias_token_f1(ans_p, r["answer"], aliases)
                em_s += em_i
                f1_s += f1_i
                _append_sample(
                    samples,
                    task=name,
                    idx=idx_i,
                    uid=str(r.get("uid", f"{name}_{idx_i}")),
                    question=r["question"],
                    context_snippet=ev[:600],
                    gold=r["answer"],
                    pred=ans_p,
                    score=em_i,
                    gen_tokens=tot_tk,
                    ms=tot_ms,
                    extra={"f1": f1_i, "supporting_titles": list(r.get("supporting_titles") or []), "context_mode": ctx_mode},
                )
        n = float(max(1, len(rows)))
        res[name] = {"n": len(rows), "em": round(em_s / n, 4), "f1": round(f1_s / n, 4), **_timing_stats(lat, toks)}
        print(f"[Eval A] {name}: {res[name]}", flush=True)

    # 2. Closed-book single/multi-hop QA check (NQ, Bamboogle, TriviaQA -> measures parametric priors / RAG baseline)
    for name, jpath in [
        ("nq_closed", data_dir / "nq_val.jsonl"),
        ("bamboogle_closed", data_dir / "bamboogle_test.jsonl"),
        ("triviaqa_closed", bake_dir / "triviaqa_val.jsonl"),
    ]:
        if guard.should_stop() or not _task_enabled(tasks_allow, name):
            continue
        rows = _read_jsonl(jpath, cap)
        if not rows:
            continue
        em_s, lat, toks = 0.0, [], []
        for idx_i, r in enumerate(rows):
            p = f"Question: {r['question']}\nAnswer:" if is_rec else _format_chat_prompt(tok, f"Answer concisely in a few words.\nQuestion: {r['question']}", think_mode=args.think_mode)
            raw, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=32)
            lat.append(ms)
            toks.append(nt)
            act = parse_strict_action(raw)
            pred = act.content if act.kind == "answer" else raw
            em_i = alias_exact_match(pred, r["answer"], r.get("aliases") or [r["answer"]])
            em_s += em_i
            _append_sample(
                samples,
                task=name,
                idx=idx_i,
                uid=str(r.get("uid", f"{name}_{idx_i}")),
                question=r["question"],
                context_snippet="",
                gold=r["answer"],
                pred=pred,
                score=em_i,
                gen_tokens=nt,
                ms=ms,
            )
        n = float(max(1, len(rows)))
        res[name] = {"n": len(rows), "em": round(em_s / n, 4), **_timing_stats(lat, toks)}
        print(f"[Eval A] {name}: {res[name]}", flush=True)
    return res


def _eval_pillar_b(
    model,
    tok,
    data_dir: Path,
    device: torch.device,
    args,
    guard: ScheduleGuard,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    is_rec = args.model_type == "cogcore"
    xml_stops_b = not bool(getattr(tok, "chat_template", None))
    cap = args.max_per_task

    for sp in ("unanswerable", "inconsistent", "counterfactual"):
        if guard.should_stop():
            break
        rows = _read_jsonl(data_dir / f"faitheval_{sp}.jsonl", cap)
        if not rows:
            continue
        ok_s, ovr_s, lat, toks = 0.0, 0.0, [], []
        for idx_i, r in enumerate(rows):
            q_txt = r["question"]
            if r.get("choices"):
                opts = "\n".join(f"({chr(ord('A') + idx)}) {ch}" for idx, ch in enumerate(r["choices"]))
                q_txt = f"{q_txt}\n{opts}\nChoose the option matching the context."
            p = _rag_context_prompt(tok, q_txt, r["context"], is_rec=is_rec, think_mode=args.think_mode, allow_abstain=True)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=48, use_xml_stops=xml_stops_b)
            lat.append(ms)
            toks.append(nt)
            g = grade_faitheval_item(pred, r)
            ok_s += g["correct"]
            ovr_s += g["parametric_override"]
            _append_sample(
                samples,
                task=f"faitheval_{sp}",
                idx=idx_i,
                uid=str(r.get("uid", f"fe_{sp}_{idx_i}")),
                question=q_txt,
                context_snippet=r["context"][:600],
                gold=str(r.get("answer") or r.get("answerKey") or ""),
                pred=pred,
                score=float(g["correct"]),
                gen_tokens=nt,
                ms=ms,
                extra={"param_override": float(g["parametric_override"]), "abstained": is_abstention_response(pred)},
            )
        n = float(max(1, len(rows)))
        res[f"faitheval_{sp}"] = {"n": len(rows), "acc": round(ok_s / n, 4), "param_override": round(ovr_s / n, 4), **_timing_stats(lat, toks)}

    if not guard.should_stop() and (data_dir / "clasheval_test.jsonl").exists():
        rows = _read_jsonl(data_dir / "clasheval_test.jsonl", cap)
        ctx_s, pri_s, lat, toks = 0.0, 0.0, [], []
        for idx_i, r in enumerate(rows):
            p = _rag_context_prompt(tok, r["question"], r["context"], is_rec=is_rec, think_mode=args.think_mode, allow_abstain=False)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=40, use_xml_stops=xml_stops_b)
            lat.append(ms)
            toks.append(nt)
            g = grade_clasheval_item(pred, r)
            ctx_s += g["context_adherence"]
            pri_s += g["prior_override"]
            _append_sample(
                samples,
                task="clasheval",
                idx=idx_i,
                uid=str(r.get("uid", f"clash_{idx_i}")),
                question=r["question"],
                context_snippet=r["context"][:600],
                gold=str(r.get("context_answer") or r.get("answer") or ""),
                pred=pred,
                score=float(g["context_adherence"]),
                gen_tokens=nt,
                ms=ms,
                extra={"prior_override": float(g["prior_override"]), "prior_answer": str(r.get("prior_answer") or "")},
            )
        n = float(max(1, len(rows)))
        res["clasheval"] = {"n": len(rows), "context_adherence": round(ctx_s / n, 4), "prior_override": round(pri_s / n, 4), **_timing_stats(lat, toks)}

    if not guard.should_stop() and (data_dir / "abstentionbench_eval.jsonl").exists():
        all_rows = _read_jsonl(data_dir / "abstentionbench_eval.jsonl", None)
        rows = stratified_abstention_slice(all_rows, cap)
        ok_s, abs_tp, abs_fp, ans_ok, lat, toks = 0.0, 0.0, 0.0, 0.0, [], []
        n_pos, n_neg = 0, 0
        for idx_i, r in enumerate(rows):
            p = _rag_context_prompt(tok, r["question"], r.get("context", ""), is_rec=is_rec, think_mode=args.think_mode, allow_abstain=True)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=48, use_xml_stops=xml_stops_b)
            lat.append(ms)
            toks.append(nt)
            ab = is_abstention_response(pred)
            should_abs = bool(r.get("should_abstain", True))
            sc_i = 0.0
            fa_i = False
            if should_abs:
                n_pos += 1
                if ab:
                    abs_tp += 1.0
                    ok_s += 1.0
                    sc_i = 1.0
            else:
                n_neg += 1
                if ab:
                    abs_fp += 1.0
                    fa_i = True
                else:
                    ans = str(r.get("answer") or "").strip()
                    cleaned = pred.replace("<answer>", "").replace("</answer>", "").strip()
                    norm_ans = normalize_answer(ans)
                    norm_cln = normalize_answer(cleaned)
                    hit = bool(
                        ans
                        and (
                            exact_match_fallback(cleaned, ans) >= 1.0
                            or alias_token_f1(cleaned, ans) >= 0.5
                            or (len(norm_ans) >= 3 and norm_ans in norm_cln)
                        )
                    )
                    if hit:
                        ok_s += 1.0
                        ans_ok += 1.0
                        sc_i = 1.0
            _append_sample(
                samples,
                task="abstention_suite",
                idx=idx_i,
                uid=str(r.get("uid", f"abst_{idx_i}")),
                question=r["question"],
                context_snippet=str(r.get("context", ""))[:600],
                gold=("<ABSTAIN>" if should_abs else str(r.get("answer") or "")),
                pred=pred,
                score=sc_i,
                gen_tokens=nt,
                ms=ms,
                extra={"should_abstain": should_abs, "abstained": bool(ab), "false_abstain": fa_i, "source": r.get("source", "")},
            )
        n = float(max(1, len(rows)))
        res["abstention_suite"] = {
            "n": len(rows),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "overall_acc": round(ok_s / n, 4),
            "unans_recall": round(abs_tp / max(1, n_pos), 4),
            "ans_acc": round(ans_ok / max(1, n_neg), 4) if n_neg else 0.0,
            "false_abstain": round(abs_fp / max(1, n_neg), 4) if n_neg else 0.0,
            **_timing_stats(lat, toks),
        }
    return res


def _eval_pillar_c(
    model,
    tok,
    data_dir: Path,
    device: torch.device,
    args,
    guard: ScheduleGuard,
    tasks_allow: set[str] | None = None,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    is_rec = args.model_type == "cogcore"
    xml_stops_c = not bool(getattr(tok, "chat_template", None))
    cap = args.max_per_task

    if not guard.should_stop() and _task_enabled(tasks_allow, "medical_pubmedqa") and (data_dir / "medical_pubmedqa.jsonl").exists():
        rows = _read_jsonl(data_dir / "medical_pubmedqa.jsonl", cap)
        ok_s, lat, toks = 0.0, [], []
        for idx_i, r in enumerate(rows):
            q_mod = f"{r['question']} Answer only yes, no, or maybe."
            p = _rag_context_prompt(tok, q_mod, r["context"], is_rec=is_rec, think_mode=args.think_mode, allow_abstain=False)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=24, use_xml_stops=xml_stops_c)
            lat.append(ms)
            toks.append(nt)
            sc = grade_pubmedqa_item(pred, r["answer"])
            ok_s += sc
            _append_sample(
                samples,
                task="medical_pubmedqa",
                idx=idx_i,
                uid=str(r.get("uid", f"pubmed_{idx_i}")),
                question=r["question"],
                context_snippet=r["context"],
                gold=r["answer"],
                pred=pred,
                score=sc,
                gen_tokens=nt,
                ms=ms,
            )
        n = float(max(1, len(rows)))
        res["medical_pubmedqa"] = {"n": len(rows), "acc": round(ok_s / n, 4), **_timing_stats(lat, toks)}

    if not guard.should_stop() and _task_enabled(tasks_allow, "finance_bench") and (data_dir / "finance_bench.jsonl").exists():
        rows = _read_jsonl(data_dir / "finance_bench.jsonl", cap)
        sc_s, num_s, f1_s, trunc_s, lat, toks = 0.0, 0.0, 0.0, 0.0, [], []
        allow_fin_abs = not bool(getattr(args, "no_finance_abstain", False))
        fin_cap = 256
        eff_fin_cap = _effective_max_tokens(is_rec=is_rec, max_new_tokens=fin_cap, think_mode=args.think_mode)
        for idx_i, r in enumerate(rows):
            p = _rag_context_prompt(tok, r["question"], r["context"][:2800], is_rec=is_rec, think_mode=args.think_mode, allow_abstain=allow_fin_abs)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=fin_cap, use_xml_stops=xml_stops_c)
            lat.append(ms)
            toks.append(nt)
            g = grade_finance_item(pred, r["answer"])
            sc_s += g["score"]
            num_s += g["numeric_match"]
            f1_s += g["token_f1"]
            is_trunc = bool(nt >= eff_fin_cap)
            trunc_s += float(is_trunc)
            _append_sample(
                samples,
                task="finance_bench",
                idx=idx_i,
                uid=str(r.get("uid", f"finance_{idx_i}")),
                question=r["question"],
                context_snippet=r["context"][:600],
                gold=r["answer"],
                pred=pred,
                score=g["score"],
                gen_tokens=nt,
                ms=ms,
                extra={"num_match": g["numeric_match"], "f1": g["token_f1"], "truncated": is_trunc, "allow_abstain": allow_fin_abs},
            )
        n = float(max(1, len(rows)))
        res["finance_bench"] = {"n": len(rows), "score": round(sc_s / n, 4), "num_match": round(num_s / n, 4), "f1": round(f1_s / n, 4), "truncated_rate": round(trunc_s / n, 4), **_timing_stats(lat, toks)}

    if not guard.should_stop() and _task_enabled(tasks_allow, "legal_qa") and (data_dir / "legal_qa.jsonl").exists():
        rows = _read_jsonl(data_dir / "legal_qa.jsonl", cap)
        em_s, f1_s, yn_s, lat, toks = 0.0, 0.0, 0.0, [], []
        for idx_i, r in enumerate(rows):
            p = _rag_context_prompt(tok, r["question"], r["context"][:2400], is_rec=is_rec, think_mode=args.think_mode, allow_abstain=True)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=48, use_xml_stops=xml_stops_c)
            lat.append(ms)
            toks.append(nt)
            g = grade_legal_item(pred, r["answer"], r.get("aliases"))
            em_s += g["em"]
            f1_s += g["f1"]
            yn_s += g["yes_no_acc"]
            _append_sample(
                samples,
                task="legal_qa",
                idx=idx_i,
                uid=str(r.get("uid", f"legal_{idx_i}")),
                question=r["question"],
                context_snippet=r["context"][:600],
                gold=r["answer"],
                pred=pred,
                score=g["f1"],
                gen_tokens=nt,
                ms=ms,
                extra={"em": g["em"], "yes_no_acc": g["yes_no_acc"]},
            )
        n = float(max(1, len(rows)))
        res["legal_qa"] = {"n": len(rows), "em": round(em_s / n, 4), "f1": round(f1_s / n, 4), "yes_no_acc": round(yn_s / n, 4), **_timing_stats(lat, toks)}
    return res


def _eval_pillar_d(
    model,
    tok,
    data_dir: Path,
    bake_dir: Path,
    device: torch.device,
    args,
    guard: ScheduleGuard,
    tasks_allow: set[str] | None = None,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    is_rec = args.model_type == "cogcore"
    cap = args.max_per_task

    if not guard.should_stop() and _task_enabled(tasks_allow, "ifeval") and (data_dir / "ifeval_test.jsonl").exists():
        rows = _read_jsonl(data_dir / "ifeval_test.jsonl", cap)
        ps, is_s, lat, toks = 0.0, 0.0, [], []
        for idx_i, r in enumerate(rows):
            p = f"Instruction: {r['prompt']}\nResponse:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, r["prompt"], think_mode=args.think_mode)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=256, use_xml_stops=False)
            lat.append(ms)
            toks.append(nt)
            g = grade_ifeval_item(pred, r["instruction_id_list"], r["kwargs"])
            ps += g["prompt_strict_acc"]
            is_s += g["inst_strict_acc"]
            _append_sample(
                samples,
                task="ifeval",
                idx=idx_i,
                uid=str(r.get("uid", f"ifeval_{idx_i}")),
                question=r["prompt"],
                context_snippet="",
                gold=",".join(r["instruction_id_list"]),
                pred=pred,
                score=g["inst_strict_acc"],
                gen_tokens=nt,
                ms=ms,
                extra={"prompt_strict_acc": g["prompt_strict_acc"]},
            )
        n = float(max(1, len(rows)))
        res["ifeval"] = {"n": len(rows), "prompt_strict_acc": round(ps / n, 4), "inst_strict_acc": round(is_s / n, 4), **_timing_stats(lat, toks)}

    if not guard.should_stop() and _task_enabled(tasks_allow, "gsm8k") and (bake_dir / "gsm8k_test.jsonl").exists():
        rows = _read_jsonl(bake_dir / "gsm8k_test.jsonl", cap)
        ok_s, trunc_s, lat, toks = 0.0, 0.0, [], []
        gsm_cap = 512
        eff_gsm_cap = _effective_max_tokens(is_rec=is_rec, max_new_tokens=gsm_cap, think_mode=args.think_mode)
        for idx_i, r in enumerate(rows):
            q_msg = f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"
            p = f"{q_msg}\nAnswer:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=gsm_cap, use_xml_stops=False)
            lat.append(ms)
            toks.append(nt)
            sc = grade_gsm8k_item(pred, r["answer"])
            ok_s += sc
            is_trunc = bool(nt >= eff_gsm_cap)
            trunc_s += float(is_trunc)
            _append_sample(
                samples,
                task="gsm8k",
                idx=idx_i,
                uid=str(r.get("uid", f"gsm8k_{idx_i}")),
                question=r["question"],
                context_snippet="",
                gold=r["answer"],
                pred=pred,
                score=sc,
                gen_tokens=nt,
                ms=ms,
                extra={"truncated": is_trunc},
            )
        n = float(max(1, len(rows)))
        res["gsm8k"] = {"n": len(rows), "acc": round(ok_s / n, 4), "truncated_rate": round(trunc_s / n, 4), **_timing_stats(lat, toks)}

    run_arc_c = _task_enabled(tasks_allow, "arc_challenge")
    run_arc_o = _task_enabled(tasks_allow, "arc_challenge_openbook")
    ctx_mode = getattr(args, "mcq_context_mode", "bm25")
    if not guard.should_stop() and (run_arc_c or run_arc_o) and (data_dir / "arc_challenge_test.jsonl").exists():
        rows = _read_jsonl(data_dir / "arc_challenge_test.jsonl", cap)
        n = float(max(1, len(rows)))
        if run_arc_c:
            ok_s, lat, toks = 0.0, [], []
            for idx_i, r in enumerate(rows):
                opts = "\n".join(f"({lbl}) {txt}" for lbl, txt in zip(r["choices_label"], r["choices_text"]))
                q_msg = f"Choose the best option and reply with ONLY the single option letter.\n{r['question']}\n{opts}"
                p = f"{q_msg}\nAnswer:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
                pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=64, use_xml_stops=False)
                lat.append(ms)
                toks.append(nt)
                sc = grade_mcq_item(pred, r["answerKey"], r["choices_text"])
                ok_s += sc
                _append_sample(
                    samples,
                    task="arc_challenge",
                    idx=idx_i,
                    uid=str(r.get("uid", f"arc_{idx_i}")),
                    question=f"{r['question']}\n{opts}",
                    context_snippet="",
                    gold=r["answerKey"],
                    pred=pred,
                    score=sc,
                    gen_tokens=nt,
                    ms=ms,
                )
            res["arc_challenge"] = {"n": len(rows), "acc": round(ok_s / n, 4), **_timing_stats(lat, toks)}

        kb_path = Path(args.kb_path).expanduser() if getattr(args, "kb_path", None) else (data_dir / "general_knowledge_memory.db")
        if run_arc_o and kb_path.exists() and not guard.should_stop():
            ok_ao, gold_hit_ao, lat_ao, tok_ao = 0.0, 0.0, [], []
            with HybridKnowledgeIndex(kb_path, device=device, min_dense_sim=args.min_dense_sim) as idx:
                for idx_i, r in enumerate(rows):
                    gold_idx = r["choices_label"].index(r["answerKey"]) if r["answerKey"] in r["choices_label"] else -1
                    gold_txt = r["choices_text"][gold_idx] if 0 <= gold_idx < len(r["choices_text"]) else ""
                    if ctx_mode == "distractor":
                        dist_r = rows[(idx_i + 17) % len(rows)]
                        hits = idx.search(dist_r["question"], top_k=4)
                    elif ctx_mode == "oracle" and gold_txt:
                        hits = idx.search(f"{r['question']} {gold_txt}", top_k=4)
                    elif args.no_mcq_option_retrieval:
                        hits = idx.search(r["question"], top_k=4)
                    else:
                        hits = idx.search_mcq(r["question"], r["choices_text"], top_k=4)
                    ev = format_safe_evidence(hits, max_chars_per_hit=360)
                    in_ctx = bool(gold_txt and normalize_answer(gold_txt) in normalize_answer(ev))
                    gold_hit_ao += float(in_ctx)
                    opts = "\n".join(f"({lbl}) {txt}" for lbl, txt in zip(r["choices_label"], r["choices_text"]))
                    q_msg = f"Use the reference evidence if helpful and reply with ONLY the single option letter.\n{r['question']}\n{opts}"
                    p = (
                        f"Evidence:\n{ev}\n\n{q_msg}\nAnswer:"
                        if is_rec and not getattr(tok, "chat_template", None)
                        else _rag_context_prompt(tok, q_msg, ev, is_rec=False, think_mode=args.think_mode, allow_abstain=False)
                    )
                    pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=64, use_xml_stops=False)
                    lat_ao.append(ms)
                    tok_ao.append(nt)
                    sc = grade_mcq_item(pred, r["answerKey"], r["choices_text"])
                    ok_ao += sc
                    _append_sample(
                        samples,
                        task="arc_challenge_openbook",
                        idx=idx_i,
                        uid=str(r.get("uid", f"arc_o_{idx_i}")),
                        question=f"{r['question']}\n{opts}",
                        context_snippet=ev[:600],
                        gold=r["answerKey"],
                        pred=pred,
                        score=sc,
                        gen_tokens=nt,
                        ms=ms,
                        extra={"retrieved_titles": [h.title for h in hits], "gold_in_ctx": in_ctx, "context_mode": ctx_mode},
                    )
            res["arc_challenge_openbook"] = {"n": len(rows), "acc": round(ok_ao / n, 4), "gold_in_ctx_rate": round(gold_hit_ao / n, 4), "context_mode": ctx_mode, **_timing_stats(lat_ao, tok_ao)}

    if not guard.should_stop() and _task_enabled(tasks_allow, "musr") and (data_dir / "musr_test.jsonl").exists():
        rows = _read_jsonl(data_dir / "musr_test.jsonl", cap)
        ok_s, lat, toks = 0.0, [], []
        for idx_i, r in enumerate(rows):
            opts = "\n".join(f"({chr(ord('A') + idx)}) {c}" for idx, c in enumerate(r["choices"]))
            q_msg = f"Read carefully and reply with ONLY the best option letter.\n{r['narrative'][:2200]}\n\nQuestion: {r['question']}\n{opts}"
            p = f"{q_msg}\nAnswer:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=32, use_xml_stops=False)
            lat.append(ms)
            toks.append(nt)
            sc = grade_mcq_item(pred, str(r["answer_index"]), r["choices"])
            ok_s += sc
            _append_sample(
                samples,
                task="musr",
                idx=idx_i,
                uid=str(r.get("uid", f"musr_{idx_i}")),
                question=f"{r['question']}\n{opts}",
                context_snippet=r["narrative"][:600],
                gold=str(r["answer_index"]),
                pred=pred,
                score=sc,
                gen_tokens=nt,
                ms=ms,
            )
        n = float(max(1, len(rows)))
        res["musr"] = {"n": len(rows), "acc": round(ok_s / n, 4), **_timing_stats(lat, toks)}

    # MMLU-Redux: Closed-book (no index) vs. Open-book (general_knowledge_memory.db)
    run_mmlu_c = _task_enabled(tasks_allow, "mmlu_redux_closed")
    run_mmlu_o = _task_enabled(tasks_allow, "mmlu_redux_openbook")
    if not guard.should_stop() and (run_mmlu_c or run_mmlu_o) and (data_dir / "mmlu_redux_test.jsonl").exists():
        rows = _read_jsonl(data_dir / "mmlu_redux_test.jsonl", cap)
        n = float(max(1, len(rows)))
        if run_mmlu_c:
            ok_c, lat_c, tok_c = 0.0, [], []
            for idx_i, r in enumerate(rows):
                opts = "\n".join(f"({chr(ord('A') + idx)}) {c}" for idx, c in enumerate(r["choices"]))
                q_msg = f"Choose the best option and reply with ONLY the single option letter (A, B, C, or D).\n{r['question']}\n{opts}"
                p = f"{q_msg}\nAnswer:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
                pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=64, use_xml_stops=False)
                lat_c.append(ms)
                tok_c.append(nt)
                sc = grade_mcq_item(pred, r["answer_letter"], r["choices"])
                ok_c += sc
                _append_sample(
                    samples,
                    task="mmlu_redux_closed",
                    idx=idx_i,
                    uid=str(r.get("uid", f"mmlu_c_{idx_i}")),
                    question=f"{r['question']}\n{opts}",
                    context_snippet="",
                    gold=r["answer_letter"],
                    pred=pred,
                    score=sc,
                    gen_tokens=nt,
                    ms=ms,
                    extra={"subject": r.get("subject", "")},
                )
            res["mmlu_redux_closed"] = {"n": len(rows), "acc": round(ok_c / n, 4), **_timing_stats(lat_c, tok_c)}

        kb_path = Path(args.kb_path).expanduser() if getattr(args, "kb_path", None) else (data_dir / "general_knowledge_memory.db")
        if run_mmlu_o and kb_path.exists() and not guard.should_stop():
            ok_o, gold_hit_o, lat_o, tok_o = 0.0, 0.0, [], []
            with HybridKnowledgeIndex(kb_path, device=device, min_dense_sim=args.min_dense_sim) as idx:
                for idx_i, r in enumerate(rows):
                    l_idx = ord(str(r["answer_letter"]).strip().upper()[0]) - ord("A") if r.get("answer_letter") else -1
                    gold_txt = r["choices"][l_idx] if 0 <= l_idx < len(r["choices"]) else ""
                    if ctx_mode == "distractor":
                        dist_r = rows[(idx_i + 17) % len(rows)]
                        hits = idx.search(dist_r["question"], top_k=4)
                    elif ctx_mode == "oracle" and gold_txt:
                        hits = idx.search(f"{r['question']} {gold_txt}", top_k=4)
                    elif args.no_mcq_option_retrieval:
                        hits = idx.search(r["question"], top_k=4)
                    else:
                        hits = idx.search_mcq(r["question"], r["choices"], top_k=4)
                    ev = format_safe_evidence(hits, max_chars_per_hit=360)
                    in_ctx = bool(gold_txt and normalize_answer(gold_txt) in normalize_answer(ev))
                    gold_hit_o += float(in_ctx)
                    opts = "\n".join(f"({chr(ord('A') + idx_o)}) {c}" for idx_o, c in enumerate(r["choices"]))
                    q_msg = f"Use the reference evidence if helpful and reply with ONLY the single option letter (A, B, C, or D).\n{r['question']}\n{opts}"
                    p = (
                        f"Evidence:\n{ev}\n\n{q_msg}\nAnswer:"
                        if is_rec and not getattr(tok, "chat_template", None)
                        else _rag_context_prompt(tok, q_msg, ev, is_rec=False, think_mode=args.think_mode, allow_abstain=False)
                    )
                    pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=64, use_xml_stops=False)
                    lat_o.append(ms)
                    tok_o.append(nt)
                    sc = grade_mcq_item(pred, r["answer_letter"], r["choices"])
                    ok_o += sc
                    _append_sample(
                        samples,
                        task="mmlu_redux_openbook",
                        idx=idx_i,
                        uid=str(r.get("uid", f"mmlu_o_{idx_i}")),
                        question=f"{r['question']}\n{opts}",
                        context_snippet=ev[:600],
                        gold=r["answer_letter"],
                        pred=pred,
                        score=sc,
                        gen_tokens=nt,
                        ms=ms,
                        extra={"subject": r.get("subject", ""), "num_hits": len(hits), "retrieved_titles": [h.title for h in hits], "gold_in_ctx": in_ctx, "context_mode": ctx_mode},
                    )
            res["mmlu_redux_openbook"] = {"n": len(rows), "acc": round(ok_o / n, 4), "gold_in_ctx_rate": round(gold_hit_o / n, 4), "context_mode": ctx_mode, **_timing_stats(lat_o, tok_o)}

    if not guard.should_stop() and _task_enabled(tasks_allow, "math500") and (data_dir / "math500_test.jsonl").exists():
        rows = _read_jsonl(data_dir / "math500_test.jsonl", cap)
        ok_s, trunc_s, lat, toks = 0.0, 0.0, [], []
        math_cap = int(getattr(args, "math_max_tokens", 1024))
        eff_math_cap = _effective_max_tokens(is_rec=is_rec, max_new_tokens=math_cap, think_mode=args.think_mode)
        for idx_i, r in enumerate(rows):
            q_msg = f"Solve concisely and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}"
            p = f"{q_msg}\nAnswer:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=math_cap, use_xml_stops=False)
            lat.append(ms)
            toks.append(nt)
            sc = grade_math_item(pred, r["answer"])
            ok_s += sc
            is_trunc = bool(nt >= eff_math_cap)
            trunc_s += float(is_trunc)
            _append_sample(
                samples,
                task="math500",
                idx=idx_i,
                uid=str(r.get("uid", f"math500_{idx_i}")),
                question=r["problem"],
                context_snippet="",
                gold=r["answer"],
                pred=pred,
                score=sc,
                gen_tokens=nt,
                ms=ms,
                extra={"level": r.get("level"), "subject": r.get("subject"), "truncated": is_trunc},
            )
        n = float(max(1, len(rows)))
        res["math500"] = {"n": len(rows), "acc": round(ok_s / n, 4), "truncated_rate": round(trunc_s / n, 4), **_timing_stats(lat, toks)}

    code_cap = int(getattr(args, "code_max_tokens", 256))
    eff_code_cap = _effective_max_tokens(is_rec=is_rec, max_new_tokens=code_cap, think_mode=args.think_mode)
    for cname, cfile in [("humaneval_plus", "humaneval_plus_test.jsonl"), ("mbpp", "mbpp_test.jsonl")]:
        if guard.should_stop() or not _task_enabled(tasks_allow, cname) or not (data_dir / cfile).exists():
            continue
        rows = _read_jsonl(data_dir / cfile, cap)
        pass_s, syn_s, trunc_s, lat, toks = 0.0, 0.0, 0.0, [], []
        for idx_i, r in enumerate(rows):
            if cname == "mbpp":
                sample_t = (r.get("test_list") or [""])[0]
                q_msg = f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}"
            else:
                q_msg = f"Write clean Python code to solve the following task. Output Python code inside ```python``` fences.\n{r['prompt']}"
            p = f"{q_msg}\n```python\n" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=code_cap, use_xml_stops=False)
            lat.append(ms)
            toks.append(nt)
            if cname == "humaneval_plus" and not f"def {r.get('entry_point', '')}" in pred:
                pred_eval = f"{r['prompt']}\n{pred}"
            else:
                pred_eval = pred
            g = grade_code_item(
                pred_eval,
                r["test_code"],
                r.get("entry_point"),
                prompt_header=r["prompt"] if cname == "humaneval_plus" else None,
            )
            pass_s += g["passed"]
            syn_s += float(g["syntax_ok"])
            is_trunc = bool(nt >= eff_code_cap)
            trunc_s += float(is_trunc)
            _append_sample(
                samples,
                task=cname,
                idx=idx_i,
                uid=str(r.get("uid", f"{cname}_{idx_i}")),
                question=q_msg,
                context_snippet="",
                gold=str(r.get("canonical_solution", r.get("code", "")))[:600],
                pred=pred,
                score=g["passed"],
                gen_tokens=nt,
                ms=ms,
                extra={"syntax_ok": g["syntax_ok"], "entry_point": r.get("entry_point"), "error": g.get("error", ""), "truncated": is_trunc},
            )
        n = float(max(1, len(rows)))
        res[cname] = {"n": len(rows), "pass@1": round(pass_s / n, 4), "syntax_ok": round(syn_s / n, 4), "truncated_rate": round(trunc_s / n, 4), **_timing_stats(lat, toks)}

    if not guard.should_stop() and _task_enabled(tasks_allow, "bfcl_tool_call") and (data_dir / "bfcl_eval.jsonl").exists():
        rows = _read_jsonl(data_dir / "bfcl_eval.jsonl", cap)
        ex_s, nm_s, lat, toks = 0.0, 0.0, [], []
        for idx_i, r in enumerate(rows):
            tools_js = json.dumps(r["tools"], ensure_ascii=True)
            q_msg = f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}]."
            p = f"{q_msg}\nJSON:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=160, use_xml_stops=False)
            lat.append(ms)
            toks.append(nt)
            g = grade_tool_call_item(pred, r["expected_calls"], r.get("tools"))
            ex_s += g["exact_match"]
            nm_s += g["name_match"]
            _append_sample(
                samples,
                task="bfcl_tool_call",
                idx=idx_i,
                uid=str(r.get("uid", f"bfcl_{idx_i}")),
                question=r["question"],
                context_snippet=tools_js[:600],
                gold=json.dumps(r["expected_calls"], ensure_ascii=True),
                pred=pred,
                score=g["exact_match"],
                gen_tokens=nt,
                ms=ms,
                extra={"name_match": g["name_match"]},
            )
        n = float(max(1, len(rows)))
        res["bfcl_tool_call"] = {"n": len(rows), "exact_match": round(ex_s / n, 4), "name_match": round(nm_s / n, 4), **_timing_stats(lat, toks)}

    if not guard.should_stop() and _task_enabled(tasks_allow, "long_context_needle") and (data_dir / "long_context_needle_test.jsonl").exists():
        rows = _read_jsonl(data_dir / "long_context_needle_test.jsonl", cap)
        ok_s, lat, toks = 0.0, [], []
        for idx_i, r in enumerate(rows):
            q_msg = f"Document:\n{r['context']}\n\nQuestion: {r['question']}\nReply with only the exact passkey."
            p = f"{q_msg}\nAnswer:" if is_rec and not getattr(tok, "chat_template", None) else _format_chat_prompt(tok, q_msg, think_mode=args.think_mode)
            pred, ms, nt = _generate_one(model, tok, p, device, is_rec=is_rec, max_new_tokens=48, max_input_tokens=12288, use_xml_stops=False)
            lat.append(ms)
            toks.append(nt)
            sc = grade_needle_item(pred, r["answer"])
            ok_s += sc
            _append_sample(
                samples,
                task="long_context_needle",
                idx=idx_i,
                uid=str(r.get("uid", f"needle_{idx_i}")),
                question=r["question"],
                context_snippet=r["context"][:400],
                gold=r["answer"],
                pred=pred,
                score=sc,
                gen_tokens=nt,
                ms=ms,
            )
        n = float(max(1, len(rows)))
        res["long_context_needle"] = {"n": len(rows), "acc": round(ok_s / n, 4), **_timing_stats(lat, toks)}
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", choices=["stock_instruct", "cogcore"], required=True)
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--pruned-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--layer-split", type=str, default="6,16,6")
    parser.add_argument("--fixed-loops", type=int, default=None, help="Optional fixed core loop count for WP2 evaluation.")
    parser.add_argument("--halt-threshold", type=float, default=0.75, help="Adaptive cumulative halt threshold for WP2 evaluation.")
    parser.add_argument("--pillars", type=str, default="A,B,C,D")
    parser.add_argument("--tasks", type=str, default=None, help="Optional comma-separated task allowlist.")
    parser.add_argument("--multihop-2hop", action="store_true", help="Run the 2-hop <search> loop for stock_instruct models on MuSiQue/2Wiki.")
    parser.add_argument("--multihop-fewshot", action="store_true", help="Prepend a compact 1-shot XML search/answer example when running --multihop-2hop.")
    parser.add_argument("--save-samples", type=Path, default=None, help="Optional JSONL path to save per-item predictions.")
    parser.add_argument("--max-per-task", type=int, default=150)
    parser.add_argument("--think-mode", choices=["no_think", "think"], default="no_think")
    parser.add_argument("--code-max-tokens", type=int, default=256)
    parser.add_argument("--math-max-tokens", type=int, default=1024)
    parser.add_argument("--think-max-tokens", type=int, default=2048)
    parser.add_argument("--no-finance-abstain", action="store_true", help="Disable abstention prompt on FinanceBench.")
    parser.add_argument("--mcq-context-mode", choices=["bm25", "distractor", "oracle"], default="bm25")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit NF4 (supports non-uniform MLPs).")
    parser.add_argument("--min-dense-sim", type=float, default=0.0)
    parser.add_argument("--no-mcq-option-retrieval", action="store_true", help="Disable option-aware MCQ retrieval expansion and use question-only search.")
    parser.add_argument("--kb-path", type=Path, default=None, help="Optional open-book knowledge SQLite DB override.")
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--max-wall-minutes", type=float, default=120.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    global _ACTIVE_THINK_MODE, _ACTIVE_THINK_MAX_TOKENS, _ACTIVE_FIXED_LOOPS, _ACTIVE_HALT_THRESHOLD, _ACTIVE_GEN_DEPTHS
    _ACTIVE_THINK_MODE = args.think_mode
    _ACTIVE_THINK_MAX_TOKENS = int(args.think_max_tokens)
    _ACTIVE_FIXED_LOOPS = args.fixed_loops
    _ACTIVE_HALT_THRESHOLD = float(args.halt_threshold)
    _ACTIVE_GEN_DEPTHS = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    load_dev_map = "cuda:0" if device.type == "cuda" else None
    if args.model_type == "stock_instruct":
        if not args.model_id:
            raise ValueError("--model-id is required for stock_instruct")
        model_path = Path(args.model_id).expanduser()
        if model_path.exists():
            model, tok = load_pruned_model(model_path, torch_dtype=torch.bfloat16, device_map=load_dev_map, load_in_4bit=bool(args.load_in_4bit))
            model = model.eval()
        else:
            tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    else:
        if not args.pruned_dir:
            raise ValueError("--pruned-dir is required for cogcore")
        base, tok = load_pruned_model(args.pruned_dir.expanduser(), torch_dtype=torch.bfloat16, device_map=load_dev_map, load_in_4bit=bool(args.load_in_4bit))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if args.layer_split == "auto":
            n_l = len(base.model.layers)
            lp = max(2, n_l // 4)
            ld = max(2, n_l // 4)
            lc = n_l - lp - ld
        else:
            lp, lc, ld = (int(x) for x in args.layer_split.split(","))
        rec = RecurrentDepthCausalLM(base, RecurrentDepthConfig(lp, lc, ld, max_loops=4, loop_gate_init=1.0))
        if args.checkpoint:
            rec.load_state_dict(load_file(str(args.checkpoint.expanduser()), device="cpu"), strict=False)
        if getattr(base.config, "tie_word_embeddings", False) and hasattr(base, "tie_weights"):
            base.tie_weights()
        model = rec.to(device).eval()

    data_dir = args.data_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    pillars = {x.strip().upper() for x in args.pillars.split(",") if x.strip()}
    tasks_allow = {x.strip() for x in args.tasks.split(",") if x.strip()} if args.tasks else None
    samples: list[dict[str, Any]] | None = [] if args.save_samples else None
    out: dict[str, Any] = {
        "model_type": args.model_type,
        "model_id": args.model_id or str(args.pruned_dir),
        "think_mode": args.think_mode,
        "load_in_4bit": bool(args.load_in_4bit),
        "params": sum(p.numel() for p in model.parameters()),
    }

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        args.out_json.expanduser().parent.mkdir(parents=True, exist_ok=True)
        if "A" in pillars:
            out["pillar_a"] = _eval_pillar_a(model, tok, data_dir, bake_dir, device, args, guard, tasks_allow=tasks_allow, samples=samples)
            args.out_json.expanduser().write_text(json.dumps(out, indent=2), encoding="utf-8")
            if samples is not None:
                _write_samples_jsonl(args.save_samples, samples)
        if "B" in pillars:
            out["pillar_b"] = _eval_pillar_b(model, tok, data_dir, device, args, guard, samples=samples)
            print(f"[Eval B] {out['pillar_b']}", flush=True)
            args.out_json.expanduser().write_text(json.dumps(out, indent=2), encoding="utf-8")
            if samples is not None:
                _write_samples_jsonl(args.save_samples, samples)
        if "C" in pillars:
            out["pillar_c"] = _eval_pillar_c(model, tok, data_dir, device, args, guard, tasks_allow=tasks_allow, samples=samples)
            print(f"[Eval C] {out['pillar_c']}", flush=True)
            args.out_json.expanduser().write_text(json.dumps(out, indent=2), encoding="utf-8")
            if samples is not None:
                _write_samples_jsonl(args.save_samples, samples)
        if "D" in pillars:
            out["pillar_d"] = _eval_pillar_d(model, tok, data_dir, bake_dir, device, args, guard, tasks_allow=tasks_allow, samples=samples)
            print(f"[Eval D] {out['pillar_d']}", flush=True)
            if samples is not None:
                _write_samples_jsonl(args.save_samples, samples)
        out["stop_reason"] = guard.stop_reason()

    out["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    if args.model_type == "cogcore":
        out["wp2_config"] = {
            "fixed_loops": args.fixed_loops,
            "halt_threshold": args.halt_threshold,
            "mean_gen_depth": round(sum(_ACTIVE_GEN_DEPTHS) / max(1, len(_ACTIVE_GEN_DEPTHS)), 3),
            "total_gen_tokens_tracked": len(_ACTIVE_GEN_DEPTHS),
        }
    if "E" in pillars:
        tps_vals: list[float] = []
        ms_vals: list[float] = []
        for pk in ("pillar_a", "pillar_b", "pillar_c", "pillar_d"):
            for tv in (out.get(pk) or {}).values():
                if isinstance(tv, dict):
                    if "tok_per_sec" in tv:
                        tps_vals.append(float(tv["tok_per_sec"]))
                    if "ms" in tv:
                        ms_vals.append(float(tv["ms"]))
        out["pillar_e_systems"] = {
            "params": out["params"],
            "peak_vram_gb": out["peak_vram_gb"],
            "overall_mean_tok_per_sec": round(sum(tps_vals) / max(1, len(tps_vals)), 1),
            "overall_mean_ms": round(sum(ms_vals) / max(1, len(ms_vals)), 1),
        }
    args.out_json.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out_json.expanduser().write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
