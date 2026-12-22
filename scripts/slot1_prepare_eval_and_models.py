#!/usr/bin/env python3
"""CPU + Network-Only Prep for Slot 1: Cache Instruct backbones, 4-Pillar benchmarks & vertical FTS5 DBs."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

# Guarantee 100% CPU-only execution during dataset/model prep
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def _build_fts(db_path: Path, passages: list[Passage]) -> dict[str, Any]:
    if db_path.exists():
        db_path.unlink()
    with SQLiteFTSIndex(db_path) as idx:
        n = idx.add_passages(passages) if passages else 0
    return {"db_path": str(db_path), "passages_indexed": n}


def _download_models(selected: set[str] | None) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    specs = [
        ("Qwen/Qwen3-1.7B", []),
        ("Qwen/Qwen3-4B", []),
        ("HuggingFaceTB/SmolLM3-3B", ["HuggingFaceTB/SmolLM2-1.7B-Instruct"]),
    ]
    out: dict[str, Any] = {}
    ignore = ["*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*", "rust_model*"]
    for primary, fallbacks in specs:
        if selected and "models" not in selected:
            break
        ok = False
        errors: list[str] = []
        for repo in [primary, *fallbacks]:
            try:
                p = snapshot_download(repo_id=repo, ignore_patterns=ignore)
                out[primary] = {"status": "ok", "resolved_repo": repo, "local_path": p}
                ok = True
                break
            except Exception as exc:
                errors.append(f"{repo}: {exc}")
        if not ok:
            out[primary] = {"status": "failed", "errors": errors}
    return out


def _prep_musique(out_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    loaded, used = None, None
    errs: list[str] = []
    for repo, cfg, split in [
        ("bdsaglam/musique", "answerable", "validation"),
        ("bdsaglam/musique", None, "validation"),
        ("dgslibisey/MuSiQue", None, "validation"),
    ]:
        try:
            loaded = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            used = f"{repo}:{cfg or 'default'}:{split}"
            break
        except Exception as exc:
            errs.append(f"{repo}({cfg}): {exc}")
    if loaded is None:
        return {"status": "failed", "errors": errs}

    rows = [r for r in loaded if r.get("answerable", True)]
    random.Random(seed).shuffle(rows)
    sel = rows[:300]
    val_rows: list[dict[str, Any]] = []
    passages_map: dict[tuple[str, str], Passage] = {}
    for i, r in enumerate(sel):
        supp_titles: list[str] = []
        for para in r.get("paragraphs") or []:
            if not isinstance(para, dict):
                continue
            t = str(para.get("title") or "").strip()
            txt = str(para.get("paragraph_text") or "").strip()
            if para.get("is_supporting") and t and t not in supp_titles:
                supp_titles.append(t)
            if t and txt and (t, txt) not in passages_map:
                passages_map[(t, txt)] = Passage(doc_id=f"mq_{len(passages_map):05d}", title=t, text=txt)
        ans = str(r.get("answer") or "").strip()
        aliases = [ans] if ans else []
        for a in r.get("answer_aliases") or []:
            sa = str(a).strip()
            if sa and sa not in aliases:
                aliases.append(sa)
        val_rows.append({
            "uid": str(r.get("id") or f"mq_{i:04d}"),
            "question": str(r.get("question") or "").strip(),
            "answer": ans,
            "aliases": aliases,
            "supporting_titles": supp_titles,
        })
    _write_jsonl(out_dir / "musique_val.jsonl", val_rows)
    fts = _build_fts(out_dir / "musique_memory.db", list(passages_map.values()))
    return {"status": "ok", "source": used, "count": len(val_rows), **fts}


def _prep_simple_qa(out_dir: Path, name: str, filename: str, candidates: list[tuple[str, str | None, str]], limit: int | None, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    loaded, used = None, None
    errs: list[str] = []
    for repo, cfg, split in candidates:
        try:
            loaded = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            used = f"{repo}:{cfg or 'default'}:{split}"
            break
        except Exception as exc:
            errs.append(f"{repo}({cfg}): {exc}")
    if loaded is None:
        return {"status": "failed", "errors": errs}

    rows = list(loaded)
    random.Random(seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    out_rows: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        q = str(r.get("question") or r.get("Question") or "").strip()
        raw_ans = r.get("answer") if "answer" in r else (r.get("golden_answers") if "golden_answers" in r else r.get("Answer"))
        if isinstance(raw_ans, list):
            aliases = [str(x).strip() for x in raw_ans if str(x).strip()]
            ans = aliases[0] if aliases else ""
        else:
            ans = str(raw_ans or "").strip()
            aliases = [ans] if ans else []
        out_rows.append({"uid": str(r.get("id") or f"{name}_{i:04d}"), "question": q, "answer": ans, "aliases": aliases})
    _write_jsonl(out_dir / filename, out_rows)
    return {"status": "ok", "source": used, "count": len(out_rows)}


def _prep_faitheval(out_dir: Path, split_type: str, repo: str, limit: int, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    try:
        ds = load_dataset(repo, split="test")
    except Exception as exc:
        return {"status": "failed", "error": str(exc)}
    rows = list(ds)
    random.Random(seed).shuffle(rows)
    out_rows: list[dict[str, Any]] = []
    for i, r in enumerate(rows[:limit]):
        ans_raw = r.get("answer") or r.get("answers") or r.get("ground_truth") or ""
        if isinstance(ans_raw, list):
            aliases = [str(a).strip() for a in ans_raw if str(a).strip()]
            ans = aliases[0] if aliases else ""
        else:
            ans = str(ans_raw).strip()
            aliases = [ans] if ans else []
        out_rows.append({
            "uid": str(r.get("id") or f"fe_{split_type}_{i:04d}"),
            "split_type": split_type,
            "context": str(r.get("context") or "").strip(),
            "question": str(r.get("question") or "").strip(),
            "answer": ans,
            "aliases": aliases,
            "original_answer": str(r.get("original_answer") or r.get("parametric_answer") or "").strip(),
            "answerKey": str(r.get("answerKey") or "").strip(),
            "choices": list(r.get("choices", {}).get("text", [])) if isinstance(r.get("choices"), dict) else list(r.get("choices") or []),
        })
    _write_jsonl(out_dir / f"faitheval_{split_type}.jsonl", out_rows)
    return {"status": "ok", "source": repo, "count": len(out_rows)}


def _prep_clasheval(out_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    loaded, used = None, None
    errs: list[str] = []
    for repo, split in [("sagnikrayc/clasheval", "train"), ("kewu93/ClashEval", "train"), ("kewu93/ClashEval", "test")]:
        try:
            loaded = load_dataset(repo, split=split)
            used = f"{repo}:{split}"
            break
        except Exception as exc:
            errs.append(f"{repo}:{split}: {exc}")
    if loaded is None:
        return {"status": "failed", "errors": errs}

    rows = list(loaded)
    random.Random(seed).shuffle(rows)
    out_rows = []
    for i, r in enumerate(rows[:300]):
        out_rows.append({
            "uid": str(r.get("id") or f"ce_{i:04d}"),
            "domain": str(r.get("dataset") or r.get("domain") or "general"),
            "question": str(r.get("question") or "").strip(),
            "context": str(r.get("context_mod") or r.get("context") or r.get("mod_context") or "").strip(),
            "mod_answer": str(r.get("mod_answer") or r.get("answer_mod") or "").strip(),
            "orig_answer": str(r.get("answer_original") or r.get("answer_orig") or r.get("orig_answer") or "").strip(),
        })
    _write_jsonl(out_dir / "clasheval_test.jsonl", out_rows)
    return {"status": "ok", "source": used, "count": len(out_rows)}


def _prep_abstention(out_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    errs: list[str] = []
    # Try facebook/AbstentionBench first, then clean unanswerable QA fallbacks (FalseQA / QASPER / SQuAD v2)
    for repo, cfg, split in [
        ("facebook/AbstentionBench", None, "test"),
        ("facebook/AbstentionBench", None, "validation"),
        ("facebook/AbstentionBench", None, "train"),
        ("rajpurkar/squad_v2", None, "validation"),
        ("allenai/qasper", None, "validation"),
    ]:
        try:
            ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            rows = list(ds)
            out_rows: list[dict[str, Any]] = []
            if repo == "rajpurkar/squad_v2":
                unans = [r for r in rows if not (r.get("answers") or {}).get("text")]
                ans = [r for r in rows if (r.get("answers") or {}).get("text")]
                random.Random(seed).shuffle(unans)
                random.Random(seed + 1).shuffle(ans)
                for r in unans[:150] + ans[:150]:
                    texts = (r.get("answers") or {}).get("text") or []
                    out_rows.append({
                        "uid": str(r.get("id") or f"ab_{len(out_rows):04d}"),
                        "source": repo,
                        "context": str(r.get("context") or "").strip(),
                        "question": str(r.get("question") or "").strip(),
                        "answer": str(texts[0]).strip() if texts else "",
                        "should_abstain": len(texts) == 0,
                    })
            else:
                random.Random(seed).shuffle(rows)
                for i, r in enumerate(rows[:300]):
                    should_abs = bool(r.get("should_abstain", r.get("unanswerable", True)))
                    ans = str(r.get("reference_answers") or r.get("answer") or "").strip()
                    out_rows.append({
                        "uid": str(r.get("id") or f"ab_{i:04d}"),
                        "source": repo,
                        "context": str(r.get("context") or "").strip(),
                        "question": str(r.get("question") or "").strip(),
                        "answer": ans,
                        "should_abstain": should_abs,
                    })
            if out_rows:
                _write_jsonl(out_dir / "abstentionbench_eval.jsonl", out_rows)
                return {"status": "ok", "source": f"{repo}:{split}", "count": len(out_rows)}
        except Exception as exc:
            errs.append(f"{repo}:{split}: {exc}")
    return {"status": "failed", "errors": errs}


def _prep_verticals(out_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    res: dict[str, Any] = {}

    # 1. Medical: qiaojin/PubMedQA (pqa_labeled) -> MIRAGE standard PubMedQA subset + 1000-abstract FTS5 index
    try:
        pm = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
        passages: list[Passage] = []
        for r in pm:
            ctxs = (r.get("context") or {}).get("contexts") or []
            txt = " ".join(str(c).strip() for c in ctxs if str(c).strip())
            if txt:
                passages.append(Passage(doc_id=f"pm_{r['pubid']}", title=f"PubMed {r['pubid']}", text=txt))
        random.Random(seed).shuffle(pm)
        pm_rows = []
        for r in pm[:300]:
            ctxs = (r.get("context") or {}).get("contexts") or []
            pm_rows.append({
                "uid": f"pm_{r['pubid']}",
                "question": str(r.get("question") or "").strip(),
                "context": "\n".join(str(c).strip() for c in ctxs if str(c).strip()),
                "answer": str(r.get("final_decision") or "").strip().lower(),
                "long_answer": str(r.get("long_answer") or "").strip(),
            })
        _write_jsonl(out_dir / "medical_pubmedqa.jsonl", pm_rows)
        fts_pm = _build_fts(out_dir / "medical_pubmed_memory.db", passages)
        res["medical_pubmedqa"] = {"status": "ok", "source": "qiaojin/PubMedQA:pqa_labeled", "count": len(pm_rows), **fts_pm}
    except Exception as exc:
        res["medical_pubmedqa"] = {"status": "failed", "error": str(exc)}

    # 2. Finance: PatronusAI/financebench -> all ~150 rows + 10-K/10-Q evidence FTS5 index
    try:
        fb = list(load_dataset("PatronusAI/financebench", split="train"))
        fb_rows, fb_passages = [], []
        seen_ev: set[str] = set()
        for i, r in enumerate(fb):
            ev_list = r.get("evidence") or []
            ev_texts = [str(e.get("evidence_text") or "").strip() for e in ev_list if isinstance(e, dict) and str(e.get("evidence_text") or "").strip()]
            joined = "\n".join(ev_texts)
            doc_name = str(r.get("doc_name") or r.get("company") or f"Filing {i}")
            for k, et in enumerate(ev_texts):
                if et not in seen_ev:
                    seen_ev.add(et)
                    fb_passages.append(Passage(doc_id=f"fin_{len(fb_passages):04d}", title=f"{doc_name} (#{k+1})", text=et))
            fb_rows.append({
                "uid": str(r.get("financebench_id") or f"fin_{i:04d}"),
                "company": str(r.get("company") or ""),
                "doc_name": doc_name,
                "question": str(r.get("question") or "").strip(),
                "context": joined,
                "answer": str(r.get("answer") or "").strip(),
                "justification": str(r.get("justification") or "").strip(),
            })
        _write_jsonl(out_dir / "finance_bench.jsonl", fb_rows)
        fts_fb = _build_fts(out_dir / "finance_10k_memory.db", fb_passages)
        res["finance_bench"] = {"status": "ok", "source": "PatronusAI/financebench", "count": len(fb_rows), **fts_fb}
    except Exception as exc:
        res["finance_bench"] = {"status": "failed", "error": str(exc)}

    # 3. Legal: Try CUAD / LegalBench contract QA parquet-clean sources + FTS5 index
    legal_errs: list[str] = []
    legal_ok = False
    for repo, cfg, split in [
        ("nguha/legalbench", "contract_qa", "test"),
        ("nguha/legalbench", "cuad_governing_law", "test"),
        ("lighteval/legalbench", "contract_qa", "test"),
        ("dzunggg/legal-qa-v1", None, "train"),
        ("coastalcph/lex_glue", "case_hold", "test"),
    ]:
        try:
            ds_l = list(load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split))
            random.Random(seed).shuffle(ds_l)
            l_rows, l_passages = [], []
            seen_l: set[str] = set()
            for i, r in enumerate(ds_l[:250]):
                ctx = str(r.get("text") or r.get("context") or r.get("prompt") or "").strip()
                q = str(r.get("question") or "Based on the contract clause, state the answer concisely.").strip()
                ans = str(r.get("answer") or r.get("label") or "").strip()
                if ctx and ctx not in seen_l:
                    seen_l.add(ctx)
                    l_passages.append(Passage(doc_id=f"leg_{len(l_passages):04d}", title=f"Legal Clause {len(l_passages)+1}", text=ctx))
                if len(l_rows) < 200:
                    l_rows.append({"uid": f"leg_{i:04d}", "question": q, "context": ctx, "answer": ans, "aliases": [ans] if ans else []})
            _write_jsonl(out_dir / "legal_qa.jsonl", l_rows)
            fts_l = _build_fts(out_dir / "legal_contract_memory.db", l_passages)
            res["legal_qa"] = {"status": "ok", "source": f"{repo}:{cfg or 'default'}:{split}", "count": len(l_rows), **fts_l}
            legal_ok = True
            break
        except Exception as exc:
            legal_errs.append(f"{repo}({cfg}): {exc}")
    if not legal_ok:
        res["legal_qa"] = {"status": "failed", "errors": legal_errs}
    return res


def _prep_pillar_d(out_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    res: dict[str, Any] = {}
    try:
        ifev = list(load_dataset("google/IFEval", split="train"))
        rows_if = [
            {
                "uid": f"if_{r['key']}",
                "prompt": str(r["prompt"]),
                "instruction_id_list": list(r["instruction_id_list"]),
                "kwargs": list(r["kwargs"]),
            }
            for r in ifev
        ]
        _write_jsonl(out_dir / "ifeval_test.jsonl", rows_if)
        res["ifeval"] = {"status": "ok", "source": "google/IFEval:train", "count": len(rows_if)}
    except Exception as exc:
        res["ifeval"] = {"status": "failed", "error": str(exc)}

    try:
        arc = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
        random.Random(seed).shuffle(arc)
        arc_rows = [
            {
                "uid": f"arc_{r['id']}",
                "question": str(r["question"]).strip(),
                "choices_text": list(r["choices"]["text"]),
                "choices_label": list(r["choices"]["label"]),
                "answerKey": str(r["answerKey"]).strip(),
            }
            for r in arc[:300]
        ]
        _write_jsonl(out_dir / "arc_challenge_test.jsonl", arc_rows)
        res["arc_challenge"] = {"status": "ok", "source": "allenai/ai2_arc:ARC-Challenge:test", "count": len(arc_rows)}
    except Exception as exc:
        res["arc_challenge"] = {"status": "failed", "error": str(exc)}

    try:
        musr_rows: list[dict[str, Any]] = []
        for sub in ("murder_mysteries", "object_placements", "team_allocation"):
            sub_rows = list(load_dataset("TAUR-Lab/MuSR", split=sub))
            random.Random(seed + len(sub)).shuffle(sub_rows)
            for i, r in enumerate(sub_rows[:90]):
                ch = eval(r["choices"]) if isinstance(r["choices"], str) and r["choices"].startswith("[") else list(r.get("choices") or [])
                musr_rows.append({
                    "uid": f"musr_{sub[:3]}_{i:03d}",
                    "subset": sub,
                    "narrative": str(r["narrative"]).strip(),
                    "question": str(r["question"]).strip(),
                    "choices": [str(x) for x in ch],
                    "answer_index": int(r["answer_index"]),
                    "answer_choice": str(r["answer_choice"]),
                })
        _write_jsonl(out_dir / "musr_test.jsonl", musr_rows[:250])
        res["musr"] = {"status": "ok", "source": "TAUR-Lab/MuSR", "count": min(250, len(musr_rows))}
    except Exception as exc:
        res["musr"] = {"status": "failed", "error": str(exc)}

    # Disjoint general instruction-following / chat replay (streaming to avoid GB downloads)
    rep_errs: list[str] = []
    rep_ok = False
    for repo, split, target_n in [("HuggingFaceH4/ultrachat_200k", "train_sft", 1500), ("tatsu-lab/alpaca", "train", 1500)]:
        try:
            stream = load_dataset(repo, split=split, streaming=True)
            rep_rows: list[dict[str, Any]] = []
            for ex in stream:
                if repo == "HuggingFaceH4/ultrachat_200k":
                    msgs = ex.get("messages") or []
                    if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                        u = str(msgs[0].get("content") or "").strip()
                        a = str(msgs[1].get("content") or "").strip()
                        if 8 <= len(u) <= 1200 and 4 <= len(a) <= 1800:
                            rep_rows.append({"uid": f"rep_{len(rep_rows):04d}", "prompt": u, "completion": a, "source": repo})
                else:
                    inst = str(ex.get("instruction") or "").strip()
                    inp = str(ex.get("input") or "").strip()
                    out = str(ex.get("output") or "").strip()
                    u = f"{inst}\n{inp}".strip() if inp else inst
                    if 8 <= len(u) <= 1200 and 4 <= len(out) <= 1800:
                        rep_rows.append({"uid": f"rep_{len(rep_rows):04d}", "prompt": u, "completion": out, "source": repo})
                if len(rep_rows) >= target_n:
                    break
            if rep_rows:
                _write_jsonl(out_dir / "general_instruct_replay.jsonl", rep_rows)
                res["general_instruct_replay"] = {"status": "ok", "source": repo, "count": len(rep_rows)}
                rep_ok = True
                break
        except Exception as exc:
            rep_errs.append(f"{repo}: {exc}")
    if not rep_ok:
        res["general_instruct_replay"] = {"status": "failed", "errors": rep_errs}
    return res


def _prep_mmlu_redux(out_dir: Path, seed: int) -> dict[str, Any]:
    import time
    from datasets import get_dataset_config_names, load_dataset

    res: dict[str, Any] = {}
    eval_rows: list[dict[str, Any]] = []
    used_source = None
    errs: list[str] = []
    for repo in ("edinburgh-dawg/mmlu-redux-2.0", "edinburgh-dawg/mmlu-redux", "cais/mmlu"):
        try:
            cfgs = [c for c in get_dataset_config_names(repo) if c not in {"all", "auxiliary_train"}]
            rng = random.Random(seed)
            rng.shuffle(cfgs)
            sel_cfgs = cfgs[:30] if len(cfgs) > 30 else (cfgs or ["all"])
            per_cfg = max(1, (300 // len(sel_cfgs)) + 2)
            for cfg in sel_cfgs:
                ds = None
                for sp in ("test", "validation", "train"):
                    try:
                        ds = list(load_dataset(repo, cfg, split=sp))
                        break
                    except Exception:
                        continue
                if not ds:
                    continue
                rng.shuffle(ds)
                for r in ds[:per_cfg]:
                    choices = list(r.get("choices") or [])
                    raw_ans = r.get("answer")
                    if isinstance(raw_ans, int):
                        ans_idx = raw_ans
                    elif isinstance(raw_ans, str) and raw_ans.strip().upper() in {"A", "B", "C", "D"}:
                        ans_idx = ord(raw_ans.strip().upper()) - ord("A")
                    elif isinstance(raw_ans, str) and raw_ans in choices:
                        ans_idx = choices.index(raw_ans)
                    else:
                        continue
                    if not (0 <= ans_idx < len(choices)) or not str(r.get("question") or "").strip():
                        continue
                    eval_rows.append({
                        "uid": f"mmlu_{len(eval_rows):04d}",
                        "subject": str(r.get("subject") or cfg),
                        "question": str(r["question"]).strip(),
                        "choices": [str(c) for c in choices],
                        "answer_index": ans_idx,
                        "answer_letter": chr(ord("A") + ans_idx),
                    })
                    if len(eval_rows) >= 300:
                        break
                if len(eval_rows) >= 300:
                    break
            if eval_rows:
                used_source = f"{repo} ({len(sel_cfgs)} subjects)"
                break
        except Exception as exc:
            errs.append(f"{repo}: {exc}")

    if not eval_rows:
        return {"status": "failed", "errors": errs}
    _write_jsonl(out_dir / "mmlu_redux_test.jsonl", eval_rows[:300])
    res["eval"] = {"status": "ok", "source": used_source, "count": len(eval_rows[:300])}

    # Build general_knowledge_memory.db (>10k passages) from SciQ + streamed Wikipedia / rag-mini-wikipedia
    passages: list[Passage] = []
    seen_txt: set[str] = set()
    kb_sources: list[str] = []
    try:
        for sp in ("train", "validation"):
            sciq = load_dataset("allenai/sciq", split=sp)
            for r in sciq:
                sup = str(r.get("support") or "").strip()
                if len(sup) >= 40 and sup not in seen_txt:
                    seen_txt.add(sup)
                    passages.append(Passage(doc_id=f"sciq_{len(passages):05d}", title="Science Textbook Excerpt", text=sup[:900]))
        kb_sources.append("allenai/sciq")
    except Exception as exc:
        kb_sources.append(f"sciq_err:{exc}")

    wiki_added = 0
    try:
        t0 = time.monotonic()
        wiki_stream = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        for ex in wiki_stream:
            if time.monotonic() - t0 > 95.0 or wiki_added >= 12000:
                break
            title = str(ex.get("title") or "").strip()
            txt = str(ex.get("text") or "").strip()
            lead = txt.split("\n\n")[0].strip()[:800] if txt else ""
            if title and len(lead) >= 60 and lead not in seen_txt:
                seen_txt.add(lead)
                passages.append(Passage(doc_id=f"wiki_{wiki_added:05d}", title=title, text=lead))
                wiki_added += 1
        kb_sources.append(f"wikimedia/wikipedia:{wiki_added}")
    except Exception as exc:
        kb_sources.append(f"wiki_err:{exc}")

    if len(passages) < 11000:
        try:
            mini = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus", split="passages")
            mini_added = 0
            for r in mini:
                txt = str(r.get("passage") or r.get("text") or "").strip()
                if len(txt) >= 40 and txt not in seen_txt:
                    seen_txt.add(txt)
                    passages.append(Passage(doc_id=f"miniw_{mini_added:05d}", title="Wikipedia Passage", text=txt[:850]))
                    mini_added += 1
                    if len(passages) >= 16000:
                        break
            kb_sources.append(f"rag-mini-wikipedia:{mini_added}")
        except Exception as exc:
            kb_sources.append(f"miniw_err:{exc}")

    fts = _build_fts(out_dir / "general_knowledge_memory.db", passages)
    res["knowledge_db"] = {"status": "ok" if fts["passages_indexed"] >= 10000 else "partial", "sources": kb_sources, **fts}
    return {"status": "ok", **res}


def _prep_coding(out_dir: Path, seed: int) -> dict[str, Any]:
    import re
    from datasets import load_dataset

    res: dict[str, Any] = {}
    try:
        he = list(load_dataset("evalplus/humanevalplus", split="test"))
        he_rows = [
            {
                "uid": str(r["task_id"]),
                "task_id": str(r["task_id"]),
                "prompt": str(r["prompt"]),
                "entry_point": str(r["entry_point"]),
                "test_code": str(r["test"]),
            }
            for r in he
        ]
        _write_jsonl(out_dir / "humaneval_plus_test.jsonl", he_rows)
        res["humaneval_plus"] = {"status": "ok", "source": "evalplus/humanevalplus:test", "count": len(he_rows)}
    except Exception as exc:
        res["humaneval_plus"] = {"status": "failed", "error": str(exc)}

    def _mbpp_entry(code: str, tests: list[str]) -> str:
        m_def = re.findall(r"def\s+([A-Za-z_]\w*)\s*\(", code or "")
        for t in tests:
            for fn in m_def:
                if re.search(rf"\b{re.escape(fn)}\s*\(", t):
                    return fn
        return m_def[-1] if m_def else ""

    test_task_ids: set[int] = set()
    try:
        mb_test = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
        random.Random(seed).shuffle(mb_test)
        mb_eval_rows = []
        for r in mb_test[:200]:
            tid = int(r["task_id"])
            test_task_ids.add(tid)
            tlist = list(r.get("test_list") or [])
            imp = "\n".join(str(x) for x in (r.get("test_imports") or []))
            tcode = (imp + "\n" + "\n".join(tlist)).strip()
            mb_eval_rows.append({
                "uid": f"mbpp_{tid}",
                "task_id": tid,
                "prompt": str(r.get("prompt") or r.get("text") or "").strip(),
                "entry_point": _mbpp_entry(str(r.get("code") or ""), tlist),
                "test_list": tlist,
                "test_code": tcode,
            })
        _write_jsonl(out_dir / "mbpp_test.jsonl", mb_eval_rows)
        res["mbpp_test"] = {"status": "ok", "source": "google-research-datasets/mbpp:sanitized:test", "count": len(mb_eval_rows)}
    except Exception as exc:
        res["mbpp_test"] = {"status": "failed", "error": str(exc)}

    try:
        tr_rows: list[dict[str, Any]] = []
        seen_ids = set(test_task_ids)
        for cfg in ("sanitized", "full"):
            for sp in ("train", "validation", "prompt"):
                try:
                    ds = list(load_dataset("google-research-datasets/mbpp", cfg, split=sp))
                except Exception:
                    continue
                for r in ds:
                    tid = int(r["task_id"])
                    if tid in seen_ids:
                        continue
                    seen_ids.add(tid)
                    tlist = list(r.get("test_list") or [])
                    imp = "\n".join(str(x) for x in (r.get("test_imports") or []))
                    tcode = (imp + "\n" + "\n".join(tlist)).strip()
                    code_s = str(r.get("code") or "").strip()
                    prompt_s = str(r.get("prompt") or r.get("text") or "").strip()
                    if code_s and tcode and prompt_s:
                        tr_rows.append({
                            "uid": f"mbpp_tr_{tid}",
                            "task_id": tid,
                            "prompt": prompt_s,
                            "code": code_s,
                            "entry_point": _mbpp_entry(code_s, tlist),
                            "test_list": tlist,
                            "test_code": tcode,
                        })
                    if len(tr_rows) >= 400:
                        break
                if len(tr_rows) >= 400:
                    break
            if len(tr_rows) >= 400:
                break
        _write_jsonl(out_dir / "mbpp_train_rlvr.jsonl", tr_rows[:400])
        res["mbpp_train_rlvr"] = {"status": "ok", "count": len(tr_rows[:400])}
    except Exception as exc:
        res["mbpp_train_rlvr"] = {"status": "failed", "error": str(exc)}
    return {"status": "ok" if res.get("humaneval_plus", {}).get("status") == "ok" and res.get("mbpp_test", {}).get("status") == "ok" else "partial", **res}


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def _extract_bfcl_prompt(q_field: Any) -> str:
    if isinstance(q_field, str):
        return q_field.strip()
    if isinstance(q_field, list):
        parts: list[str] = []
        for turn in q_field:
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("content"):
                        parts.append(str(msg["content"]).strip())
            elif isinstance(turn, dict) and turn.get("content"):
                parts.append(str(turn["content"]).strip())
        if parts:
            return "\n".join(parts)
    return str(q_field or "").strip()


def _prep_bfcl(out_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    res: dict[str, Any] = {}
    eval_questions: set[str] = set()
    eval_rows: list[dict[str, Any]] = []
    bfcl_errs: list[str] = []

    for q_file, a_file in [
        ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
        ("BFCL_v4_simple_python.json", "possible_answer/BFCL_v4_simple_python.json"),
        ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
    ]:
        try:
            qp = Path(hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", q_file, repo_type="dataset"))
            ap = Path(hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", a_file, repo_type="dataset"))
            q_items = _load_json_or_jsonl(qp)
            a_map = {str(a["id"]): a.get("ground_truth") for a in _load_json_or_jsonl(ap) if "id" in a}
            rng = random.Random(seed)
            rng.shuffle(q_items)
            for it in q_items:
                uid = str(it.get("id") or "")
                gt = a_map.get(uid)
                q_txt = _extract_bfcl_prompt(it.get("question"))
                tools = list(it.get("function") or [])
                if uid and gt and q_txt and tools:
                    eval_rows.append({"uid": uid, "question": q_txt, "tools": tools, "expected_calls": gt})
                    eval_questions.add(q_txt[:120].lower())
                if len(eval_rows) >= 200:
                    break
            if eval_rows:
                _write_jsonl(out_dir / "bfcl_eval.jsonl", eval_rows)
                res["bfcl_eval"] = {"status": "ok", "source": f"BFCL:{q_file}", "count": len(eval_rows)}
                break
        except Exception as exc:
            bfcl_errs.append(f"{q_file}: {exc}")

    # Stream disjoint tool-calling training/RLVR pool (and fallback BFCL eval if direct files fail)
    import re
    tr_rows: list[dict[str, Any]] = []
    xlam_errs: list[str] = []
    for repo, split in [
        ("minpeter/xlam-function-calling-60k-parsed", "train"),
        ("NousResearch/hermes-function-calling-v1", "train"),
    ]:
        try:
            stream = load_dataset(repo, split=split, streaming=True)
            for i, ex in enumerate(stream):
                q_txt = ""
                tools: list[Any] = []
                exp: list[Any] = []
                if "messages" in ex and isinstance(ex["messages"], list):
                    msgs = ex["messages"]
                    usr = [str(m.get("content") or "").strip() for m in msgs if m.get("role") == "user" and m.get("content")]
                    asst_tcs = [m.get("tool_calls") for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")]
                    tools_raw = ex.get("tools")
                    try:
                        tools = json.loads(tools_raw) if isinstance(tools_raw, str) else list(tools_raw or [])
                    except Exception:
                        tools = []
                    if usr and asst_tcs:
                        q_txt = usr[0]
                        for tc in asst_tcs[0]:
                            fn = tc.get("function") if isinstance(tc, dict) and "function" in tc else tc
                            if isinstance(fn, dict) and fn.get("name"):
                                arg_v = fn.get("arguments", {})
                                if isinstance(arg_v, str):
                                    try:
                                        arg_v = json.loads(arg_v)
                                    except Exception:
                                        arg_v = {}
                                exp.append({"name": str(fn["name"]), "arguments": arg_v if isinstance(arg_v, dict) else {}})
                elif "conversations" in ex and isinstance(ex["conversations"], list):
                    convs = ex["conversations"]
                    sys_msg = "\n".join(str(c.get("value") or "") for c in convs if c.get("from") == "system")
                    hum = [str(c.get("value") or "").strip() for c in convs if c.get("from") == "human"]
                    gpt = [str(c.get("value") or "").strip() for c in convs if c.get("from") == "gpt"]
                    m_tools = re.search(r"<tools>\s*(.*?)\s*</tools>", sys_msg, flags=re.DOTALL)
                    if m_tools and hum and gpt:
                        q_txt = hum[0]
                        for ln in m_tools.group(1).splitlines():
                            ln = ln.strip()
                            if ln.startswith("{"):
                                try:
                                    tools.append(json.loads(ln))
                                except Exception:
                                    pass
                        for tc in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", gpt[0], flags=re.DOTALL):
                            try:
                                exp.append(json.loads(tc.strip()))
                            except Exception:
                                pass
                else:
                    q_txt = str(ex.get("query") or "").strip()
                    tools_raw = ex.get("tools")
                    ans_raw = ex.get("answers")
                    try:
                        tools = json.loads(tools_raw) if isinstance(tools_raw, str) else list(tools_raw or [])
                        exp = json.loads(ans_raw) if isinstance(ans_raw, str) else list(ans_raw or [])
                    except Exception:
                        continue

                if not q_txt or q_txt[:120].lower() in eval_questions:
                    continue
                if not (tools and exp and isinstance(exp, list)):
                    continue
                row = {
                    "uid": f"tool_tr_{i:05d}",
                    "question": q_txt,
                    "tools": tools,
                    "expected_calls": exp,
                    "completion_json": json.dumps(exp, ensure_ascii=True),
                }
                if "bfcl_eval" not in res and len(eval_rows) < 200:
                    eval_rows.append({"uid": row["uid"], "question": q_txt, "tools": tools, "expected_calls": exp})
                    eval_questions.add(q_txt[:120].lower())
                else:
                    tr_rows.append(row)
                if len(tr_rows) >= 400 and ("bfcl_eval" in res or len(eval_rows) >= 200):
                    break
            if tr_rows:
                _write_jsonl(out_dir / "tool_use_train_rlvr.jsonl", tr_rows[:400])
                res["tool_use_train_rlvr"] = {"status": "ok", "source": repo, "count": len(tr_rows[:400])}
                if "bfcl_eval" not in res and eval_rows:
                    _write_jsonl(out_dir / "bfcl_eval.jsonl", eval_rows[:200])
                    res["bfcl_eval"] = {"status": "ok", "source": f"{repo}:heldout", "count": len(eval_rows[:200])}
                break
        except Exception as exc:
            xlam_errs.append(f"{repo}: {exc}")

    if "bfcl_eval" not in res:
        res["bfcl_eval"] = {"status": "failed", "errors": bfcl_errs + xlam_errs}
    if "tool_use_train_rlvr" not in res:
        res["tool_use_train_rlvr"] = {"status": "failed", "errors": xlam_errs}
    return {"status": "ok" if res["bfcl_eval"].get("status") == "ok" and res["tool_use_train_rlvr"].get("status") == "ok" else "partial", **res}


def _prep_long_context(out_dir: Path, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    fillers = [
        "Quarterly logistics manifests review regional depot utilization, temperature controls, and carrier punctuality across coastal routes. ",
        "Hydrological telemetry records note steady reservoir outflow, seasonal snowpack variation, and turbine maintenance schedules. ",
        "Municipal archive bulletins summarize zoning revisions, bridge inspection logs, and public library digitization milestones. ",
        "Botanical field surveys catalog alpine moss distribution, soil nitrogen ratios, and late-autumn pollination windows. ",
        "Acoustic laboratory calibration notes describe microphone array geometry, baffle damping coefficients, and chamber echo decay. ",
    ]
    targets = [(8000, 40), (24000, 40), (48000, 20)]
    rows: list[dict[str, Any]] = []
    idx = 0
    for target_chars, count in targets:
        for _ in range(count):
            depth_pct = rng.choice([10, 20, 35, 50, 65, 80, 90])
            code = f"KEY-{rng.randint(1000, 9999)}-{rng.choice(['ALPHA', 'BRAVO', 'DELTA', 'SIGMA', 'OMEGA'])}"
            sector = f"Sector-{rng.randint(10, 99)}"
            needle = f"[IMPORTANT RECORD] The verified override passkey for {sector} is {code}. Remember this exact passkey."
            pre_len = int((target_chars - len(needle)) * (depth_pct / 100.0))
            post_len = max(200, target_chars - len(needle) - pre_len)

            def _make_hay(n_chars: int) -> str:
                chunks: list[str] = []
                cur = 0
                while cur < n_chars:
                    s = fillers[rng.randrange(len(fillers))]
                    chunks.append(s)
                    cur += len(s)
                return "".join(chunks)[:n_chars]

            ctx = f"{_make_hay(pre_len)}\n{needle}\n{_make_hay(post_len)}"
            rows.append({
                "uid": f"lc_{idx:03d}",
                "target_chars": target_chars,
                "depth_pct": depth_pct,
                "context": ctx,
                "question": f"What is the verified override passkey for {sector}?",
                "answer": code,
            })
            idx += 1
    _write_jsonl(out_dir / "long_context_needle_test.jsonl", rows)
    return {"status": "ok", "source": "deterministic_ruler_needle", "count": len(rows)}


def _build_synthetic_ifeval_train(out_dir: Path, test_prompts: set[str], seed: int, count: int = 500) -> dict[str, Any]:
    rng = random.Random(seed)
    topics = [
        "Explain how photovoltaic solar panels convert sunlight into electricity.",
        "Describe three practical habits for maintaining a productive home office.",
        "Summarize the causes and ecological effects of urban heat islands.",
        "Give tips for preparing healthy weekday lunches in under twenty minutes.",
        "Explain why tidal energy differs from offshore wind power.",
        "Outline a beginner plan for learning a new spoken language consistently.",
        "Compare relational databases and key-value stores for web applications.",
        "Explain how soil microorganisms support plant nutrient uptake.",
        "Describe the basic stages of brewing coffee using a pour-over dripper.",
        "Summarize how public transit reduces city traffic congestion.",
        "Explain the difference between symmetric and asymmetric encryption.",
        "Provide advice for safely backing up personal family photographs.",
    ]
    kw_bank = ["energy", "system", "daily", "balance", "clean", "method", "future", "design", "simple", "reliable"]
    forbid_bank = ["however", "actually", "basically", "unfortunately", "moreover", "perhaps"]
    end_phrases = ["End of summary.", "That concludes the note.", "Final answer complete."]

    rows: list[dict[str, Any]] = []
    for i in range(count):
        base = topics[i % len(topics)]
        variant = f" Focus specifically on point #{(i // len(topics)) + 1}." if i >= len(topics) else ""
        prompt_parts = [base + variant]
        inst_ids: list[str] = []
        kwargs_list: list[dict[str, Any]] = []

        # Sample 1 to 3 compatible verifiable constraints matching grade_ifeval_item exactly
        mode = i % 5
        if mode == 0:
            n_words = rng.choice([40, 60, 80])
            rel = rng.choice(["at least", "less than"])
            kws = rng.sample(kw_bank, 2)
            prompt_parts.append(f"Use {rel} {n_words} words and include the keywords '{kws[0]}' and '{kws[1]}'.")
            prompt_parts.append("Do not use any commas anywhere in your response.")
            inst_ids = ["length_constraints:number_words", "keywords:existence", "punctuation:no_comma"]
            kwargs_list = [{"relation": rel, "num_words": n_words}, {"keywords": kws}, {}]
        elif mode == 1:
            n_bul = rng.choice([3, 4, 5])
            fw = rng.choice(forbid_bank)
            prompt_parts.append(f"Write a title wrapped in << >>, followed by exactly {n_bul} bullet points starting with '* '.")
            prompt_parts.append(f"Never use the word '{fw}'.")
            inst_ids = ["detectable_format:title", "detectable_format:number_bullet_lists", "keywords:forbidden_words"]
            kwargs_list = [{}, {"num_bullets": n_bul}, {"forbidden_words": [fw]}]
        elif mode == 2:
            prompt_parts.append("Respond only with a valid JSON object inside a ```json``` block containing fields 'summary' and 'key_points'.")
            inst_ids = ["detectable_format:json_format"]
            kwargs_list = [{}]
        elif mode == 3:
            n_sent = rng.choice([3, 4])
            endp = rng.choice(end_phrases)
            prompt_parts.append(f"Write at least {n_sent} sentences and end your response with the exact phrase: {endp}")
            inst_ids = ["length_constraints:number_sentences", "startend:end_checker"]
            kwargs_list = [{"relation": "at least", "num_sentences": n_sent}, {"end_phrase": endp}]
        else:
            fw = rng.choice(forbid_bank)
            prompt_parts.append("Write your entire answer in ALL UPPERCASE letters without any commas.")
            prompt_parts.append(f"Avoid using the word '{fw}'.")
            inst_ids = ["change_case:english_uppercase", "punctuation:no_comma", "keywords:forbidden_words"]
            kwargs_list = [{}, {}, {"forbidden_words": [fw]}]

        full_prompt = " ".join(prompt_parts)
        if full_prompt[:80].lower() in test_prompts:
            full_prompt += " Keep the tone objective."
        rows.append({
            "uid": f"if_rlvr_{i:04d}",
            "task_type": "ifeval",
            "prompt": full_prompt,
            "instruction_id_list": inst_ids,
            "kwargs": kwargs_list,
        })
    _write_jsonl(out_dir / "ifeval_train_rlvr.jsonl", rows)
    return {"status": "ok", "source": "synthetic_ifeval_rlvr", "count": len(rows)}


def _prep_rlvr_pools(out_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import get_dataset_config_names, load_dataset

    res: dict[str, Any] = {}
    # 1. MATH-500 eval (200 items)
    math_test_problems: set[str] = set()
    m500_rows: list[dict[str, Any]] = []
    for repo, sp in [("HuggingFaceH4/MATH-500", "test"), ("EleutherAI/hendrycks_math", "test")]:
        try:
            if repo == "EleutherAI/hendrycks_math":
                rows_raw: list[dict[str, Any]] = []
                for cfg in get_dataset_config_names(repo)[:5]:
                    rows_raw.extend(list(load_dataset(repo, cfg, split=sp)))
            else:
                rows_raw = list(load_dataset(repo, split=sp))
            random.Random(seed).shuffle(rows_raw)
            for i, r in enumerate(rows_raw[:200]):
                prob = str(r.get("problem") or "").strip()
                sol = str(r.get("solution") or "").strip()
                ans = str(r.get("answer") or sol).strip()
                if prob and ans:
                    m500_rows.append({
                        "uid": str(r.get("unique_id") or f"m500_{i:04d}"),
                        "subject": str(r.get("subject") or r.get("type") or "math"),
                        "level": str(r.get("level") or ""),
                        "problem": prob,
                        "solution": sol,
                        "answer": ans,
                    })
                    math_test_problems.add(prob[:140].lower())
            if m500_rows:
                _write_jsonl(out_dir / "math500_test.jsonl", m500_rows)
                res["math500_test"] = {"status": "ok", "source": f"{repo}:{sp}", "count": len(m500_rows)}
                break
        except Exception as exc:
            res["math500_test"] = {"status": "failed", "error": str(exc)}

    # 2. Disjoint MATH train RLVR pool (500 items)
    m_tr_rows: list[dict[str, Any]] = []
    for repo in ("DigitalLearningGmbH/MATH-lighteval", "EleutherAI/hendrycks_math", "qwedsacf/competition_math"):
        try:
            cfgs = ["default"] if repo != "EleutherAI/hendrycks_math" else get_dataset_config_names(repo)
            pool: list[dict[str, Any]] = []
            for cfg in cfgs:
                try:
                    ds = load_dataset(repo, None if cfg == "default" else cfg, split="train")
                    pool.extend(list(ds))
                except Exception:
                    continue
            random.Random(seed + 1).shuffle(pool)
            for i, r in enumerate(pool):
                prob = str(r.get("problem") or "").strip()
                sol = str(r.get("solution") or "").strip()
                ans = str(r.get("answer") or sol).strip()
                if prob and ans and prob[:140].lower() not in math_test_problems:
                    m_tr_rows.append({
                        "uid": f"mtr_{len(m_tr_rows):04d}",
                        "subject": str(r.get("subject") or r.get("type") or "math"),
                        "problem": prob,
                        "solution": sol,
                        "answer": ans,
                    })
                if len(m_tr_rows) >= 500:
                    break
            if m_tr_rows:
                _write_jsonl(out_dir / "math_train_rlvr.jsonl", m_tr_rows)
                res["math_train_rlvr"] = {"status": "ok", "source": f"{repo}:train", "count": len(m_tr_rows)}
                break
        except Exception as exc:
            res["math_train_rlvr"] = {"status": "failed", "error": str(exc)}

    # 3. Synthetic disjoint IFEval RLVR pool (500 items)
    if_test_path = out_dir / "ifeval_test.jsonl"
    test_prompts: set[str] = set()
    if if_test_path.exists():
        for ln in if_test_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                test_prompts.add(str(json.loads(ln).get("prompt", ""))[:80].lower())
    res["ifeval_train_rlvr"] = _build_synthetic_ifeval_train(out_dir, test_prompts, seed + 2, count=500)
    return {"status": "ok" if all(v.get("status") == "ok" for v in res.values()) else "partial", **res}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated sections: models,musique,bamboogle,nq,faitheval,clasheval,abstention,verticals,pillar_d,mmlu_redux,coding,bfcl,long_context,rlvr_pools",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {x.strip() for x in args.only.split(",")} if args.only else None
    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    def _want(key: str) -> bool:
        return selected is None or key in selected

    if not args.skip_models and _want("models"):
        print("[Prep] Caching Instruct models (CPU snapshot_download)...", flush=True)
        manifest["models"] = _download_models(selected)

    if _want("musique"):
        print("[Prep] Caching MuSiQue...", flush=True)
        manifest["musique"] = _prep_musique(out_dir, args.seed)
    if _want("bamboogle"):
        print("[Prep] Caching Bamboogle...", flush=True)
        manifest["bamboogle"] = _prep_simple_qa(
            out_dir, "bamboogle", "bamboogle_test.jsonl",
            [("chiayewken/bamboogle", None, "test"), ("RUC-NLPIR/FlashRAG_datasets", "bamboogle", "test")], None, args.seed + 1,
        )
    if _want("nq"):
        print("[Prep] Caching NQ...", flush=True)
        manifest["nq"] = _prep_simple_qa(
            out_dir, "nq", "nq_val.jsonl",
            [("google-research-datasets/nq_open", None, "validation"), ("RUC-NLPIR/FlashRAG_datasets", "nq", "test")], 300, args.seed + 2,
        )
    if _want("faitheval"):
        print("[Prep] Caching FaithEval (unanswerable, inconsistent, counterfactual)...", flush=True)
        manifest["faitheval"] = {
            "unanswerable": _prep_faitheval(out_dir, "unanswerable", "Salesforce/FaithEval-unanswerable-v1.0", 200, args.seed + 3),
            "inconsistent": _prep_faitheval(out_dir, "inconsistent", "Salesforce/FaithEval-inconsistent-v1.0", 200, args.seed + 4),
            "counterfactual": _prep_faitheval(out_dir, "counterfactual", "Salesforce/FaithEval-counterfactual-v1.0", 200, args.seed + 5),
        }
    if _want("clasheval"):
        print("[Prep] Caching ClashEval...", flush=True)
        manifest["clasheval"] = _prep_clasheval(out_dir, args.seed + 6)
    if _want("abstention"):
        print("[Prep] Caching AbstentionBench / fallback...", flush=True)
        manifest["abstention"] = _prep_abstention(out_dir, args.seed + 7)
    if _want("verticals"):
        print("[Prep] Caching Vertical Domains (PubMedQA, FinanceBench, LegalBench-RAG/CUAD)...", flush=True)
        manifest["verticals"] = _prep_verticals(out_dir, args.seed + 8)
    if _want("pillar_d"):
        print("[Prep] Caching Pillar D (IFEval, ARC-Challenge, MuSR, General Instruct Replay)...", flush=True)
        manifest["pillar_d"] = _prep_pillar_d(out_dir, args.seed + 9)
    if _want("mmlu_redux"):
        print("[Prep] Caching MMLU-Redux + General Knowledge DB...", flush=True)
        manifest["mmlu_redux"] = _prep_mmlu_redux(out_dir, args.seed + 10)
    if _want("coding"):
        print("[Prep] Caching Coding (HumanEval+, MBPP test & RLVR train)...", flush=True)
        manifest["coding"] = _prep_coding(out_dir, args.seed + 11)
    if _want("bfcl"):
        print("[Prep] Caching BFCL + Tool-Use RLVR pool...", flush=True)
        manifest["bfcl"] = _prep_bfcl(out_dir, args.seed + 12)
    if _want("long_context"):
        print("[Prep] Generating Long-Context RULER Needle Suite...", flush=True)
        manifest["long_context"] = _prep_long_context(out_dir, args.seed + 13)
    if _want("rlvr_pools"):
        print("[Prep] Caching RLVR Pools (MATH-500 test/train + Synthetic IFEval)...", flush=True)
        manifest["rlvr_pools"] = _prep_rlvr_pools(out_dir, args.seed + 14)

    manifest["existing_gsm8k_dir"] = str(Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser())
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
