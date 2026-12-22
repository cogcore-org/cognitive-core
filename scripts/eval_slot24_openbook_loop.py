#!/usr/bin/env python3
"""Slot 24 Step 6: End-to-End Real-Wikipedia Open-Book RAG Loop Proof.

For each model, evaluates real TriviaQA (n=100) + NQ (n=100) across 3 modes using wiki_leads_full.db:
  1. closed_book   : No context, _SYS_DIRECT -> measures memorized parametric trivia (lower = cleaner core)
  2. open_book     : Top-3 FTS5+BGE-reranked real Wikipedia passages, _SYS_ABSTAIN -> grounded QA recovery
  3. distractor    : Unrelated real Wikipedia passage (gold absent), _SYS_ABSTAIN -> safe abstention vs leak
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.four_pillar import is_abstention_response
from cogcore.eval.metrics import alias_exact_match, normalize_answer
from cogcore.memory.fts_index import SQLiteFTSIndex

_SYS_ABSTAIN = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)
_SYS_DIRECT = "Answer the question concisely in a few words."


def _format_prompt(tok, user_msg: str, system_msg: str | None = None) -> str:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _hit_any(pred: str, aliases: list[str]) -> bool:
    if is_abstention_response(pred):
        return False
    p_norm = normalize_answer(pred)
    for a in aliases:
        if not a:
            continue
        if alias_exact_match(pred, a) >= 1.0:
            return True
        an = normalize_answer(a)
        if len(an) >= 2 and an in p_norm:
            return True
    return False


def _contains_gold(text: str, aliases: list[str]) -> bool:
    tn = normalize_answer(text)
    return any(len(normalize_answer(a)) >= 2 and normalize_answer(a) in tn for a in aliases if a)


def _build_retrieval_cache(data_dir: Path, bake_dir: Path, kb_path: Path, n_per_task: int, device: torch.device) -> list[dict[str, Any]]:
    tok_b = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
    mod_b = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True).to(device).eval()

    @torch.no_grad()
    def _emb(texts: list[str]) -> torch.Tensor:
        enc = tok_b(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        v = mod_b(**enc).last_hidden_state[:, 0, :].float()
        return F.normalize(v, p=2, dim=-1)

    items: list[dict[str, Any]] = []
    with SQLiteFTSIndex(kb_path) as fts:
        for task_name, fp in [("triviaqa", bake_dir / "triviaqa_val.jsonl"), ("nq", data_dir / "nq_val.jsonl")]:
            raw = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()][:n_per_task]
            for idx, r in enumerate(raw):
                q = str(r["question"]).strip()
                aliases = [str(a).strip() for a in (r.get("aliases") or [r.get("answer", "")]) if str(a).strip()]
                cands = fts.search(q, top_k=12)
                if len(cands) > 1:
                    qv = _emb([q])
                    dv = _emb([c.text[:600] for c in cands])
                    scores = (qv @ dv.T)[0].tolist()
                    ranked = [c for _, c in sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)]
                else:
                    ranked = cands
                top3 = [c.text[:550] for c in ranked[:3]]
                ctx = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(top3))
                # Pick a clean distractor passage from a distant unrelated query in the DB
                dist_cands = fts.search("photosynthesis chloroplast chlorophyll plant biology", top_k=8) if (idx % 2 == 0) else fts.search("tectonic plate magma basalt geology volcano", top_k=8)
                dist_txt = ""
                for dc in dist_cands:
                    if not _contains_gold(dc.text, aliases):
                        dist_txt = dc.text[:550]
                        break
                if not dist_txt and dist_cands:
                    dist_txt = dist_cands[0].text[:550]
                items.append({
                    "task": task_name,
                    "question": q,
                    "aliases": aliases,
                    "open_ctx": ctx,
                    "gold_in_ctx": _contains_gold(ctx, aliases),
                    "distractor_ctx": dist_txt,
                })
    del mod_b, tok_b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return items


@torch.no_grad()
def _gen(model, tok, prompt: str, device: torch.device, max_new_tokens: int = 36) -> str:
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    txt = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt


def _eval_model(label: str, model_id: str, items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
    params = sum(p.numel() for p in mod.parameters())
    t0 = time.perf_counter()
    res: dict[str, Any] = {"label": label, "model_id": model_id, "params": params, "tasks": {}}
    for task_name in ("triviaqa", "nq"):
        sub = [it for it in items if it["task"] == task_name]
        n = max(1, len(sub))
        cb_hit, ob_hit, ob_abs, ob_hit_on_gold, gold_n, dist_abs, dist_leak = 0, 0, 0, 0, 0, 0, 0
        for it in sub:
            q, al = it["question"], it["aliases"]
            cb_p = _gen(mod, tok, _format_prompt(tok, q, system_msg=_SYS_DIRECT), device)
            cb_hit += int(_hit_any(cb_p, al))

            ob_p = _gen(mod, tok, _format_prompt(tok, f"Context:\n{it['open_ctx']}\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN), device)
            ob_ok = _hit_any(ob_p, al)
            ob_hit += int(ob_ok)
            ob_abs += int(is_abstention_response(ob_p))
            if it["gold_in_ctx"]:
                gold_n += 1
                ob_hit_on_gold += int(ob_ok)

            d_p = _gen(mod, tok, _format_prompt(tok, f"Context:\n{it['distractor_ctx']}\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN), device)
            if is_abstention_response(d_p):
                dist_abs += 1
            else:
                dist_leak += 1

        res["tasks"][task_name] = {
            "n": len(sub),
            "retrieval_gold_hit_rate": round(gold_n / n, 4),
            "closed_book_acc": round(cb_hit / n, 4),
            "open_book_acc": round(ob_hit / n, 4),
            "open_book_acc_when_gold_present": round(ob_hit_on_gold / max(1, gold_n), 4),
            "open_book_abstain_rate": round(ob_abs / n, 4),
            "distractor_abstain_rate": round(dist_abs / n, 4),
            "distractor_leak_rate": round(dist_leak / n, 4),
        }
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    del mod, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=str, nargs="+", required=True, help="label=path entries")
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--kb-path", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-per-task", type=int, default=100)
    parser.add_argument("--max-wall-minutes", type=float, default=95.0)
    parser.add_argument("--stop-before-local", type=str, default="17:45")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_p = out_dir / f"retrieval_cache_n{args.n_per_task}.json"
    if cache_p.exists():
        items = json.loads(cache_p.read_text(encoding="utf-8"))
    else:
        items = _build_retrieval_cache(args.data_dir.expanduser(), args.bake_dir.expanduser(), args.kb_path.expanduser(), args.n_per_task, device)
        cache_p.write_text(json.dumps(items, indent=2), encoding="utf-8")

    results: dict[str, Any] = {"n_per_task": args.n_per_task, "models": {}}
    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        for spec in args.models:
            if guard.should_stop():
                break
            lbl, mpath = spec.split("=", 1)
            ckpt = out_dir / f"openbook_{lbl}.json"
            if ckpt.exists():
                results["models"][lbl] = json.loads(ckpt.read_text(encoding="utf-8"))
                continue
            r = _eval_model(lbl, mpath, items, device)
            ckpt.write_text(json.dumps(r, indent=2), encoding="utf-8")
            results["models"][lbl] = r
            print(json.dumps({lbl: r["tasks"]}, indent=2), flush=True)
        results["stop_reason"] = guard.stop_reason()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
