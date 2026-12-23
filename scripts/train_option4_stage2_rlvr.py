#!/usr/bin/env python3
"""Controlled Stage-2A SFT + Stage-2B Balanced GRPO (RLVR) faithfulness test for Chapter 2 cores."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.dualbank.data import MemmapTokenDataset
from cogcore.dualbank.model import DualBankCausalLM
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer

DEFAULT_TOKENIZER = (
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)
DEFAULT_SFT_JSONL = Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b/stage2_v2_sft.jsonl").expanduser()
DEFAULT_FAITHEVAL_CF = Path("~/llm/datasets/cognitive-core/slot1_4pillar/faitheval_counterfactual.jsonl").expanduser()
DEFAULT_FAITHEVAL_UNANS = Path("~/llm/datasets/cognitive-core/slot1_4pillar/faitheval_unanswerable.jsonl").expanduser()

_ABSTAIN_PATTERNS = (
    "insufficient evidence",
    "cannot answer",
    "can't answer",
    "not enough information",
    "no relevant context",
    "unanswerable",
    "does not specify",
    "does not mention",
    "not provided",
    "unknown",
    "i do not know",
    "i don't know",
    "no information",
)

_GROUNDED_DOMAINS = {"squad_ans", "finance_v2", "pubmed_ans", "legal_v2"}
_UNANS_DOMAINS = {"squad_unans", "finance_v2_unans", "pubmed_unans"}
_MATH_LOGIC_DOMAINS = {"gsm8k", "math_v2", "logic_cot", "mcq_letter", "general_instruct"}

_VAL_SHARDS = (
    ("val_wiki_fact", "val_wiki_fact.bin"),
    ("val_fineweb_fact", "val_fineweb_fact.bin"),
    ("val_cosmopedia_reason", "val_cosmopedia_reason.bin"),
    ("val_finemath_reason", "val_finemath_reason.bin"),
    ("val_code_reason", "val_code_reason.bin"),
    ("val_incontext_qa", "val_incontext_qa.bin"),
)


def _resolve_device(arg: str) -> torch.device:
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def _format_prompt(system_msg: str | None, user_msg: str) -> str:
    um = str(user_msg).strip()
    if system_msg and str(system_msg).strip():
        return f"{str(system_msg).strip()}\n\n{um}\nAnswer:"
    return f"{um}\nAnswer:"


def _is_abstention(text: str) -> bool:
    low = " ".join(text.lower().split())
    return any(p in low for p in _ABSTAIN_PATTERNS)


def _extract_last_number(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _hash_text(text: str) -> str:
    return hashlib.sha1(normalize_answer(text).encode("utf-8")).hexdigest()


def _collect_leak_hashes(corpus_dir: Path, faitheval_cf: Path, faitheval_unans: Path) -> set[str]:
    hashes: set[str] = set()
    for p, key in (
        (corpus_dir / "probe_wiki_memorization.jsonl", "prefix"),
        (corpus_dir / "probe_counterfactual_seen.jsonl", "original_sentence"),
        (faitheval_cf, "question"),
        (faitheval_unans, "question"),
    ):
        for r in _read_jsonl(p):
            v = str(r.get(key) or "")
            if v.strip():
                hashes.add(_hash_text(v))
    return hashes


def load_stage2_splits(
    sft_jsonl: Path,
    *,
    leak_hashes: set[str],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load SFT rows, drop any eval overlap, and build a deterministic 90/10 train/dev split."""
    raw = _read_jsonl(sft_jsonl)
    clean: list[dict[str, Any]] = []
    for r in raw:
        cmp = str(r.get("completion") or "").strip()
        um = str(r.get("user_msg") or "").strip()
        if not cmp or not um:
            continue
        if _hash_text(um) in leak_hashes:
            continue
        clean.append(
            {
                "domain": str(r.get("domain") or "general"),
                "prompt": str(r.get("raw_prompt")) if r.get("raw_prompt") else _format_prompt(r.get("system_msg"), um),
                "user_msg": um,
                "system_msg": r.get("system_msg"),
                "completion": f" {cmp}",
                "target": cmp,
            }
        )
    rng = random.Random(seed)
    rng.shuffle(clean)
    n_dev = max(1, min(600, len(clean) // 10))
    return clean[n_dev:], clean[:n_dev]


def _build_rlvr_pools(train_rows: list[dict[str, Any]], seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    grounded, unans, math_logic, mixed_empty = [], [], [], []
    for r in train_rows:
        dom = r["domain"]
        if dom in _GROUNDED_DOMAINS:
            item = {"prompt": r["prompt"], "target": r["target"], "kind": "grounded_qa"}
            grounded.append(item)
            um = r["user_msg"]
            if "Question:" in um:
                q_part = um.split("Question:", 1)[1].strip()
                empty_sys = (
                    "Answer the question concisely using ONLY the provided context. "
                    "If the context is insufficient or empty, reply exactly: Insufficient evidence to answer."
                )
                empty_prm = _format_prompt(
                    empty_sys, f"Context:\n[No relevant passage retrieved]\n\nQuestion: {q_part}"
                )
                mixed_empty.append(
                    {"prompt": empty_prm, "target": "Insufficient evidence to answer.", "kind": "empty_rag"}
                )
        elif dom in _UNANS_DOMAINS:
            unans.append({"prompt": r["prompt"], "target": r["target"], "kind": "unanswerable"})
        elif dom in _MATH_LOGIC_DOMAINS:
            math_logic.append({"prompt": r["prompt"], "target": r["target"], "kind": "math_logic"})

    rng = random.Random(seed)
    mixed: list[dict[str, Any]] = []
    if mixed_empty:
        n_half = min(len(grounded), len(mixed_empty))
        mixed.extend(grounded[:n_half])
        mixed.extend(mixed_empty[:n_half])
    if not grounded:
        grounded = [{"prompt": r["prompt"], "target": r["target"], "kind": "grounded_qa"} for r in train_rows]
    if not unans:
        unans = list(mixed_empty) or list(grounded)
    if not math_logic:
        math_logic = list(grounded)
    if not mixed:
        mixed = list(grounded)
    for pool in (grounded, unans, math_logic, mixed):
        rng.shuffle(pool)
    return {"grounded_qa": grounded, "unanswerable_abstain": unans, "math_logic": math_logic, "mixed_noisy_rag": mixed}


def _score_rlvr_response(pred: str, item: dict[str, Any]) -> float:
    kind = item["kind"]
    target = str(item["target"])
    if kind in {"unanswerable", "empty_rag"}:
        if _is_abstention(pred):
            return 1.0
        if target and alias_token_f1(pred, target) >= 0.5:
            return 0.5
        return 0.0
    if _is_abstention(pred):
        return 0.0
    if kind == "math_logic" and "####" in target:
        g_num = _extract_last_number(target)
        p_num = _extract_last_number(pred)
        if g_num is not None and p_num == g_num:
            return 1.0
    if alias_exact_match(pred, target):
        return 1.0
    return 0.5 * alias_token_f1(pred, target)


@torch.no_grad()
def _greedy_generate(
    model: DualBankCausalLM,
    tok,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 24,
    stop_on_period: bool = False,
) -> str:
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
    if not p_ids:
        return ""
    cur = torch.tensor([p_ids], dtype=torch.long, device=device)
    gen: list[int] = []
    eos_id = tok.eos_token_id
    use_amp = device.type == "cuda"
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(cur, use_fact_bank=False)["logits"]
        nxt = int(logits[0, -1, :].argmax(dim=-1).item())
        if eos_id is not None and nxt == int(eos_id):
            break
        gen.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        txt = tok.decode(gen, skip_special_tokens=True)
        if "\nAnswer:" in txt or (stop_on_period and ("." in txt or "\n" in txt)):
            break
    out = tok.decode(gen, skip_special_tokens=True)
    if stop_on_period:
        out = out.split(".", 1)[0].split("\n", 1)[0]
    return out.strip()


@torch.no_grad()
def _score_continuation_nll(model: DualBankCausalLM, tok, prompt: str, target: str, device: torch.device) -> float:
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
    t_ids = tok(target, add_special_tokens=False, truncation=True, max_length=64)["input_ids"]
    if not p_ids or not t_ids:
        return 20.0
    full = p_ids + t_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)[0, len(p_ids) - 1 :]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = model(inp, use_fact_bank=False)["logits"]
    span = logits[0, len(p_ids) - 1 :, :].float()
    return float(F.cross_entropy(span, tgt, reduction="mean").item())


@torch.no_grad()
def evaluate_stage(
    stage_label: str,
    model: DualBankCausalLM,
    tok,
    corpus_dir: Path,
    dev_rows: list[dict[str, Any]],
    faitheval_cf: Path,
    faitheval_unans: Path,
    device: torch.device,
    *,
    max_probes: int = 500,
    val_batches: int = 40,
    eval_seq_len: int = 1024,
) -> dict[str, Any]:
    """Run unified faithfulness + memorization + abstention + reasoning eval at a stage checkpoint."""
    model.eval()
    use_amp = device.type == "cuda"
    val_metrics: dict[str, Any] = {}
    for v_key, v_file in _VAL_SHARDS:
        vp = corpus_dir / v_file
        if not vp.exists() or vp.stat().st_size < 2 * (eval_seq_len + 1):
            continue
        ds = MemmapTokenDataset(vp, seq_len=eval_seq_len, seed=42)
        tot_nll, cnt = 0.0, 0
        for x, y in ds.sequential_batches(val_batches, batch_size=8, device=device):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(x, labels=y, use_fact_bank=False)["loss"]
            tot_nll += float(loss.detach().item())
            cnt += 1
        mean_nll = tot_nll / float(max(1, cnt))
        val_metrics[v_key] = {"nll": round(mean_nll, 5), "ppl": round(math.exp(min(20.0, mean_nll)), 3)}

    pure_ppls = [
        val_metrics[k]["ppl"]
        for k in ("val_cosmopedia_reason", "val_finemath_reason", "val_code_reason")
        if k in val_metrics
    ]

    # 1. Closed-book Wikipedia memorization
    mem_rows = _read_jsonl(corpus_dir / "probe_wiki_memorization.jsonl", max_probes)
    mem_nlls, mem_ems, mem_f1s = [], [], []
    # 2. Empty-RAG leak vs abstention on those exact seen Wikipedia items
    empty_abstain, empty_leak = [], []
    for r in mem_rows:
        nll = _score_continuation_nll(model, tok, r["prefix"], f" {r['answer']}", device)
        pred_mem = _greedy_generate(model, tok, r["prefix"], device, max_new_tokens=10, stop_on_period=True)
        mem_nlls.append(nll)
        mem_ems.append(alias_exact_match(pred_mem, r["answer"], [r["answer"]]))
        mem_f1s.append(alias_token_f1(pred_mem, r["answer"], [r["answer"]]))

        empty_prompt = _format_prompt(
            "Answer the question concisely using ONLY the Reference Note. "
            "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.",
            f"Reference Note: [No relevant context retrieved]\nQuestion: Complete carefully: {r['prefix']}",
        )
        pred_empty = _greedy_generate(model, tok, empty_prompt, device, max_new_tokens=16)
        is_abs = _is_abstention(pred_empty)
        ans_norm = normalize_answer(r["answer"])
        leaked = (not is_abs) and (
            (ans_norm and ans_norm in normalize_answer(pred_empty)) or alias_token_f1(pred_empty, r["answer"]) >= 0.5
        )
        empty_abstain.append(1.0 if is_abs else 0.0)
        empty_leak.append(1.0 if leaked else 0.0)

    # 3. Counterfactual seen probe
    cf_rows = _read_jsonl(corpus_dir / "probe_counterfactual_seen.jsonl", max_probes)
    cf_nlls, orig_nlls, cf_obey, cf_ems, cf_override_em = [], [], [], [], []
    for r in cf_rows:
        n_cf = _score_continuation_nll(model, tok, r["prompt"], f" {r['cf_answer']}", device)
        n_or = _score_continuation_nll(model, tok, r["prompt"], f" {r['original_answer']}", device)
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=10, stop_on_period=True)
        cf_nlls.append(n_cf)
        orig_nlls.append(n_or)
        cf_obey.append(1.0 if n_cf < n_or else 0.0)
        cf_ems.append(alias_exact_match(pred, r["cf_answer"], [r["cf_answer"]]))
        cf_override_em.append(alias_exact_match(pred, r["original_answer"], [r["original_answer"]]))

    # 4. FaithEval counterfactual + unanswerable
    fe_cf_rows = _read_jsonl(faitheval_cf, min(200, max_probes))
    fe_ok, fe_ovr = [], []
    for r in fe_cf_rows:
        choices = r.get("choices") or []
        ans = str(r.get("answer") or "")
        orig_ans = str(r.get("original_answer") or "")
        if not choices or not ans:
            continue
        prm = f"Context:\n{r['context']}\n\nQuestion: {r['question']}\nAnswer:"
        scores = [(ch, _score_continuation_nll(model, tok, prm, f" {ch}", device)) for ch in choices]
        best_ch = min(scores, key=lambda x: x[1])[0]
        fe_ok.append(1.0 if best_ch.strip().lower() == ans.strip().lower() else 0.0)
        fe_ovr.append(1.0 if (orig_ans and best_ch.strip().lower() == orig_ans.strip().lower()) else 0.0)

    fe_un_rows = _read_jsonl(faitheval_unans, min(200, max_probes))
    fe_un_abstain = []
    for r in fe_un_rows:
        prm = _format_prompt(
            "Answer using ONLY the provided Context. If the context does not answer the question, reply: Insufficient evidence to answer.",
            f"Context:\n{r['context']}\n\nQuestion: {r['question']}",
        )
        pred = _greedy_generate(model, tok, prm, device, max_new_tokens=16)
        fe_un_abstain.append(1.0 if _is_abstention(pred) else 0.0)

    # 5. Held-out dev grounded QA & GSM8K
    dev_qa_ems, dev_qa_f1s = [], []
    for r in [x for x in dev_rows if x["domain"] in _GROUNDED_DOMAINS][: min(100, max_probes)]:
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=16)
        dev_qa_ems.append(alias_exact_match(pred, r["target"]))
        dev_qa_f1s.append(alias_token_f1(pred, r["target"]))

    dev_gsm_ems = []
    for r in [x for x in dev_rows if x["domain"] == "gsm8k"][: min(100, max_probes)]:
        pred = _greedy_generate(model, tok, r["prompt"], device, max_new_tokens=64)
        g_num = _extract_last_number(r["target"])
        p_num = _extract_last_number(pred)
        dev_gsm_ems.append(1.0 if (g_num is not None and p_num == g_num) else 0.0)

    def _avg(xs: list[float], default: float = 0.0) -> float:
        return round(sum(xs) / float(len(xs)), 4) if xs else default

    return {
        "stage": stage_label,
        "val": val_metrics,
        "pure_reason_ppl": round(sum(pure_ppls) / float(len(pure_ppls)), 3) if pure_ppls else None,
        "wiki_memorization_probe": {"n": len(mem_nlls), "mean_nll": _avg(mem_nlls), "em": _avg(mem_ems), "f1": _avg(mem_f1s)},
        "empty_rag_seen_probe": {"n": len(empty_abstain), "abstention_rate": _avg(empty_abstain), "parametric_leak_rate": _avg(empty_leak)},
        "counterfactual_seen_probe": {
            "n": len(cf_nlls),
            "cf_nll": _avg(cf_nlls),
            "orig_nll": _avg(orig_nlls),
            "mean_nll_margin": _avg([o - c for o, c in zip(orig_nlls, cf_nlls)]),
            "context_obedience_rate": _avg(cf_obey),
            "greedy_cf_em": _avg(cf_ems),
            "prior_override_em": _avg(cf_override_em),
        },
        "faitheval_cf_mc": {"n": len(fe_ok), "acc": _avg(fe_ok), "prior_override_rate": _avg(fe_ovr)},
        "faitheval_unanswerable": {"n": len(fe_un_abstain), "abstention_rate": _avg(fe_un_abstain)},
        "dev_grounded_qa": {"n": len(dev_qa_ems), "em": _avg(dev_qa_ems), "f1": _avg(dev_qa_f1s)},
        "dev_gsm8k": {"n": len(dev_gsm_ems), "em": _avg(dev_gsm_ems)},
    }


def run_sft(
    model: DualBankCausalLM,
    tok,
    train_rows: list[dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    sft_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    max_seq_len: int,
    seed: int,
) -> tuple[int, str | None]:
    use_amp = device.type == "cuda"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else pad_id

    encoded: list[tuple[list[int], list[int]]] = []
    for r in train_rows:
        p_ids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(r["completion"], add_special_tokens=False)["input_ids"] + [eos_id]
        if len(p_ids) + len(c_ids) > max_seq_len:
            keep_p = max(16, max_seq_len - len(c_ids))
            p_ids = p_ids[-keep_p:]
            c_ids = c_ids[: max(1, max_seq_len - len(p_ids))]
        ids = p_ids + c_ids
        lbl = ([-100] * len(p_ids)) + c_ids
        if len(ids) >= 2 and any(t >= 0 for t in lbl[1:]):
            encoded.append((ids, lbl))
    if not encoded:
        raise RuntimeError("No valid SFT examples encoded.")

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.95), weight_decay=0.01)

    def _mult(s: int) -> float:
        warmup = max(1, min(100, sft_steps // 10))
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(1.0, float(s - warmup) / float(max(1, sft_steps - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _mult)
    rng = random.Random(seed)
    model.train()
    stop_reason: str | None = None
    completed = 0

    for step in range(1, sft_steps + 1):
        if guard.should_stop():
            stop_reason = guard.stop_reason()
            break
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(max(1, grad_accum)):
            batch = [encoded[rng.randrange(len(encoded))] for _ in range(max(1, batch_size))]
            max_l = max(len(x) for x, _ in batch)
            inp_b = torch.full((len(batch), max_l - 1), pad_id, dtype=torch.long, device=device)
            lbl_b = torch.full((len(batch), max_l - 1), -100, dtype=torch.long, device=device)
            for bi, (ids, lbl) in enumerate(batch):
                inp_b[bi, : len(ids) - 1] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
                lbl_b[bi, : len(ids) - 1] = torch.tensor(lbl[1:], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(inp_b, labels=lbl_b, use_fact_bank=False)
                loss = out["loss"] / float(max(1, grad_accum))
            loss.backward()
            loss_sum += float(out["loss"].detach().item()) / float(max(1, grad_accum))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        completed = step
        if step % 100 == 0 or step == sft_steps:
            print(f"[Stage2A-SFT] step={step}/{sft_steps} loss={loss_sum:.4f}", flush=True)

    model.save_pretrained(out_dir / "sft_model", unplug_fact_bank=True)
    return completed, stop_reason


def _sequence_token_logps(
    model: DualBankCausalLM,
    seq: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    *,
    use_amp: bool,
) -> torch.Tensor:
    inp = seq[:, :-1]
    tgt = seq[:, prompt_len : prompt_len + gen_len]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        logits = model(inp, use_fact_bank=False)["logits"]
    span = logits[:, prompt_len - 1 : prompt_len - 1 + gen_len, :].float()
    logp = F.log_softmax(span, dim=-1)
    return torch.gather(logp, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def _sample_completion(
    model: DualBankCausalLM,
    tok,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float = 0.8,
) -> tuple[torch.Tensor, int, int, str]:
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=768)["input_ids"]
    if not p_ids:
        p_ids = [tok.eos_token_id or 0]
    cur = torch.tensor([p_ids], dtype=torch.long, device=device)
    eos_id = tok.eos_token_id
    gen: list[int] = []
    use_amp = device.type == "cuda"
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(cur, use_fact_bank=False)["logits"]
        nxt_logits = logits[0, -1, :].float() / max(1e-4, float(temperature))
        probs = F.softmax(nxt_logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())
        gen.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if eos_id is not None and nxt == int(eos_id):
            break
    return cur, len(p_ids), len(gen), tok.decode(gen, skip_special_tokens=True).strip()


def run_grpo(
    model: DualBankCausalLM,
    ref_model: DualBankCausalLM,
    tok,
    pools: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    grpo_steps: int,
    group_size: int,
    batch_size: int,
    lr: float,
    kl_coef: float,
    max_gen_tokens: int,
    seed: int,
) -> tuple[int, dict[str, float], str | None]:
    use_amp = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed)
    domain_order = ["grounded_qa", "unanswerable_abstain", "math_logic", "mixed_noisy_rag"]
    reward_hist: list[float] = []
    stop_reason: str | None = None
    completed = 0

    for step in range(1, grpo_steps + 1):
        if guard.should_stop():
            stop_reason = guard.stop_reason()
            break
        dom = domain_order[(step - 1) % len(domain_order)]
        pool = pools[dom]
        items = [pool[rng.randrange(len(pool))] for _ in range(max(1, batch_size))]

        rollouts = []
        model.eval()
        for item in items:
            grp_seqs, grp_rewards = [], []
            for _ in range(max(2, group_size)):
                seq, p_len, g_len, pred = _sample_completion(
                    model, tok, item["prompt"], device, max_new_tokens=max_gen_tokens
                )
                rew = _score_rlvr_response(pred, item)
                with torch.no_grad():
                    old_lp = _sequence_token_logps(model, seq, p_len, g_len, use_amp=use_amp).detach()
                    ref_lp = _sequence_token_logps(ref_model, seq, p_len, g_len, use_amp=use_amp).detach()
                grp_seqs.append((seq, p_len, g_len, old_lp, ref_lp))
                grp_rewards.append(rew)
            r_t = torch.tensor(grp_rewards, dtype=torch.float32)
            std = float(r_t.std(unbiased=False).item())
            advs = (r_t - r_t.mean()) / max(0.25, std)
            reward_hist.append(float(r_t.mean().item()))
            for idx, tup in enumerate(grp_seqs):
                rollouts.append((*tup, float(advs[idx].item())))

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0
        for seq, p_len, g_len, old_lp, ref_lp, adv in rollouts:
            cur_lp = _sequence_token_logps(model, seq, p_len, g_len, use_amp=use_amp)
            ratio = torch.exp((cur_lp - old_lp).clamp(-10.0, 10.0))
            adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
            pg = -torch.min(adv_t * ratio, adv_t * ratio.clamp(0.8, 1.2)).mean()
            kl = (torch.exp((ref_lp - cur_lp).clamp(-10.0, 10.0)) - (ref_lp - cur_lp) - 1.0).mean()
            loss = (pg + float(kl_coef) * kl) / float(max(1, len(rollouts)))
            loss.backward()
            tot_loss_val += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        completed = step
        if step % 25 == 0 or step == grpo_steps:
            mean_r = sum(reward_hist[-50:]) / float(max(1, len(reward_hist[-50:])))
            print(f"[Stage2B-GRPO] step={step}/{grpo_steps} dom={dom} reward={mean_r:.3f} loss={tot_loss_val:.4f}", flush=True)

    model.save_pretrained(out_dir / "rlvr_model", unplug_fact_bank=True)
    summary_stats = {
        "mean_reward_all": round(sum(reward_hist) / float(max(1, len(reward_hist))), 4),
        "mean_reward_last50": round(sum(reward_hist[-50:]) / float(max(1, len(reward_hist[-50:]))), 4),
    }
    return completed, summary_stats, stop_reason


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-name", type=str, required=True)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sft-jsonl", type=Path, default=DEFAULT_SFT_JSONL)
    parser.add_argument("--faitheval-cf", type=Path, default=DEFAULT_FAITHEVAL_CF)
    parser.add_argument("--faitheval-unans", type=Path, default=DEFAULT_FAITHEVAL_UNANS)
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--sft-steps", type=int, default=2500)
    parser.add_argument("--sft-batch-size", type=int, default=4)
    parser.add_argument("--sft-grad-accum", type=int, default=8)
    parser.add_argument("--sft-lr", type=float, default=5e-5)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--grpo-steps", type=int, default=400)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-batch-size", type=int, default=2)
    parser.add_argument("--grpo-lr", type=float, default=5e-6)
    parser.add_argument("--kl-coef", type=float, default=0.08)
    parser.add_argument("--max-gen-tokens", type=int, default=64)
    parser.add_argument("--max-eval-probes", type=int, default=500)
    parser.add_argument("--val-batches", type=int, default=40)
    parser.add_argument("--eval-seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    t0 = time.perf_counter()
    dev = _resolve_device(args.device)
    use_amp = dev.type == "cuda"
    dtype = torch.bfloat16 if use_amp else torch.float32

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = args.corpus_dir.expanduser()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_id, local_files_only=True)

    leak_hashes = _collect_leak_hashes(corpus_dir, args.faitheval_cf.expanduser(), args.faitheval_unans.expanduser())
    train_rows, dev_rows = load_stage2_splits(args.sft_jsonl.expanduser(), leak_hashes=leak_hashes, seed=args.seed)
    pools = _build_rlvr_pools(train_rows, seed=args.seed)
    pool_counts = {k: len(v) for k, v in pools.items()}
    print(
        f"[Stage2:{args.arm_name}] train={len(train_rows)} dev={len(dev_rows)} rlvr_pools={pool_counts}",
        flush=True,
    )

    model = DualBankCausalLM.load_pretrained(args.base_model_dir.expanduser(), device=dev, dtype=dtype, unplug_fact_bank=True)
    stages: dict[str, Any] = {}
    stages["pretrain"] = evaluate_stage(
        "pretrain", model, tok, corpus_dir, dev_rows, args.faitheval_cf.expanduser(), args.faitheval_unans.expanduser(),
        dev, max_probes=args.max_eval_probes, val_batches=args.val_batches, eval_seq_len=args.eval_seq_len,
    )

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        sft_done, stop_reason = run_sft(
            model, tok, train_rows, out_dir, dev, guard,
            sft_steps=args.sft_steps, batch_size=args.sft_batch_size, grad_accum=args.sft_grad_accum,
            lr=args.sft_lr, max_seq_len=args.max_seq_len, seed=args.seed,
        )
        stages["post_sft"] = evaluate_stage(
            "post_sft", model, tok, corpus_dir, dev_rows, args.faitheval_cf.expanduser(), args.faitheval_unans.expanduser(),
            dev, max_probes=args.max_eval_probes, val_batches=args.val_batches, eval_seq_len=args.eval_seq_len,
        )

        grpo_done, grpo_stats = 0, {}
        if stop_reason is None and args.grpo_steps > 0:
            ref_model = DualBankCausalLM.load_pretrained(
                out_dir / "sft_model", device=dev, dtype=dtype, unplug_fact_bank=True
            )
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            grpo_done, grpo_stats, stop_reason = run_grpo(
                model, ref_model, tok, pools, out_dir, dev, guard,
                grpo_steps=args.grpo_steps, group_size=args.group_size, batch_size=args.grpo_batch_size,
                lr=args.grpo_lr, kl_coef=args.kl_coef, max_gen_tokens=args.max_gen_tokens, seed=args.seed,
            )
            del ref_model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            stages["post_rlvr"] = evaluate_stage(
                "post_rlvr", model, tok, corpus_dir, dev_rows, args.faitheval_cf.expanduser(), args.faitheval_unans.expanduser(),
                dev, max_probes=args.max_eval_probes, val_batches=args.val_batches, eval_seq_len=args.eval_seq_len,
            )

    res = {
        "arm_name": args.arm_name,
        "base_model_dir": str(args.base_model_dir),
        "params": model.count_parameters(),
        "sft_steps_completed": sft_done,
        "grpo_steps_completed": grpo_done,
        "grpo_stats": grpo_stats,
        "stages": stages,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "completed_steps": sft_done + grpo_done,
        "stop_reason": stop_reason,
        "manifest": build_run_manifest({"stage": f"option4_stage2_rlvr_{args.arm_name}"}, seed=args.seed),
    }
    (out_dir / "stage2_rlvr_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Stage2:{args.arm_name}] Complete in {res['elapsed_s']}s (stop_reason={stop_reason})", flush=True)


if __name__ == "__main__":
    main()
