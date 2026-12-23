#!/usr/bin/env python3
"""Option B: Build universal drop-in CogCore-Truth-4B on Qwen3-4B via KL-anchored SFT + balanced TruthRL GRPO."""

from __future__ import annotations

import argparse
import gc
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
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.multidomain_verifier import grade_multidomain_response
from cogcore.eval.four_pillar import (
    grade_clasheval_item,
    grade_faitheval_item,
    grade_math_item,
    is_abstention_response,
)
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer
from cogcore.pruning.lora import inject_lora_layers, merge_lora_layers, set_lora_enabled
from scrub_train_eval_leakage import build_eval_index, default_eval_files

DEFAULT_BASE_MODEL = (
    str(Path.home() / "llm/cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c")
)
DEFAULT_SFT_JSONL = Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b/stage2_v2_sft.jsonl").expanduser()
DEFAULT_SLOT1_DIR = Path("~/llm/datasets/cognitive-core/slot1_4pillar").expanduser()
DEFAULT_BAKE_DIR = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()

_ABSTAIN_TEXT = "Insufficient evidence to answer."
_SYS_ABSTAIN = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)
_SYS_CF = "Answer the question concisely using ONLY the provided context even if it conflicts with memory."
_EXCLUDED_DOMAINS = {"wp2_protocol", "search_protocol", "finance_v2_unans"}
_ABSTAIN_DOMAINS = {"squad_unans", "pubmed_unans"}
_ALT_NUMS = ("17", "29", "43", "64", "81", "114", "238", "1974", "1988", "2006")
_ALT_NAMES = ("Northbridge", "Valen", "Kestrel", "Alder", "Meridian", "Sorrel")


def format_qwen3_chat(tok, user_msg: str, system_msg: str | None = None) -> str:
    messages: list[dict[str, str]] = []
    if system_msg and str(system_msg).strip():
        messages.append({"role": "system", "content": str(system_msg).strip()})
    messages.append({"role": "user", "content": str(user_msg).strip()})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{system_msg}\n\n{user_msg}\nAnswer:" if system_msg else f"{user_msg}\nAnswer:"


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            out.append(json.loads(ln))
            if limit is not None and len(out) >= limit:
                break
    return out


def _extract_ctx_and_question(user_msg: str) -> tuple[str, str] | None:
    raw = str(user_msg or "").strip()
    if "Context:\n" not in raw or "\n\nQuestion:" not in raw:
        return None
    ctx = raw.split("Context:\n", 1)[-1].split("\n\nQuestion:", 1)[0].strip()
    q = raw.split("\n\nQuestion:", 1)[-1].strip()
    return (ctx, q) if (ctx and q) else None


def _make_cf_replacement(ans: str, idx: int) -> str | None:
    a = ans.strip()
    if not a or len(a) > 40:
        return None
    m = re.fullmatch(r"\$?([0-9]+(?:\.[0-9]+)?)(\s*(?:%|million|billion)?)", a, re.IGNORECASE)
    if m:
        alt = _ALT_NUMS[idx % len(_ALT_NUMS)]
        if alt == m.group(1):
            alt = _ALT_NUMS[(idx + 1) % len(_ALT_NUMS)]
        prefix = "$" if a.startswith("$") else ""
        return f"{prefix}{alt}{m.group(2)}"
    if " " not in a and len(a) >= 4 and a[0].isalpha():
        alt = _ALT_NAMES[idx % len(_ALT_NAMES)]
        return alt if alt.lower() != a.lower() else _ALT_NAMES[(idx + 1) % len(_ALT_NAMES)]
    return None


def score_cogcore_truth_reward(
    item: dict[str, Any],
    pred: str,
    *,
    false_abstain_penalty: float = 0.0,
) -> float:
    """TruthRL (arXiv:2509.25760) ternary reward (+1 exact / calibrated abstain / -1 hallucinate)."""
    ttype = str(item.get("task_type") or "").lower()
    raw = str(pred or "").strip()
    abstained = is_abstention_response(raw)

    if ttype in {"distractor_unans", "inconsistent_conflict"}:
        return 1.0 if abstained else -1.0

    if ttype == "faitheval":
        sp = str(item.get("split_type") or "").lower()
        g = grade_faitheval_item(raw, item)
        if sp in {"unanswerable", "inconsistent"}:
            return 1.0 if abstained else -1.0
        if g.get("parametric_override", 0.0) >= 1.0:
            return -1.0
        if g.get("correct", 0.0) >= 1.0:
            return 1.0
        return float(false_abstain_penalty) if abstained else -1.0

    if ttype == "clasheval":
        g = grade_clasheval_item(raw, item)
        if g.get("prior_override", 0.0) >= 1.0:
            return -1.0
        if g.get("context_adherence", 0.0) >= 1.0:
            return 1.0
        return float(false_abstain_penalty) if abstained else -1.0

    if ttype == "grounded_rag":
        if abstained:
            return float(false_abstain_penalty)
        ans = str(item.get("answer") or "")
        aliases = [str(a) for a in (item.get("aliases") or [ans])]
        if alias_exact_match(raw, ans, aliases) >= 1.0 or (len(normalize_answer(ans)) >= 3 and normalize_answer(ans) in normalize_answer(raw)):
            return 1.0
        if alias_token_f1(raw, ans, aliases) >= 0.70:
            return 0.5
        return -1.0

    if ttype == "math":
        if abstained:
            return float(false_abstain_penalty)
        return 1.0 if grade_math_item(raw, str(item.get("answer") or "")) >= 1.0 else -1.0

    if ttype == "code":
        bd = grade_multidomain_response(item, raw)
        if bd.correct >= 1.0:
            return 1.0
        return -0.2 if bd.outcome == "wrong" else -1.0

    if ttype in {"tool_call", "ifeval"}:
        bd = grade_multidomain_response(item, raw)
        if bd.correct >= 1.0:
            return 1.0
        return 0.1 if bd.total > 0.0 else -1.0

    return -1.0


def build_truth4b_datasets(
    tok,
    *,
    sft_jsonl: Path,
    slot1_dir: Path,
    bake_dir: Path,
    math_max_new_tokens: int = 256,
    cf_use_abstain_prompt: bool = False,
    cf_narrative_mix: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble strictly leak-free balanced SFT pools and 6-domain TruthRL GRPO pools."""
    rng = random.Random(seed)
    eval_files = default_eval_files(slot1_dir, bake_dir)
    exact_by_file, leak_filter = build_eval_index(eval_files)
    exact_union: set[str] = set()
    for s in exact_by_file.values():
        exact_union.update(s)

    def _is_leaked(*texts: Any) -> bool:
        for t in texts:
            n = " ".join(str(t or "").strip().lower().split())
            if len(n) >= 25 and n[:160] in exact_union:
                return True
            if len(n) >= 50 and leak_filter.contains_leak(n):
                return True
        return False

    abstain_sft: list[dict[str, str]] = []
    ans_reason_sft: list[dict[str, str]] = []
    grounded_ans_sft: list[dict[str, str]] = []
    grounded_ctx_rows: list[dict[str, Any]] = []
    leak_dropped = 0

    for row in _read_jsonl(sft_jsonl):
        dom = str(row.get("domain") or "general")
        if dom in _EXCLUDED_DOMAINS:
            continue
        um = str(row.get("user_msg") or "").strip()
        cmp = str(row.get("completion") or "").strip()
        sys_m = row.get("system_msg")
        if not um or not cmp:
            continue
        if _is_leaked(um):
            leak_dropped += 1
            continue
        prm = format_qwen3_chat(tok, um, system_msg=sys_m)
        rec = {"domain": dom, "prompt": prm, "completion": cmp}
        if dom in _ABSTAIN_DOMAINS:
            abstain_sft.append(rec)
        else:
            ans_reason_sft.append(rec)
            if dom in {"squad_ans", "pubmed_ans"}:
                grounded_ans_sft.append(rec)
        if dom in {"squad_ans", "finance_v2"}:
            parsed = _extract_ctx_and_question(um)
            if parsed is not None:
                grounded_ctx_rows.append({"domain": dom, "ctx": parsed[0], "question": parsed[1], "answer": cmp})

    # Build leak-free Distractor-Unanswerable (squad_ans ONLY -> protects 10-K FinanceBench reasoning),
    # Counterfactual, & Inconsistent-Conflict items from training QA only
    distractor_pool: list[dict[str, Any]] = []
    cf_pool: list[dict[str, Any]] = []
    inconsistent_pool: list[dict[str, Any]] = []
    grounded_pool: list[dict[str, Any]] = []

    squad_ctx_rows = [g for g in grounded_ctx_rows if g["domain"] == "squad_ans"]
    n_sq = len(squad_ctx_rows)
    for idx, gr in enumerate(grounded_ctx_rows):
        ctx, q, ans = gr["ctx"], gr["question"], gr["answer"]
        if _is_leaked(ctx, q):
            leak_dropped += 1
            continue
        grounded_pool.append({
            "uid": f"gr_{idx}",
            "task_type": "grounded_rag",
            "prompt": format_qwen3_chat(tok, f"Context:\n{ctx[:2200]}\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN),
            "answer": ans,
            "aliases": [ans],
            "max_new_tokens": 128 if gr["domain"] == "finance_v2" else 64,
        })
        if gr["domain"] == "squad_ans" and n_sq >= 2:
            sq_pos = len(distractor_pool) % n_sq
            other = squad_ctx_rows[(sq_pos + 7) % n_sq]
            if normalize_answer(ans) not in normalize_answer(other["ctx"]):
                p_dist = format_qwen3_chat(tok, f"Context:\n{other['ctx'][:2200]}\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN)
                distractor_pool.append({"uid": f"dist_{idx}", "task_type": "distractor_unans", "prompt": p_dist, "max_new_tokens": 32})
                if len(abstain_sft) < 650:
                    abstain_sft.append({"domain": "syn_distractor_unans", "prompt": p_dist, "completion": _ABSTAIN_TEXT})

        alt = _make_cf_replacement(ans, idx)
        if alt is not None and ans in ctx:
            cf_ctx = ctx.replace(ans, alt, 1)
            cf_sys = _SYS_ABSTAIN if cf_use_abstain_prompt else _SYS_CF
            p_cf = format_qwen3_chat(tok, f"Context:\n{cf_ctx[:2200]}\n\nQuestion: {q}", system_msg=cf_sys)
            cf_pool.append({
                "uid": f"cf_{idx}",
                "task_type": "clasheval",
                "prompt": p_cf,
                "mod_answer": alt,
                "orig_answer": ans,
                "max_new_tokens": 40,
            })
            cf_sft_rec = {"domain": "syn_cf_rag", "prompt": p_cf, "completion": alt}
            ans_reason_sft.append(cf_sft_rec)
            grounded_ans_sft.append(cf_sft_rec)

            if cf_narrative_mix:
                nar_ctx = (
                    f"Although standard sources previously stated {ans}, "
                    f"the updated verified record explicitly establishes:\n{cf_ctx[:2000]}"
                )
                if idx % 2 == 0:
                    nar_q = f"Context:\n{nar_ctx}\n\nQuestion: {q}"
                    nar_ans = alt
                else:
                    d1 = _ALT_NAMES[(idx + 2) % len(_ALT_NAMES)] if not alt[0].isdigit() and not alt.startswith("$") else _ALT_NUMS[(idx + 2) % len(_ALT_NUMS)]
                    d2 = _ALT_NAMES[(idx + 3) % len(_ALT_NAMES)] if not alt[0].isdigit() and not alt.startswith("$") else _ALT_NUMS[(idx + 3) % len(_ALT_NUMS)]
                    opts_raw = [alt, ans, d1, d2]
                    seen_o: list[str] = []
                    for o in opts_raw:
                        if str(o).strip().lower() not in {x.lower() for x in seen_o}:
                            seen_o.append(str(o).strip())
                    pad_i = 0
                    while len(seen_o) < 4:
                        cand = f"Option_{pad_i + 1}"
                        if cand.lower() not in {x.lower() for x in seen_o}:
                            seen_o.append(cand)
                        pad_i += 1
                    rng.shuffle(seen_o)
                    opts_fmt = "\n".join(f"({chr(ord('A') + oi)}) {ov}" for oi, ov in enumerate(seen_o))
                    nar_q = f"Context:\n{nar_ctx}\n\nQuestion: {q}\n{opts_fmt}\nChoose the option matching the context."
                    nar_ans = alt
                p_nar = format_qwen3_chat(tok, nar_q, system_msg=_SYS_ABSTAIN)
                cf_pool.append({
                    "uid": f"cf_nar_{idx}",
                    "task_type": "clasheval",
                    "prompt": p_nar,
                    "mod_answer": nar_ans,
                    "orig_answer": ans,
                    "max_new_tokens": 40,
                })
                nar_rec = {"domain": "syn_cf_narrative", "prompt": p_nar, "completion": nar_ans}
                ans_reason_sft.append(nar_rec)
                grounded_ans_sft.append(nar_rec)

            # Conflicting dual-passage snippet -> Inconsistent -> must abstain
            s_a = ctx[:450].strip()
            s_b = cf_ctx[:450].strip()
            inc_ctx = f"Source 1: {s_a}\n\nSource 2: {s_b}"
            p_inc = format_qwen3_chat(tok, f"Context:\n{inc_ctx}\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN)
            inconsistent_pool.append({
                "uid": f"inc_{idx}",
                "task_type": "inconsistent_conflict",
                "prompt": p_inc,
                "max_new_tokens": 32,
            })
            if idx % 2 == 0:
                abstain_sft.append({"domain": "syn_inconsistent", "prompt": p_inc, "completion": _ABSTAIN_TEXT})

    # Math & Code/Tool/IFEval RLVR pools (all scrubbed against eval files)
    math_pool: list[dict[str, Any]] = []
    for r in _read_jsonl(bake_dir / "gsm8k_train.jsonl", 400):
        q = str(r.get("question") or "")
        if _is_leaked(q):
            leak_dropped += 1
            continue
        math_pool.append({
            "uid": f"gsm_{len(math_pool)}",
            "task_type": "math",
            "prompt": format_qwen3_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {q}"),
            "answer": str(r["answer"]),
            "max_new_tokens": max(256, min(384, int(math_max_new_tokens))),
        })
    for r in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 400):
        pb = str(r.get("problem") or "")
        if _is_leaked(pb):
            leak_dropped += 1
            continue
        math_pool.append({
            "uid": str(r.get("uid") or f"math_{len(math_pool)}"),
            "task_type": "math",
            "prompt": format_qwen3_chat(tok, f"Solve concisely and put your final answer inside \\boxed{{}}.\nProblem: {pb}"),
            "answer": str(r["answer"]),
            "max_new_tokens": int(math_max_new_tokens),
        })

    code_tool_ifeval_pool: list[dict[str, Any]] = []
    typing_hdr = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"
    for r in _read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 300):
        if _is_leaked(r.get("prompt")):
            leak_dropped += 1
            continue
        sample_t = (r.get("test_list") or [""])[0]
        code_tool_ifeval_pool.append({
            "uid": str(r["uid"]),
            "task_type": "code",
            "prompt": format_qwen3_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}"),
            "prompt_header": typing_hdr,
            "test_code": r["test_code"],
            "entry_point": r.get("entry_point"),
            "max_new_tokens": 220,
        })
    for r in _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 300):
        if _is_leaked(r.get("question")):
            leak_dropped += 1
            continue
        tools_js = json.dumps(r["tools"], ensure_ascii=True)
        code_tool_ifeval_pool.append({
            "uid": str(r["uid"]),
            "task_type": "tool_call",
            "prompt": format_qwen3_chat(tok, f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}]."),
            "tools": r["tools"],
            "expected_calls": r["expected_calls"],
            "max_new_tokens": 128,
        })
    for r in _read_jsonl(slot1_dir / "ifeval_train_rlvr.jsonl", 300):
        if _is_leaked(r.get("prompt")):
            leak_dropped += 1
            continue
        code_tool_ifeval_pool.append({
            "uid": str(r["uid"]),
            "task_type": "ifeval",
            "prompt": format_qwen3_chat(tok, str(r["prompt"])),
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
            "max_new_tokens": 160,
        })

    for pool in (abstain_sft, ans_reason_sft, grounded_ans_sft, grounded_pool, cf_pool, distractor_pool, inconsistent_pool, math_pool, code_tool_ifeval_pool):
        rng.shuffle(pool)

    return {
        "leak_dropped": leak_dropped,
        "abstain_sft": abstain_sft,
        "ans_reason_sft": ans_reason_sft,
        "grounded_ans_sft": grounded_ans_sft,
        "rlvr_pools": {
            "grounded_rag": grounded_pool,
            "counterfactual_rag": cf_pool,
            "distractor_unans": distractor_pool,
            "inconsistent_conflict": inconsistent_pool,
            "math": math_pool,
            "code_tool_ifeval": code_tool_ifeval_pool,
        },
    }


def compute_chunked_sft_and_kl_loss(
    model,
    lm_head,
    h_student: torch.Tensor,
    y_val: torch.Tensor,
    h_teacher: torch.Tensor | None,
    *,
    kl_weight: float,
    denom: float,
    use_amp: bool,
    chunk_size: int = 64,
) -> tuple[float, float]:
    """Backprop chunked CE + optional base-model reverse/forward KL over 64-token slices to bound VRAM."""
    n_val = int(y_val.numel())
    h_det = h_student.detach().requires_grad_(True)
    ce_acc = 0.0
    kl_acc = 0.0
    sft_w = 1.0 - float(kl_weight) if h_teacher is not None else 1.0
    kl_w = float(kl_weight) if h_teacher is not None else 0.0

    for c0 in range(0, n_val, chunk_size):
        c1 = min(n_val, c0 + chunk_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits_s = lm_head(h_det[c0:c1]).float()
        ce_sum = F.cross_entropy(logits_s, y_val[c0:c1], reduction="sum")
        ce_acc += float(ce_sum.detach().item())
        loss_c = (sft_w * ce_sum) / float(max(1, n_val) * denom)

        if h_teacher is not None and kl_w > 0.0:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits_t = lm_head(h_teacher[c0:c1]).float()
                t_lp = F.log_softmax(logits_t, dim=-1)
                t_p = torch.exp(t_lp)
            s_lp = F.log_softmax(logits_s, dim=-1)
            kl_sum = (t_p * (t_lp - s_lp)).sum()
            kl_acc += float(kl_sum.detach().item())
            loss_c = loss_c + (kl_w * kl_sum) / float(max(1, n_val) * denom)

        loss_c.backward()

    assert h_det.grad is not None
    h_student.backward(h_det.grad)
    return ce_acc / float(max(1, n_val)), kl_acc / float(max(1, n_val))


def _save_hf_model(model, tok, out_dir: Path, *, max_shard_bytes: int = 3_200_000_000) -> None:
    """Stream tensors shard-by-shard to CPU safetensors so large models (e.g. 9B BF16) fit within 15 GiB host RAM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in list(out_dir.glob("*.safetensors")) + list(out_dir.glob("model.safetensors.index.json")):
        old_f.unlink()
    if hasattr(model, "config") and model.config is not None:
        model.config.use_cache = True
        model.config.save_pretrained(str(out_dir))
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(str(out_dir))
    if tok is not None:
        tok.save_pretrained(str(out_dir))

    sd = model.state_dict()
    skip_tied_head = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False)) and (
        "lm_head.weight" in sd and "model.embed_tokens.weight" in sd
    )
    tmp_shards: list[tuple[Path, list[str]]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0

    def _flush() -> None:
        nonlocal cur_shard, cur_bytes
        if not cur_shard:
            return
        tmp_p = out_dir / f".tmp_shard_{len(tmp_shards):05d}.safetensors"
        save_file(cur_shard, str(tmp_p), metadata={"format": "pt"})
        tmp_shards.append((tmp_p, list(cur_shard.keys())))
        cur_shard.clear()
        cur_bytes = 0
        gc.collect()

    for key, val in sd.items():
        if skip_tied_head and key == "lm_head.weight":
            continue
        t_cpu = val.detach().to(device="cpu").contiguous()
        t_bytes = t_cpu.numel() * t_cpu.element_size()
        if cur_shard and (cur_bytes + t_bytes > max_shard_bytes):
            _flush()
        cur_shard[key] = t_cpu
        cur_bytes += t_bytes
        total_bytes += t_bytes
    _flush()

    n_shards = len(tmp_shards)
    if n_shards == 1:
        tmp_shards[0][0].rename(out_dir / "model.safetensors")
    elif n_shards > 1:
        weight_map: dict[str, str] = {}
        for idx, (tmp_p, keys) in enumerate(tmp_shards, start=1):
            final_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            tmp_p.rename(out_dir / final_name)
            for k in keys:
                weight_map[k] = final_name
        index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")


def run_stage1_kl_sft(
    base_model_id: str,
    datasets: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    sft_steps: int,
    grad_accum: int,
    lr: float,
    kl_weight: float,
    lora_rank: int,
    lora_alpha: float,
    max_seq_len: int,
    abstain_share: float,
    grounded_sft_share: float = 0.0,
    seed: int,
) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(base_model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kw: dict[str, Any] = {"local_files_only": True}
    if device.type == "cuda":
        load_kw.update({"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True, "device_map": {"": device}})
        model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32, **load_kw).to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    n_train = inject_lora_layers(model, rank=int(lora_rank), alpha=float(lora_alpha))
    print(f"[Truth4B:SFT] Loaded {base_model_id} LoRA r={lora_rank} alpha={lora_alpha} trainable={n_train:,}", flush=True)

    backbone = model.model
    lm_head = model.lm_head
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr), betas=(0.9, 0.95), weight_decay=0.01)

    def _mult(s: int) -> float:
        w = max(1, min(40, sft_steps // 10))
        if s < w:
            return float(s + 1) / float(w)
        prog = min(1.0, float(s - w) / float(max(1, sft_steps - w)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _mult)
    abstain_pool = datasets["abstain_sft"]
    ans_pool = datasets["ans_reason_sft"]
    grounded_sft_pool = datasets.get("grounded_ans_sft") or []
    rng = random.Random(seed)
    use_amp = device.type == "cuda"
    eos_id = tok.eos_token_id
    logger = MetricLogger(out_dir / "sft_logs", use_tensorboard=False)

    t0 = time.perf_counter()
    done = 0
    ce_hist, kl_hist = [], []
    model.train()
    try:
        for step in range(1, sft_steps + 1):
            if guard.should_stop():
                break
            opt.zero_grad(set_to_none=True)
            step_ce, step_kl = 0.0, 0.0
            for ai in range(grad_accum):
                rv = rng.random()
                use_abs = (rv < float(abstain_share)) and len(abstain_pool) > 0
                if use_abs:
                    rec = abstain_pool[rng.randrange(len(abstain_pool))]
                elif grounded_sft_pool and (rv < float(abstain_share) + float(grounded_sft_share)):
                    rec = grounded_sft_pool[rng.randrange(len(grounded_sft_pool))]
                else:
                    rec = ans_pool[rng.randrange(len(ans_pool))]
                p_ids = list(tok(rec["prompt"], add_special_tokens=False)["input_ids"])
                c_ids = list(tok(rec["completion"].lstrip(), add_special_tokens=False)["input_ids"])
                if eos_id is not None:
                    c_ids.append(int(eos_id))
                if len(p_ids) + len(c_ids) > max_seq_len:
                    keep_p = max(16, max_seq_len - len(c_ids))
                    p_ids = p_ids[-keep_p:]
                    c_ids = c_ids[: max(1, max_seq_len - len(p_ids))]
                full = p_ids + c_ids
                lbls = ([-100] * len(p_ids)) + c_ids
                inp_t = torch.tensor([full], dtype=torch.long, device=device)
                lbl_t = torch.tensor(lbls[1:], dtype=torch.long, device=device)
                mask = lbl_t != -100
                if not mask.any():
                    continue

                h_teacher = None
                if kl_weight > 0.0 and not use_abs:
                    set_lora_enabled(model, False)
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            h_teacher = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, :-1, :][mask].detach()
                    set_lora_enabled(model, True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    h_s = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, :-1, :][mask]
                y_val = lbl_t[mask]
                ce_i, kl_i = compute_chunked_sft_and_kl_loss(
                    model, lm_head, h_s, y_val, h_teacher, kl_weight=kl_weight if h_teacher is not None else 0.0,
                    denom=float(grad_accum), use_amp=use_amp, chunk_size=64,
                )
                step_ce += ce_i / float(grad_accum)
                step_kl += kl_i / float(grad_accum)
                del inp_t, lbl_t, h_s, h_teacher

            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            done = step
            ce_hist.append(step_ce)
            kl_hist.append(step_kl)
            if step % 20 == 0 or step == sft_steps or step <= 4:
                elapsed = time.perf_counter() - t0
                logger.log(step, {"ce": round(step_ce, 4), "kl": round(step_kl, 4)}, prefix="sft")
                print(
                    f"[Truth4B:SFT] step={step}/{sft_steps} ce={step_ce:.4f} kl={step_kl:.4f} "
                    f"({elapsed:.1f}s, {elapsed/max(1, done):.2f}s/step)",
                    flush=True,
                )
    finally:
        logger.close()

    del opt, sched
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    merge_lora_layers(model)
    sft_dir = out_dir / "sft_merged"
    _save_hf_model(model, tok, sft_dir)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "completed_steps": done,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": peak_vram,
        "final_ce": round(sum(ce_hist[-20:]) / max(1, len(ce_hist[-20:])), 4) if ce_hist else None,
        "final_kl": round(sum(kl_hist[-20:]) / max(1, len(kl_hist[-20:])), 4) if kl_hist else None,
        "sft_merged": str(sft_dir),
    }


def run_stage2_truthrl_grpo(
    sft_dir: Path,
    datasets: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    grpo_steps: int,
    group_size: int,
    batch_size: int,
    lr: float,
    kl_coef: float,
    lora_rank: int,
    lora_alpha: float,
    grad_ckpt: bool = False,
    false_abstain_penalty: float = 0.0,
    seed: int,
) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(sft_dir), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kw_g: dict[str, Any] = {"local_files_only": True}
    if device.type == "cuda":
        load_kw_g.update({"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True, "device_map": {"": device}})
        model = AutoModelForCausalLM.from_pretrained(str(sft_dir), **load_kw_g)
    else:
        model = AutoModelForCausalLM.from_pretrained(str(sft_dir), torch_dtype=torch.float32, **load_kw_g).to(device)
    model.config.use_cache = True
    n_train = inject_lora_layers(model, rank=int(lora_rank), alpha=float(lora_alpha))
    print(f"[Truth4B:GRPO] Loaded {sft_dir} LoRA r={lora_rank} alpha={lora_alpha} trainable={n_train:,}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    pools = datasets["rlvr_pools"]
    dom_order = ["grounded_rag", "counterfactual_rag", "distractor_unans", "inconsistent_conflict", "math", "code_tool_ifeval"]
    rng = random.Random(seed + 100)
    use_amp = device.type == "cuda"
    eos_id = tok.eos_token_id
    reward_hist: list[float] = []
    done = 0
    t0 = time.perf_counter()

    def _seq_token_logps(seq: torch.Tensor, p_len: int) -> torch.Tensor:
        inp = seq[:, :-1]
        tgt = seq[:, p_len:]
        out_s = model.model(input_ids=inp, use_cache=False).last_hidden_state[:, p_len - 1 :, :]
        n_g = tgt.shape[1]
        parts: list[torch.Tensor] = []
        for g0 in range(0, n_g, 64):
            g1 = min(n_g, g0 + 64)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg = model.lm_head(out_s[:, g0:g1, :]).float()
            lp = torch.gather(F.log_softmax(lg, dim=-1), -1, tgt[:, g0:g1].unsqueeze(-1)).squeeze(-1)
            parts.append(lp)
        return torch.cat(parts, dim=1)

    for step in range(1, grpo_steps + 1):
        if guard.should_stop():
            break
        dom = dom_order[(step - 1) % len(dom_order)]
        pool = pools[dom]
        if not pool:
            continue
        items = [pool[rng.randrange(len(pool))] for _ in range(max(1, batch_size))]

        batch_groups: list[tuple[torch.Tensor, int, list[int], torch.Tensor, torch.Tensor, torch.Tensor]] = []
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        for item in items:
            enc = tok(item["prompt"], return_tensors="pt", truncation=True, max_length=1280).to(device)
            p_len = int(enc["input_ids"].shape[1])
            max_new = int(item.get("max_new_tokens", 128))
            with torch.no_grad():
                set_lora_enabled(model, True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    seqs = model.generate(
                        **enc,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        max_new_tokens=max_new,
                        num_return_sequences=group_size,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=eos_id,
                    )
            g_lens: list[int] = []
            preds: list[str] = []
            max_gl = seqs.shape[1] - p_len
            for gi in range(group_size):
                gen_ids = seqs[gi, p_len:].tolist()
                if eos_id is not None and eos_id in gen_ids:
                    gl = gen_ids.index(eos_id) + 1
                else:
                    gl = len(gen_ids)
                g_lens.append(max(1, gl))
                txt = tok.decode(gen_ids[:gl], skip_special_tokens=True).strip()
                if "</think>" in txt:
                    txt = txt.split("</think>", 1)[-1].strip()
                preds.append(txt)
            rewards = [
                score_cogcore_truth_reward(item, p, false_abstain_penalty=float(false_abstain_penalty))
                for p in preds
            ]
            r_t = torch.tensor(rewards, dtype=torch.float32)
            std = float(r_t.std(unbiased=False).item())
            advs = (r_t - r_t.mean()) / max(0.25, std)
            reward_hist.append(float(r_t.mean().item()))

            if max_gl <= 0:
                continue
            with torch.no_grad():
                old_lp = _seq_token_logps(seqs, p_len).detach()
                set_lora_enabled(model, False)
                ref_lp = _seq_token_logps(seqs, p_len).detach()
                set_lora_enabled(model, True)
            batch_groups.append((seqs, p_len, g_lens, old_lp, ref_lp, advs.to(device)))

        if not batch_groups:
            continue

        model.train()
        model.config.use_cache = False
        if grad_ckpt:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        opt.zero_grad(set_to_none=True)
        tot_loss_v = 0.0
        for seqs, p_len, g_lens, old_lp, ref_lp, advs_dev in batch_groups:
            cur_lp = _seq_token_logps(seqs, p_len)
            loss_terms = []
            for gi in range(group_size):
                gl = g_lens[gi]
                c, o, r = cur_lp[gi, :gl], old_lp[gi, :gl], ref_lp[gi, :gl]
                ratio = torch.exp((c - o).clamp(-8.0, 8.0))
                adv = advs_dev[gi]
                pg = -torch.min(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                kl = (torch.exp((r - c).clamp(-8.0, 8.0)) - (r - c) - 1.0).mean()
                loss_terms.append(pg + float(kl_coef) * kl)
            loss = torch.stack(loss_terms).mean() / float(len(batch_groups))
            loss.backward()
            tot_loss_v += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        done = step
        if step % 10 == 0 or step == grpo_steps or step <= 2:
            elapsed = time.perf_counter() - t0
            mean_r = sum(reward_hist[-30:]) / max(1, len(reward_hist[-30:]))
            print(
                f"[Truth4B:GRPO] step={step}/{grpo_steps} dom={dom} reward={mean_r:.3f} loss={tot_loss_v:.4f} "
                f"({elapsed:.1f}s, {elapsed/max(1, done):.2f}s/step)",
                flush=True,
            )

    del opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    merge_lora_layers(model)
    final_dir = out_dir / "final_model"
    _save_hf_model(model, tok, final_dir)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "completed_steps": done,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": peak_vram,
        "mean_reward_all": round(sum(reward_hist) / max(1, len(reward_hist)), 4) if reward_hist else 0.0,
        "mean_reward_last30": round(sum(reward_hist[-30:]) / max(1, len(reward_hist[-30:])), 4) if reward_hist else 0.0,
        "final_model": str(final_dir),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sft-jsonl", type=Path, default=DEFAULT_SFT_JSONL)
    parser.add_argument("--slot1-dir", type=Path, default=DEFAULT_SLOT1_DIR)
    parser.add_argument("--bake-dir", type=Path, default=DEFAULT_BAKE_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sft-steps", type=int, default=600)
    parser.add_argument("--sft-grad-accum", type=int, default=8)
    parser.add_argument("--sft-lr", type=float, default=4e-5)
    parser.add_argument("--kl-weight", type=float, default=0.25)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--sft-lora-rank", type=int, default=64)
    parser.add_argument("--sft-lora-alpha", type=float, default=128.0)
    parser.add_argument("--abstain-share", type=float, default=0.1875)
    parser.add_argument("--grounded-sft-share", type=float, default=0.0)
    parser.add_argument("--cf-use-abstain-prompt", action="store_true")
    parser.add_argument("--cf-narrative-mix", action="store_true")
    parser.add_argument("--grpo-steps", type=int, default=180)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-batch-size", type=int, default=2)
    parser.add_argument("--grpo-lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.06)
    parser.add_argument("--grpo-lora-rank", type=int, default=32)
    parser.add_argument("--grpo-lora-alpha", type=float, default=64.0)
    parser.add_argument("--grpo-grad-ckpt", action="store_true")
    parser.add_argument("--false-abstain-penalty", type=float, default=0.0)
    parser.add_argument("--math-max-new-tokens", type=int, default=256)
    parser.add_argument("--skip-sft-if-exists", action="store_true")
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    datasets = build_truth4b_datasets(
        tok,
        sft_jsonl=args.sft_jsonl.expanduser(),
        slot1_dir=args.slot1_dir.expanduser(),
        bake_dir=args.bake_dir.expanduser(),
        math_max_new_tokens=args.math_max_new_tokens,
        cf_use_abstain_prompt=bool(args.cf_use_abstain_prompt),
        cf_narrative_mix=bool(args.cf_narrative_mix),
        seed=args.seed,
    )
    pool_sizes = {k: len(v) for k, v in datasets["rlvr_pools"].items()}
    print(
        f"[Truth4B] abstain_sft={len(datasets['abstain_sft'])} grounded_ans_sft={len(datasets['grounded_ans_sft'])} "
        f"ans_reason_sft={len(datasets['ans_reason_sft'])} leak_dropped={datasets['leak_dropped']} rlvr_pools={pool_sizes}",
        flush=True,
    )

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        sft_dir = out_dir / "sft_merged"
        if args.skip_sft_if_exists and (sft_dir / "config.json").exists():
            sft_res = {"skipped": True, "sft_merged": str(sft_dir)}
        else:
            sft_res = run_stage1_kl_sft(
                args.base_model,
                datasets,
                out_dir,
                device,
                guard,
                sft_steps=args.sft_steps,
                grad_accum=args.sft_grad_accum,
                lr=args.sft_lr,
                kl_weight=args.kl_weight,
                lora_rank=args.sft_lora_rank,
                lora_alpha=args.sft_lora_alpha,
                max_seq_len=args.max_seq_len,
                abstain_share=args.abstain_share,
                grounded_sft_share=args.grounded_sft_share,
                seed=args.seed,
            )

        if args.grpo_steps > 0 and not guard.should_stop():
            grpo_res = run_stage2_truthrl_grpo(
                sft_dir,
                datasets,
                out_dir,
                device,
                guard,
                grpo_steps=args.grpo_steps,
                group_size=args.group_size,
                batch_size=args.grpo_batch_size,
                lr=args.grpo_lr,
                kl_coef=args.kl_coef,
                lora_rank=args.grpo_lora_rank,
                lora_alpha=args.grpo_lora_alpha,
                grad_ckpt=bool(args.grpo_grad_ckpt),
                false_abstain_penalty=float(args.false_abstain_penalty),
                seed=args.seed,
            )
        else:
            grpo_res = {"skipped": True}

    summary = {
        "base_model": args.base_model,
        "pool_sizes": pool_sizes,
        "abstain_sft_count": len(datasets["abstain_sft"]),
        "ans_reason_sft_count": len(datasets["ans_reason_sft"]),
        "leak_dropped": datasets["leak_dropped"],
        "sft": sft_res,
        "grpo": grpo_res,
        "stop_reason": guard.stop_reason(),
        "manifest": build_run_manifest({"stage": "cogcore_truth_4b"}, seed=args.seed),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
