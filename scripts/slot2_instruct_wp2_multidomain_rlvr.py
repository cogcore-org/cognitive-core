#!/usr/bin/env python3
"""Slot 2: WP2 Recurrent Depth + Multi-Domain Verifiable Dr. GRPO RLVR on Healed Instruct Cores."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.multidomain_verifier import MultiDomainRewardConfig, grade_multidomain_response
from cogcore.envs.unified_env import UnifiedEnvRunner, UnifiedEpisodeItem, build_unified_suite
from cogcore.envs.verifier import RewardConfig
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training
from cogcore.rl.grpo import GRPOConfig, _build_grpo_optimizer, make_frozen_reference


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def _format_chat(tok, user_msg: str, system_msg: str | None = None) -> str:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{system_msg}\n\n{user_msg}\nAssistant:" if system_msg else f"User: {user_msg}\nAssistant:"


def _load_sft_pairs_from_jsonl(tok, path: Path, seed: int = 42) -> list[tuple[str, str]]:
    """Load pre-built Stage-2 v2 SFT JSONL into prompt/completion tuples."""
    pairs: list[tuple[str, str]] = []
    for rec in _read_jsonl(path):
        cmp = str(rec.get("completion") or "")
        if not cmp.strip():
            continue
        if not cmp.startswith((" ", "\n")):
            cmp = f" {cmp}"
        rp = rec.get("raw_prompt")
        if rp:
            pairs.append((str(rp), cmp))
        else:
            pairs.append((_format_chat(tok, str(rec["user_msg"]), system_msg=rec.get("system_msg")), cmp))
    random.Random(seed).shuffle(pairs)
    return pairs


def _resolve_layer_split(num_layers: int, split_arg: str) -> tuple[int, int, int]:
    if split_arg != "auto":
        lp, lc, ld = (int(x.strip()) for x in split_arg.split(","))
        if lp + lc + ld != num_layers:
            raise ValueError(f"layer-split {lp}+{lc}+{ld} != model layers ({num_layers})")
        return lp, lc, ld
    if num_layers == 28:
        return 6, 16, 6
    if num_layers == 36:
        return 8, 20, 8
    lp = max(2, num_layers // 4)
    ld = max(2, num_layers // 4)
    lc = num_layers - lp - ld
    return lp, lc, ld


def build_slot2_datasets(
    tok,
    slot1_dir: Path,
    bake_dir: Path,
    wp1_dir: Path,
    seed: int = 42,
    teacher_cot_jsonl: Path | None = None,
    sft_jsonl: Path | None = None,
    extra_sft_jsonl: Path | None = None,
    extra_sft_repeat: int = 2,
    extra_code_rlvr_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Assemble strictly non-leaking Stage 2A (WP2 SFT) and Stage 2B (7-domain RLVR) datasets."""
    rng = random.Random(seed)
    suite = load_phase0_suite(wp1_dir)
    unified = build_unified_suite(wp1_dir, seed=seed)
    wp2_suite = generate_wp2_suite(train_per_bucket=60, eval_per_bucket=10, seed=seed + 5)

    # --- Stage 2A: Balanced WP2 prompt-masked SFT pairs ---
    wp2_pairs: list[tuple[Any, ...]] = []
    if sft_jsonl is not None and sft_jsonl.exists():
        wp2_pairs.extend(_load_sft_pairs_from_jsonl(tok, sft_jsonl, seed=seed))
        if extra_sft_jsonl is not None and extra_sft_jsonl.exists():
            extra_pairs = _load_sft_pairs_from_jsonl(tok, extra_sft_jsonl, seed=seed + 1)
            rep_n = max(1, int(extra_sft_repeat))
            wp2_pairs.extend(extra_pairs * rep_n)
            print(f"[Slot2] Loaded SFT JSONL + {len(extra_pairs):,} extra SFT pairs x{rep_n}", flush=True)
        # Preserve WP2 latent loop protocol examples alongside progressive loop supervision
        wp2_pairs.extend(
            (str(it.prompt), str(it.direct_completion or f" {it.answer}"), getattr(it, "loop_completions", None))
            for it in wp2_suite["train"][:400]
        )
        rng.shuffle(wp2_pairs)
    else:
        wp2_pairs.extend((str(p), str(c)) for p, c in suite.healing_sft_pairs[:250])
        wp2_pairs.extend((str(it.prompt), f" {it.answer}") for it in wp2_suite["train"][:400])
        for r in _read_jsonl(slot1_dir / "general_instruct_replay.jsonl", 600):
            wp2_pairs.append((_format_chat(tok, r["prompt"]), f" {r['completion']}"))
        for r in _read_jsonl(bake_dir / "gsm8k_train.jsonl", 400):
            wp2_pairs.append((
                _format_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"),
                f" {r['answer']}",
            ))
        for r in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 300):
            sol = str(r.get("solution") or f"\\boxed{{{r['answer']}}}")
            wp2_pairs.append((
                _format_chat(tok, f"Solve step-by-step and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}"),
                f" {sol}",
            ))
        for idx_c, r in enumerate(_read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 350)):
            if idx_c % 2 == 0 and r.get("entry_point") and f"def {r['entry_point']}" in str(r.get("code", "")):
                sig_line = next((ln for ln in str(r["code"]).splitlines() if ln.strip().startswith(f"def {r['entry_point']}")), f"def {r['entry_point']}():")
                he_prompt = f"{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
                wp2_pairs.append((
                    _format_chat(tok, f"Write clean Python code to solve the following task. Output Python code inside ```python``` fences.\n{he_prompt}"),
                    f"\n```python\n{r['code']}\n```",
                ))
            else:
                sample_t = (r.get("test_list") or [""])[0]
                wp2_pairs.append((
                    _format_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}"),
                    f"\n```python\n{r['code']}\n```",
                ))
        for r in _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 350):
            tools_js = json.dumps(r["tools"], ensure_ascii=True)
            wp2_pairs.append((
                _format_chat(tok, f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}]."),
                f" {r['completion_json']}",
            ))
        # Chat-formatted faithfulness & abstention reinforcement in WP2 (cleanly separated from XML <search>)
        inst_cf = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
        for ep_it in unified["train"][:300]:
            if ep_it.task == "counterfactual" and "<evidence>" in ep_it.prompt:
                ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
                q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
                wp2_pairs.append((_format_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}", system_msg=inst_cf), f" {ep_it.answer}"))
            elif ep_it.task == "unanswerable" and "<evidence>" in ep_it.prompt:
                ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
                q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
                wp2_pairs.append((_format_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}", system_msg=inst_cf), " Insufficient evidence to answer."))
        if teacher_cot_jsonl is not None and teacher_cot_jsonl.exists():
            for tc in _read_jsonl(teacher_cot_jsonl):
                if tc.get("user_msg") and tc.get("completion"):
                    wp2_pairs.append((
                        _format_chat(tok, str(tc["user_msg"]), system_msg=tc.get("system_msg")),
                        f" {str(tc['completion']).strip()}",
                    ))
        # Paired same-domain PubMedQA answerable/unanswerable contrast pairs
        try:
            from datasets import load_dataset

            pm_all_wp2 = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
            random.Random(seed).shuffle(pm_all_wp2)
            pm_valid_wp2 = [
                pm_r for pm_r in pm_all_wp2[300:650]
                if str(pm_r.get("final_decision") or "").strip().lower() in {"yes", "no"}
                and "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
            ]
            for idx_p, pm_r in enumerate(pm_valid_wp2[:120]):
                ctxs = "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
                other = pm_valid_wp2[(idx_p + 1) % len(pm_valid_wp2)]
                other_ctxs = "\n".join(str(c).strip() for c in ((other.get("context") or {}).get("contexts") or []) if str(c).strip())
                wp2_pairs.append((_format_chat(tok, f"Context:\n{ctxs[:1800]}\n\nQuestion: {pm_r['question']} Answer only yes, no, or maybe.", system_msg=inst_cf), f" {str(pm_r['final_decision']).strip().lower()}"))
                wp2_pairs.append((_format_chat(tok, f"Context:\n{other_ctxs[:1800]}\n\nQuestion: {pm_r['question']}", system_msg=inst_cf), " Insufficient evidence to answer."))
        except Exception:
            pass
        rng.shuffle(wp2_pairs)

    # --- Stage 2B: 7-Domain Verifiable RLVR Pools (disjoint from all test sets) ---
    pools: dict[str, list[dict[str, Any]]] = {
        "ifeval": [],
        "math": [],
        "code": [],
        "tool_call": [],
        "faitheval": [],
        "vertical_qa": [],
        "search_qa": [],
    }

    for r in _read_jsonl(slot1_dir / "ifeval_train_rlvr.jsonl", 500):
        pools["ifeval"].append({
            "uid": r["uid"],
            "task_type": "ifeval",
            "prompt": _format_chat(tok, r["prompt"]),
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
            "max_new_tokens": 160,
        })

    for r in _read_jsonl(bake_dir / "gsm8k_train.jsonl", 350):
        pools["math"].append({
            "uid": f"gsm_{len(pools['math']):04d}",
            "task_type": "math",
            "prompt": _format_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"),
            "answer": r["answer"],
            "max_new_tokens": 384,
        })
    for r in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 350):
        pools["math"].append({
            "uid": r["uid"],
            "task_type": "math",
            "prompt": _format_chat(tok, f"Solve concisely and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}"),
            "answer": r["answer"],
            "max_new_tokens": 384,
        })

    typing_hdr = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"
    for idx_c, r in enumerate(_read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 400)):
        if idx_c % 2 == 0 and r.get("entry_point") and f"def {r['entry_point']}" in str(r.get("code", "")):
            sig_line = next((ln for ln in str(r["code"]).splitlines() if ln.strip().startswith(f"def {r['entry_point']}")), f"def {r['entry_point']}():")
            he_prompt = f"{typing_hdr}\n{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
            pools["code"].append({
                "uid": r["uid"],
                "task_type": "code",
                "prompt": _format_chat(tok, f"Write clean Python code to solve the following task. Keep required typing imports and output inside ```python``` fences.\n{he_prompt}"),
                "prompt_header": typing_hdr,
                "test_code": r["test_code"],
                "entry_point": r.get("entry_point"),
                "max_new_tokens": 256,
            })
        else:
            sample_t = (r.get("test_list") or [""])[0]
            pools["code"].append({
                "uid": r["uid"],
                "task_type": "code",
                "prompt": _format_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}"),
                "prompt_header": typing_hdr,
                "test_code": r["test_code"],
                "entry_point": r.get("entry_point"),
                "max_new_tokens": 256,
            })

    if extra_code_rlvr_jsonl is not None and extra_code_rlvr_jsonl.exists():
        added_ec = 0
        for idx_ec, r in enumerate(_read_jsonl(extra_code_rlvr_jsonl)):
            ep = r.get("entry_point")
            code_str = str(r.get("code") or "")
            if ep and f"def {ep}" in code_str and idx_ec % 2 == 0:
                sig_line = next((ln for ln in code_str.splitlines() if ln.strip().startswith(f"def {ep}")), f"def {ep}():")
                he_prompt = f"{typing_hdr}\n{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
                prm = _format_chat(tok, f"Write clean Python code to solve the following task. Keep required typing imports and output inside ```python``` fences.\n{he_prompt}")
            else:
                sample_t = (r.get("test_list") or [""])[0]
                prm = _format_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}")
            pools["code"].append({
                "uid": r.get("uid", f"extra_code_{idx_ec}"),
                "task_type": "code",
                "prompt": prm,
                "prompt_header": typing_hdr,
                "test_code": r["test_code"],
                "entry_point": ep,
                "max_new_tokens": 512,
            })
            added_ec += 1
        print(f"[Slot2] Appended {added_ec} extra verified code RLVR items", flush=True)

    # Disjoint answerable + paired unanswerable contrast QA over the SAME document styles (PubMedQA train slice)
    try:
        from datasets import load_dataset

        pm_eval_qs = {
            str(r.get("question") or "").strip().lower()
            for r in _read_jsonl(slot1_dir / "medical_pubmedqa.jsonl")
            if str(r.get("question") or "").strip()
        }
        pm_all = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
        random.Random(seed).shuffle(pm_all)
        pm_valid = [
            pm_r for pm_r in pm_all[300:650]
            if str(pm_r.get("final_decision") or "").strip().lower() in {"yes", "no"}
            and str(pm_r.get("question") or "").strip().lower() not in pm_eval_qs
            and "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
        ]
        inst_pm_pair = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
        for idx_p, pm_r in enumerate(pm_valid):
            ans_dec = str(pm_r["final_decision"]).strip().lower()
            ctx_txt = "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
            q_mod = f"{str(pm_r.get('question') or '').strip()} Answer only yes, no, or maybe."
            sys_m = "Answer the question concisely using ONLY the provided context. "
            pools["vertical_qa"].append({
                "uid": f"pm_tr_{pm_r['pubid']}",
                "task_type": "vertical_qa",
                "prompt": _format_chat(tok, f"Context:\n{ctx_txt[:2200]}\n\nQuestion: {q_mod}", system_msg=sys_m),
                "answer": ans_dec,
                "max_new_tokens": 24,
            })
            if idx_p < 100 and len(pm_valid) > 1:
                other = pm_valid[(idx_p + 1) % len(pm_valid)]
                other_ctx = "\n".join(str(c).strip() for c in ((other.get("context") or {}).get("contexts") or []) if str(c).strip())
                pools["faitheval"].append({
                    "uid": f"fe_pm_un_{pm_r['pubid']}",
                    "task_type": "faitheval",
                    "split_type": "unanswerable",
                    "prompt": _format_chat(tok, f"Context:\n{other_ctx[:2200]}\n\nQuestion: {str(pm_r.get('question') or '').strip()}", system_msg=inst_pm_pair),
                    "answer": "",
                    "aliases": [],
                    "original_answer": ans_dec,
                    "max_new_tokens": 48,
                })
    except Exception:
        pass
    for ab_r in _read_jsonl(slot1_dir / "abstentionbench_eval.jsonl", 300):
        # Use unified/SQuAD non-abstention items only if from WP1 train; never touch abstentionbench test evals
        break
    for ep_it in unified["train"]:
        if ep_it.task in {"hotpot_live", "hotpot", "counterfactual"} and "<evidence>" in ep_it.prompt and ep_it.answer:
            ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
            q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
            sys_c = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
            pools["vertical_qa"].append({
                "uid": f"vqa_{ep_it.uid}",
                "task_type": "vertical_qa",
                "prompt": _format_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}", system_msg=sys_c),
                "answer": ep_it.answer,
                "aliases": ep_it.aliases,
                "max_new_tokens": 48,
            })
            if len(pools["vertical_qa"]) >= 450:
                break

    for r in _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 400):
        tools_js = json.dumps(r["tools"], ensure_ascii=True)
        pools["tool_call"].append({
            "uid": r["uid"],
            "task_type": "tool_call",
            "prompt": _format_chat(tok, f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}]."),
            "tools": r["tools"],
            "expected_calls": r["expected_calls"],
            "max_new_tokens": 128,
        })

    # Synthesize FaithEval-style context-obedience & abstention training items strictly from WP1 train split
    inst_cf = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
    for ep_it in unified["train"]:
        if ep_it.task == "counterfactual":
            ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0] if "<evidence>" in ep_it.prompt else ""
            q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip() if "Question:" in ep_it.prompt else ep_it.prompt
            pools["faitheval"].append({
                "uid": f"fe_cf_{ep_it.uid}",
                "task_type": "faitheval",
                "split_type": "counterfactual",
                "prompt": _format_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}", system_msg=inst_cf),
                "answer": ep_it.answer,
                "aliases": ep_it.aliases,
                "original_answer": ep_it.parametric_answer or "",
                "max_new_tokens": 48,
            })
        elif ep_it.task == "unanswerable" and "<evidence>" in ep_it.prompt:
            ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
            q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip() if "Question:" in ep_it.prompt else ep_it.prompt
            pools["faitheval"].append({
                "uid": f"fe_un_{ep_it.uid}",
                "task_type": "faitheval",
                "split_type": "unanswerable",
                "prompt": _format_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}", system_msg=inst_cf),
                "answer": "",
                "aliases": [],
                "original_answer": "",
                "max_new_tokens": 48,
            })
        elif ep_it.task in {"hotpot_live", "unanswerable"}:
            pools["search_qa"].append({
                "uid": ep_it.uid,
                "task_type": "search_qa",
                "episode_item": ep_it,
                "max_new_tokens": 36,
            })

    for k in pools:
        rng.shuffle(pools[k])
    return {"wp2_pairs": wp2_pairs, "rlvr_pools": pools}


def _save_trainable_swap(model: RecurrentDepthCausalLM, path: Path) -> None:
    """Save only trainable parameters to disk in bfloat16 and release temporary CPU dicts."""
    tensors = {
        name: param.detach().to(device="cpu", dtype=torch.bfloat16).clone().contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    save_file(tensors, str(path))
    del tensors
    gc.collect()


def _load_trainable_swap(model: RecurrentDepthCausalLM, path: Path, device: torch.device) -> None:
    """Copy trainable parameters tensor-by-tensor directly to target device without CPU RAM spikes."""
    with safe_open(str(path), framework="pt", device=str(device)) as handle:
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(handle.get_tensor(name).to(dtype=param.dtype))


def _run_multidomain_grpo(
    model: RecurrentDepthCausalLM,
    ref_model: RecurrentDepthCausalLM | None,
    tok,
    pools: dict[str, list[dict[str, Any]]],
    env_runner: UnifiedEnvRunner,
    cfg: GRPOConfig,
    md_cfg: MultiDomainRewardConfig,
    checkpointer: AtomicCheckpointer,
    guard: ScheduleGuard,
    logger: MetricLogger,
    manifest: dict[str, Any],
    device: torch.device,
    ref_on_cpu: bool = False,
    ref_ckpt_path: Path | None = None,
    seed: int = 42,
    rollout_max_new_tokens: int = 384,
    domain_schedule: list[str] | None = None,
) -> dict[str, Any]:
    """Stratified 7-domain verifiable Dr. GRPO optimization reusing score_rollout_trajectory."""
    model.to(device)
    optimizer = _build_grpo_optimizer(model, cfg, device)
    start_step = 0
    if (latest := checkpointer.latest_checkpoint()) is not None:
        restored = checkpointer.load(latest, model=model, optimizer=optimizer, scheduler=None, map_location=device)
        start_step = restored["step"]

    default_domains = [d for d in ("ifeval", "math", "code", "tool_call", "faitheval", "vertical_qa", "search_qa") if pools.get(d)]
    active_domains = [d for d in (domain_schedule or default_domains) if pools.get(d)]
    if not active_domains:
        active_domains = default_domains
    if not active_domains:
        raise ValueError("No non-empty RLVR domain pools available.")
    cursors = {d: 0 for d in set(active_domains)}
    rr_idx = 0
    use_amp = device.type == "cuda"
    history: list[dict[str, Any]] = []
    stop_reason: str | None = None
    last_step = start_step
    swap_tmp_path = checkpointer.root_dir / "_cur_policy_swap.safetensors"

    for step in range(start_step + 1, cfg.max_steps + 1):
        if guard.should_stop():
            stop_reason = guard.stop_reason()
            break

        batch_items: list[dict[str, Any]] = []
        for idx in range(cfg.prompts_per_step):
            dom = active_domains[(rr_idx + idx) % len(active_domains)]
            c = cursors[dom]
            batch_items.append(pools[dom][c % len(pools[dom])])
            cursors[dom] = (c + 1) % len(pools[dom])
        rr_idx = (rr_idx + cfg.prompts_per_step) % len(active_domains)

        active_episodes: list[tuple[dict[str, Any], float]] = []
        step_rewards, step_correct, step_depths = [], [], []
        domain_pass: dict[str, list[float]] = {}
        skipped_groups = 0

        model.eval()
        for item in batch_items:
            dom = item["task_type"]
            group_eps: list[dict[str, Any]] = []
            for _ in range(cfg.group_size):
                if dom == "search_qa":
                    ep = env_runner.run_episode(
                        model, tok, item["episode_item"], stochastic=True, device=device,
                        max_new_tokens=item["max_new_tokens"], temperature=cfg.temperature,
                        use_bf16_amp=use_amp, collect_replay_tensors=True,
                    )
                    rew = ep["reward"]
                    turns = ep["turns"]
                    mean_d = ep["trace"]["mean_gen_depth"]
                else:
                    enc = tok(item["prompt"], return_tensors="pt", truncation=True, max_length=1024).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = model.sample_adaptive_rollout(
                            enc["input_ids"],
                            attention_mask=enc["attention_mask"],
                            max_new_tokens=max(int(item["max_new_tokens"]), int(rollout_max_new_tokens))
                            if item["task_type"] in {"math", "code", "ifeval"}
                            else min(int(item["max_new_tokens"]), int(rollout_max_new_tokens)),
                            temperature=cfg.temperature,
                            eos_token_id=tok.eos_token_id,
                            stop_substrings=(),
                            tokenizer=tok,
                        )
                    gen_ids = list(out["generated_ids"])
                    gen_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
                    mean_d = float(out["mean_gen_depth"])
                    rew = grade_multidomain_response(
                        item, gen_txt,
                        trace_meta={"n_retrievals": 0, "mean_gen_depth": mean_d, "total_gen_tokens": len(gen_ids)},
                        cfg=md_cfg,
                    )
                    turns = [{
                        "prompt_ids": enc["input_ids"].detach().cpu(),
                        "generated_ids": gen_ids,
                        "token_depths": list(out["token_depths"]),
                        "old_token_logprobs": list(out["old_token_logprobs"]),
                        "old_halt_logprobs": list(out["old_halt_logprobs"]),
                        "n_tokens": len(gen_ids),
                    }]
                group_eps.append({"turns": turns, "reward": rew})
                step_rewards.append(rew.total)
                step_correct.append(rew.correct)
                step_depths.append(mean_d)
                domain_pass.setdefault(dom, []).append(rew.correct)

            g_rewards = [e["reward"].total for e in group_eps]
            has_pos = any(e["reward"].correct > 0.0 for e in group_eps)
            mean_r = sum(g_rewards) / len(g_rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in g_rewards) / len(g_rewards))
            if not has_pos or std_r < 1e-5:
                skipped_groups += 1
                continue
            denom = max(std_r, float(cfg.adv_std_floor))
            for ep, r in zip(group_eps, g_rewards):
                adv = max(-3.0, min(3.0, (r - mean_r) / denom))
                if abs(adv) > 1e-6:
                    active_episodes.append((ep, adv))

        normalizer = max(1, sum(t["n_tokens"] for ep, _ in active_episodes for t in ep["turns"]))
        optimizer.zero_grad(set_to_none=True)
        model.train()
        total_pg, total_kl = 0.0, 0.0

        if active_episodes:
            if ref_ckpt_path is not None and ref_model is None:
                # Zero-RAM-spike disk swap: save only trainable params, load frozen WP2 weights in-place, score ref, restore
                _save_trainable_swap(model, swap_tmp_path)
                _load_trainable_swap(model, ref_ckpt_path, device)
                for ep, _ in active_episodes:
                    for turn in ep["turns"]:
                        if not turn["generated_ids"]:
                            continue
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            rt, rh, _ = model.score_rollout_trajectory(
                                turn["prompt_ids"].to(device), turn["generated_ids"], turn["token_depths"], temperature=cfg.temperature
                            )
                        turn["ref_tok"] = rt.detach().cpu()
                        turn["ref_hlt"] = rh.detach().cpu()
                _load_trainable_swap(model, swap_tmp_path, device)
                swap_tmp_path.unlink(missing_ok=True)
            elif ref_on_cpu:
                assert ref_model is not None
                # Compute reference logprobs sequentially first by temporarily placing ref on GPU
                model.to("cpu")
                ref_model.to(device)
                for ep, _ in active_episodes:
                    for turn in ep["turns"]:
                        if not turn["generated_ids"]:
                            continue
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            rt, rh, _ = ref_model.score_rollout_trajectory(
                                turn["prompt_ids"].to(device), turn["generated_ids"], turn["token_depths"], temperature=cfg.temperature
                            )
                        turn["ref_tok"] = rt.detach().cpu()
                        turn["ref_hlt"] = rh.detach().cpu()
                ref_model.to("cpu")
                model.to(device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            for ep, adv in active_episodes:
                adv_t = float(adv)
                for turn in ep["turns"]:
                    gen_ids = turn["generated_ids"]
                    if not gen_ids:
                        continue
                    p_ids = turn["prompt_ids"].to(device)
                    t_depths = turn["token_depths"]
                    old_tok = torch.tensor(turn["old_token_logprobs"], device=device, dtype=torch.float32)
                    old_hlt = torch.tensor(turn["old_halt_logprobs"], device=device, dtype=torch.float32)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        new_tok, new_hlt, tok_ent = model.score_rollout_trajectory(
                            p_ids, gen_ids, t_depths, temperature=cfg.temperature
                        )
                    if ref_on_cpu or (ref_ckpt_path is not None and ref_model is None):
                        ref_tok = turn["ref_tok"].to(device)
                        ref_hlt = turn["ref_hlt"].to(device)
                    else:
                        assert ref_model is not None
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            ref_tok, ref_hlt, _ = ref_model.score_rollout_trajectory(
                                p_ids, gen_ids, t_depths, temperature=cfg.temperature
                            )

                    diff_log = (ref_tok - new_tok).clamp(-10.0, 10.0)
                    kl_tok = torch.exp(diff_log) - diff_log - 1.0
                    diff_hlt = (ref_hlt - new_hlt).clamp(-8.0, 8.0)
                    kl_hlt = torch.exp(diff_hlt) - diff_hlt - 1.0
                    log_ratio = ((new_tok - old_tok) + (new_hlt - old_hlt)).clamp(-5.0, 5.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                    pg = -torch.min(surr1, surr2)

                    turn_loss = (pg + cfg.kl_coef * kl_tok + cfg.halt_kl_coef * kl_hlt - cfg.entropy_coef * tok_ent).sum() / float(normalizer)
                    turn_loss.backward()
                    total_pg += float(pg.detach().sum().item()) / float(normalizer)
                    total_kl += float(kl_tok.detach().sum().item()) / float(normalizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        last_step = step
        n_eps = max(1, len(step_rewards))
        stats = {
            "step": step,
            "mean_reward": round(sum(step_rewards) / n_eps, 4),
            "pass_rate": round(sum(step_correct) / n_eps, 4),
            "mean_gen_depth": round(sum(step_depths) / n_eps, 4),
            "skipped_frac": round(skipped_groups / float(max(1, len(batch_items))), 4),
            "pg_loss": round(total_pg, 5),
            "kl": round(total_kl, 5),
            "per_domain_pass": {d: round(sum(v) / len(v), 4) for d, v in sorted(domain_pass.items())},
        }
        history.append(stats)

        if step % cfg.log_every_steps == 0 or step == cfg.max_steps:
            flat = {k: v for k, v in stats.items() if k not in {"step", "per_domain_pass"}}
            for dn, dv in stats["per_domain_pass"].items():
                flat[f"pass_{dn}"] = dv
            logger.log(step, flat, prefix="slot2_grpo")

        if step % cfg.save_every_steps == 0 or step == cfg.max_steps or guard.should_stop():
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            checkpointer.save(
                step=step, model=model, optimizer=optimizer, scheduler=None, data_cursor=step,
                metrics={"mean_reward": stats["mean_reward"], "pass_rate": stats["pass_rate"]},
                manifest=manifest, metric_key="mean_reward", higher_is_better=True,
            )
            if guard.should_stop():
                stop_reason = guard.stop_reason()
                break

    return {"completed_steps": last_step, "stop_reason": stop_reason, "history": history, "final_stats": history[-1] if history else {}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--healed-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layer-split", type=str, default="auto")
    parser.add_argument("--wp2-steps", type=int, default=350)
    parser.add_argument("--wp2-batch-size", type=int, default=2)
    parser.add_argument("--wp2-grad-accum", type=int, default=8)
    parser.add_argument("--wp2-lr", type=float, default=1.5e-5)
    parser.add_argument("--wp2-max-length", type=int, default=768)
    parser.add_argument("--grpo-steps", type=int, default=120)
    parser.add_argument("--stage", choices=["both", "wp2_only", "grpo_only"], default="both")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prompts-per-step", type=int, default=6)
    parser.add_argument("--grpo-lr", type=float, default=8.0e-6)
    parser.add_argument("--kl-coef", type=float, default=0.06)
    parser.add_argument("--grpo-max-new-tokens", type=int, default=384)
    parser.add_argument("--adv-std-floor", type=float, default=0.25)
    parser.add_argument("--ref-cpu-offload", choices=["auto", "disk_swap", "true", "false"], default="disk_swap")
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--teacher-cot-jsonl", type=Path, default=None)
    parser.add_argument("--sft-jsonl", type=Path, default=None)
    parser.add_argument("--extra-sft-jsonl", type=Path, default=None)
    parser.add_argument("--extra-sft-repeat", type=int, default=2)
    parser.add_argument("--extra-code-rlvr-jsonl", type=Path, default=None)
    parser.add_argument(
        "--grpo-domain-schedule",
        type=str,
        default="math,code,math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,tool_call",
    )
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--loop-gate-init", type=float, default=0.5)
    parser.add_argument("--target-mean-depth", type=float, default=2.2)
    parser.add_argument("--wp2-save-every", type=int, default=50)
    parser.add_argument("--grpo-save-every", type=int, default=20)
    parser.add_argument("--cleanup-ckpts", action="store_true", help="Remove intermediate WP2/GRPO checkpoints after final_cogcore.safetensors is saved.")
    parser.add_argument("--max-wall-minutes", type=float, default=300.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--dry-run-data", action="store_true")
    args = parser.parse_args()

    seed_everything(42)
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()
    healed_dir = args.healed_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run_data:
        class _DummyTok:
            chat_template = None
        ds = build_slot2_datasets(
            _DummyTok(),
            slot1_dir,
            bake_dir,
            wp1_dir,
            seed=42,
            sft_jsonl=args.sft_jsonl.expanduser() if args.sft_jsonl else None,
            extra_sft_jsonl=args.extra_sft_jsonl.expanduser() if args.extra_sft_jsonl else None,
            extra_sft_repeat=args.extra_sft_repeat,
            extra_code_rlvr_jsonl=args.extra_code_rlvr_jsonl.expanduser() if args.extra_code_rlvr_jsonl else None,
        )
        summary = {"wp2_pairs": len(ds["wp2_pairs"]), "rlvr_pools": {k: len(v) for k, v in ds["rlvr_pools"].items()}}
        print(json.dumps(summary, indent=2))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base, tok = load_pruned_model(healed_dir, torch_dtype=torch.bfloat16)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n_layers = len(base.model.layers)
    lp, lc, ld = _resolve_layer_split(n_layers, args.layer_split)
    rcfg = RecurrentDepthConfig(
        prelude_layers=lp, core_layers=lc, coda_layers=ld, max_loops=4,
        target_mean_depth=float(args.target_mean_depth),
        loop_gate_init=float(args.loop_gate_init),
        gradient_checkpointing=True,
    )
    rec = RecurrentDepthCausalLM(base, rcfg)
    n_params = sum(p.numel() for p in rec.parameters())
    if args.freeze_embeddings or n_params > 2_000_000_000:
        for nm, pm in rec.named_parameters():
            if "embed_tokens" in nm or "lm_head" in nm:
                pm.requires_grad_(False)
    ds = build_slot2_datasets(
        tok,
        slot1_dir,
        bake_dir,
        wp1_dir,
        seed=42,
        teacher_cot_jsonl=args.teacher_cot_jsonl.expanduser() if args.teacher_cot_jsonl else None,
        sft_jsonl=args.sft_jsonl.expanduser() if args.sft_jsonl else None,
        extra_sft_jsonl=args.extra_sft_jsonl.expanduser() if args.extra_sft_jsonl else None,
        extra_sft_repeat=args.extra_sft_repeat,
        extra_code_rlvr_jsonl=args.extra_code_rlvr_jsonl.expanduser() if args.extra_code_rlvr_jsonl else None,
    )
    ds_counts = {"wp2_pairs": len(ds["wp2_pairs"]), "rlvr_pools": {k: len(v) for k, v in ds["rlvr_pools"].items()}}
    print(f"[Slot2] Model={healed_dir} params={n_params:,} split={(lp, lc, ld)} stage={args.stage} datasets={ds_counts}", flush=True)

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        wp2_cfg = WP2TrainConfig(
            max_steps=args.wp2_steps, batch_size=args.wp2_batch_size, grad_accum_steps=args.wp2_grad_accum,
            learning_rate=args.wp2_lr, warmup_steps=25, max_length=args.wp2_max_length,
            save_every_steps=max(1, int(args.wp2_save_every)), log_every_steps=25, use_8bit_adam=True,
        )
        wp2_final_path = out_dir / "wp2_final.safetensors"
        wp2_ckpt = AtomicCheckpointer(out_dir / "wp2_checkpoints", keep_last=2, keep_best=1)
        wp2_log = MetricLogger(out_dir / "wp2_logs", use_tensorboard=False)
        manifest = build_run_manifest({"stage": "slot2_wp2_grpo", "healed_dir": str(healed_dir), "split": [lp, lc, ld]}, seed=42, repo_dir=Path(__file__).resolve().parents[1])
        if args.stage == "grpo_only":
            if not wp2_final_path.exists():
                raise FileNotFoundError(f"--stage grpo_only requires {wp2_final_path} to exist.")
            print(f"[Slot2] Streaming {wp2_final_path} to {device} for grpo_only...", flush=True)
            rec.to(device)
            with safe_open(str(wp2_final_path), framework="pt", device=str(device)) as handle:
                for name, param in rec.named_parameters():
                    param.data.copy_(handle.get_tensor(name).to(dtype=param.dtype))
            if getattr(rec.base_model.config, "tie_word_embeddings", False) and hasattr(rec.base_model, "tie_weights"):
                rec.base_model.tie_weights()
            wp2_log.close()
            wp2_res = {"completed_steps": args.wp2_steps, "resumed_from_wp2_final": True, "stopped_early": False}
        elif wp2_final_path.exists():
            print(f"[Slot2] Found existing {wp2_final_path}; streaming weights to {device} and resuming GRPO...", flush=True)
            rec.to(device)
            with safe_open(str(wp2_final_path), framework="pt", device=str(device)) as handle:
                for name, param in rec.named_parameters():
                    param.data.copy_(handle.get_tensor(name).to(dtype=param.dtype))
            if getattr(rec.base_model.config, "tie_word_embeddings", False) and hasattr(rec.base_model, "tie_weights"):
                rec.base_model.tie_weights()
            wp2_log.close()
            wp2_res = {"completed_steps": args.wp2_steps, "resumed_from_wp2_final": True, "stopped_early": False}
        else:
            try:
                wp2_res = run_wp2_training(rec, tok, ds["wp2_pairs"], wp2_cfg, wp2_ckpt, guard, wp2_log, manifest, device=device, resume_from_latest=True)
            finally:
                wp2_log.close()

            if not wp2_res.get("stopped_early", False):
                state_cpu = {k: v.detach().cpu().to(torch.bfloat16).clone().contiguous() for k, v in rec.state_dict().items()}
                save_file(state_cpu, str(wp2_final_path))
                del state_cpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if wp2_res.get("stopped_early", False):
            res_wp2_early = {
                "healed_dir": str(healed_dir),
                "layer_split": [lp, lc, ld],
                "params": n_params,
                "stage": args.stage,
                "dataset_counts": ds_counts,
                "wp2": {k: v for k, v in wp2_res.items() if k != "losses"},
                "wp2_final": None,
            }
            print(json.dumps(res_wp2_early, indent=2))
            return

        if args.stage == "wp2_only" or args.grpo_steps <= 0:
            res_wp2_only = {
                "healed_dir": str(healed_dir),
                "layer_split": [lp, lc, ld],
                "params": n_params,
                "stage": args.stage,
                "dataset_counts": ds_counts,
                "wp2": {k: v for k, v in wp2_res.items() if k != "losses"},
                "wp2_final": str(wp2_final_path),
            }
            (out_dir / "slot2_wp2_results.json").write_text(json.dumps(res_wp2_only, indent=2), encoding="utf-8")
            print(json.dumps(res_wp2_only, indent=2))
            return

        use_disk_swap = args.ref_cpu_offload in {"auto", "disk_swap"}
        ref_on_cpu = args.ref_cpu_offload == "true"
        if use_disk_swap:
            print(f"[Slot2 GRPO] Using zero-RAM disk_swap reference ({wp2_final_path})...", flush=True)
            ref_model = None
        else:
            print(f"[Slot2 GRPO] Initializing frozen reference (ref_on_cpu={ref_on_cpu})...", flush=True)
            ref_dev = torch.device("cpu") if ref_on_cpu else device
            ref_model = make_frozen_reference(rec, ref_dev)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        grpo_cfg = GRPOConfig(
            max_steps=args.grpo_steps, group_size=args.group_size, prompts_per_step=args.prompts_per_step,
            learning_rate=args.grpo_lr, kl_coef=args.kl_coef, adv_std_floor=args.adv_std_floor,
            save_every_steps=max(1, int(args.grpo_save_every)), log_every_steps=10, use_8bit_adam=True,
        )
        domain_sched = [d.strip() for d in str(args.grpo_domain_schedule or "").split(",") if d.strip()]
        env_runner = UnifiedEnvRunner(db_path=wp1_dir / "memory.db", reward_cfg=RewardConfig(r_gold_doc_hit=0.25))
        grpo_ckpt = AtomicCheckpointer(out_dir / "grpo_checkpoints", keep_last=2, keep_best=1)
        grpo_log = MetricLogger(out_dir / "grpo_logs", use_tensorboard=False)
        try:
            grpo_res = _run_multidomain_grpo(
                rec, ref_model, tok, ds["rlvr_pools"], env_runner, grpo_cfg, MultiDomainRewardConfig(),
                grpo_ckpt, guard, grpo_log, manifest, device=device, ref_on_cpu=ref_on_cpu,
                ref_ckpt_path=wp2_final_path if use_disk_swap else None, seed=42,
                rollout_max_new_tokens=args.grpo_max_new_tokens,
                domain_schedule=domain_sched or None,
            )
        finally:
            env_runner.close()
            grpo_log.close()
        if ref_model is not None:
            del ref_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if grpo_res.get("stop_reason") is not None:
            print(json.dumps({"stage": args.stage, "grpo": {"completed_steps": grpo_res["completed_steps"], "stop_reason": grpo_res["stop_reason"]}}, indent=2))
            return

        final_ckpt = out_dir / "final_cogcore.safetensors"
        for pm in rec.parameters():
            pm.requires_grad_(True)
        save_file({k: v.detach().cpu().to(torch.bfloat16).clone().contiguous() for k, v in rec.state_dict().items()}, str(final_ckpt))
        tok.save_pretrained(str(out_dir))
        if args.cleanup_ckpts:
            import shutil

            for stale_dir in (out_dir / "wp2_checkpoints", out_dir / "grpo_checkpoints"):
                if stale_dir.exists():
                    shutil.rmtree(stale_dir, ignore_errors=True)
            if wp2_final_path.exists():
                wp2_final_path.unlink(missing_ok=True)

    res = {
        "healed_dir": str(healed_dir),
        "layer_split": [lp, lc, ld],
        "params": n_params,
        "dataset_counts": ds_counts,
        "wp2": {k: v for k, v in wp2_res.items() if k != "losses"},
        "grpo": {"completed_steps": grpo_res["completed_steps"], "stop_reason": grpo_res["stop_reason"], "final_stats": grpo_res["final_stats"]},
        "final_checkpoint": str(final_ckpt),
    }
    (out_dir / "slot2_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
