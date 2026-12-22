#!/usr/bin/env python3
"""Iterative Non-Uniform MLP Stripping + Block-Influence Layer Reduction with Teacher Forward-KL Healing."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.unified_env import build_unified_suite
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.pruning.compact import (
    compact_drop_layers,
    compact_swiglu_mlps,
    compose_original_indices,
    compute_non_uniform_prune_ratios,
    load_pruned_model,
    save_pruned_model,
)
from cogcore.pruning.healing import HealConfig, run_cached_kl_healing, run_healing_sft
from cogcore.pruning.lora import inject_lora_layers, merge_lora_layers
from cogcore.pruning.scoring import get_decoder_layers, score_layer_block_influence, score_mlp_neurons


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def _chat(tok, user_msg: str, assistant_msg: str | None = None, *, system_msg: str | None = None) -> str | tuple[str, str]:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{system_msg}\n\n{user_msg}\nAssistant:" if system_msg else f"User: {user_msg}\nAssistant:"
    if assistant_msg is None:
        return prompt
    return (prompt, assistant_msg)


def _build_calib_and_heal_data(
    tok, slot1_dir: Path, bake_dir: Path, wp1_dir: Path, seed: int = 42, teacher_cot_jsonl: Path | None = None, code_calib_weight: int = 1
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    suite = load_phase0_suite(wp1_dir)
    gsm_tr = _read_jsonl(bake_dir / "gsm8k_train.jsonl", 160)
    rep_rows = _read_jsonl(slot1_dir / "general_instruct_replay.jsonl", 120)
    mbpp_tr = _read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 64)
    tool_tr = _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 64)
    cw = max(1, int(code_calib_weight))

    calib_reason: list[str] = list(suite.reason_calibration_texts[:64])
    calib_reason.extend(f"Question: {r['question']}\nSolution: {r['answer']}" for r in gsm_tr[:160])
    calib_reason.extend(f"User: {r['prompt']}\nAssistant: {r['completion']}" for r in rep_rows[:64])
    for _ in range(cw):
        calib_reason.extend(f"Task: {r['prompt']}\n```python\n{r['code']}\n```" for r in mbpp_tr[:64])
    calib_reason.extend(f"Tools: {json.dumps(r['tools'])}\nQuery: {r['question']}\nCall: {r['completion_json']}" for r in tool_tr[:64])
    math_calib = _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 64)
    for _ in range(cw):
        calib_reason.extend(
            f"Problem: {r['problem']}\nSolution: {r.get('solution') or r['answer']}"
            for r in math_calib
        )
    slot2_dir = slot1_dir.parent / "slot2_qwen3.5_9b"
    rft_p = (slot2_dir / "teacher_rft_qwen35_9b.jsonl") if (slot2_dir / "teacher_rft_qwen35_9b.jsonl").exists() else (slot1_dir / "teacher_rft_qwen35_9b.jsonl")
    if rft_p.exists():
        rft_caps = {"rft_ifeval": 64, "rft_code": 64 * cw, "rft_math": 64 * cw}
        rft_cnt = {k: 0 for k in rft_caps}
        for r in _read_jsonl(rft_p):
            d = str(r.get("domain") or "")
            if d in rft_caps and rft_cnt[d] < rft_caps[d]:
                calib_reason.append(f"User: {r['user_msg']}\nAssistant: {r['completion']}")
                rft_cnt[d] += 1
    s2v2_p = (slot2_dir / "stage2_v2_sft.jsonl") if (slot2_dir / "stage2_v2_sft.jsonl").exists() else (slot1_dir / "stage2_v2_sft.jsonl")
    if s2v2_p.exists():
        s2_caps = {"finance_v2": 64, "legal_v2": 32}
        s2_cnt = {k: 0 for k in s2_caps}
        for r in _read_jsonl(s2v2_p):
            d = str(r.get("domain") or "")
            if d in s2_caps and s2_cnt[d] < s2_caps[d]:
                calib_reason.append(f"User: {r['user_msg']}\nAssistant: {r['completion']}")
                s2_cnt[d] += 1
    calib_fact = list(suite.fact_calibration_texts[:128])

    heal_pairs: list[tuple[str, str]] = []
    for r in _read_jsonl(slot1_dir / "general_instruct_replay.jsonl", 2000):
        heal_pairs.append(_chat(tok, r["prompt"], f" {r['completion']}"))
    for r in _read_jsonl(bake_dir / "gsm8k_train.jsonl", 1200):
        heal_pairs.append(_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}", f" {r['answer']}"))
    for r in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 700):
        sol = str(r.get("solution") or f"\\boxed{{{r['answer']}}}")
        heal_pairs.append(_chat(tok, f"Solve concisely and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}", f" {sol}"))

    typing_hdr = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"
    for idx_c, r in enumerate(_read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 400)):
        if idx_c % 2 == 0 and r.get("entry_point") and f"def {r['entry_point']}" in str(r.get("code", "")):
            sig_line = next((ln for ln in str(r["code"]).splitlines() if ln.strip().startswith(f"def {r['entry_point']}")), f"def {r['entry_point']}():")
            he_prompt = f"{typing_hdr}\n{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
            heal_pairs.append(_chat(tok, f"Write clean Python code to solve the following task. Keep imports and output inside ```python``` fences.\n{he_prompt}", f"\n```python\n{typing_hdr}{r['code']}\n```"))
        else:
            sample_t = (r.get("test_list") or [""])[0]
            heal_pairs.append(_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}", f"\n```python\n{r['code']}\n```"))
    for r in _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 400):
        tools_js = json.dumps(r["tools"], ensure_ascii=True)
        heal_pairs.append(_chat(tok, f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}].", f" {r['completion_json']}"))

    unified = build_unified_suite(wp1_dir, seed=seed)
    cf_n, un_n = 0, 0
    for ep_it in unified["train"]:
        if cf_n >= 200 and un_n >= 100:
            break
        if ep_it.task == "counterfactual" and cf_n < 200 and "<evidence>" in ep_it.prompt:
            ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
            q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
            heal_pairs.append(_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}\nAnswer using ONLY the provided context.", f" {ep_it.answer}"))
            cf_n += 1
        elif ep_it.task == "unanswerable" and un_n < 100 and "<evidence>" in ep_it.prompt:
            ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
            q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
            heal_pairs.append(_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}\nIf the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer.", " Insufficient evidence to answer."))
            un_n += 1

    # Paired answerable vs. unrelated-context unanswerable examples over identical PubMedQA biomedical styles
    try:
        from datasets import load_dataset

        pm_all = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
        random.Random(seed).shuffle(pm_all)
        pm_valid = [
            pm_r for pm_r in pm_all[300:600]
            if str(pm_r.get("final_decision") or "").strip().lower() in {"yes", "no"}
            and "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
        ]
        sys_pair = "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
        for idx_p, pm_r in enumerate(pm_valid[:150]):
            ans_dec = str(pm_r["final_decision"]).strip().lower()
            ctx_txt = "\n".join(str(c).strip() for c in ((pm_r.get("context") or {}).get("contexts") or []) if str(c).strip())
            other = pm_valid[(idx_p + 1) % len(pm_valid)]
            other_txt = "\n".join(str(c).strip() for c in ((other.get("context") or {}).get("contexts") or []) if str(c).strip())
            heal_pairs.append(_chat(tok, f"Context:\n{ctx_txt[:1800]}\n\nQuestion: {pm_r['question']} Answer only yes, no, or maybe.", f" {ans_dec}", system_msg=sys_pair))
            heal_pairs.append(_chat(tok, f"Context:\n{other_txt[:1800]}\n\nQuestion: {pm_r['question']}", " Insufficient evidence to answer.", system_msg=sys_pair))
    except Exception:
        pass

    if teacher_cot_jsonl is not None and teacher_cot_jsonl.exists():
        for tc in _read_jsonl(teacher_cot_jsonl):
            if tc.get("user_msg") and tc.get("completion"):
                heal_pairs.append(_chat(tok, str(tc["user_msg"]), f" {str(tc['completion']).strip()}", system_msg=tc.get("system_msg")))

    random.Random(seed).shuffle(heal_pairs)
    return calib_fact, calib_reason, heal_pairs


def _configure_heal_trainable_params(model: torch.nn.Module, *, intermediate_mlp_only: bool) -> tuple[int, int]:
    """Freeze tied embeddings (and non-MLP weights on intermediate cuts) to keep peak VRAM <=19 GB."""
    for name, param in model.named_parameters():
        is_embed = "embed_tokens" in name or "lm_head" in name
        if is_embed:
            param.requires_grad_(False)
        elif intermediate_mlp_only:
            param.requires_grad_(".mlp." in name or "norm" in name)
        else:
            param.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _unfreeze_all(model: torch.nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(True)


def _load_4bit_teacher(teacher_id: str, device: torch.device):
    if device.type == "cuda":
        try:
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            return AutoModelForCausalLM.from_pretrained(
                teacher_id,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                local_files_only=True,
            )
        except Exception as exc:
            print(f"[ParetoPrune] 4-bit teacher fallback to bf16 ({exc})", flush=True)
    return AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.bfloat16, local_files_only=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-id", type=str, required=True, help="Unpruned parent CausalLM path or HF ID.")
    parser.add_argument("--init-from-dir", type=Path, default=None, help="Optional starting checkpoint (defaults to --teacher-id).")
    parser.add_argument("--orig-intermediate-size", type=int, default=None, help="Original unpruned MLP width (needed if --init-from-dir is already pruned).")
    parser.add_argument("--prune-method", type=str, default="ratio_wanda_contrastive")
    parser.add_argument("--contrastive-alpha", type=float, default=0.35, help="Contrastive denominator exponent/penalty forwarded as lam.")
    parser.add_argument("--code-calib-weight", type=int, default=1, help="Repeat factor for code/math calibration samples.")
    parser.add_argument("--schedule", type=str, default="", help="Comma-separated cum_ratio:heal_steps stages, e.g. '0.25:150,0.40:150,0.50:250'.")
    parser.add_argument("--non-uniform", action="store_true", help="Protect early/late syntax/logic layers and cut middle factual layers deeper.")
    parser.add_argument("--drop-layers-to", type=int, default=None, help="Optional target total decoder layers after BI ranking.")
    parser.add_argument("--drop-layer-indices", type=str, default=None, help="Optional explicit comma-separated layer indices to drop via compact_drop_layers.")
    parser.add_argument("--post-drop-heal-steps", type=int, default=300)
    parser.add_argument("--heal-only-steps", type=int, default=0, help="Optional standalone Stage 1 KL healing steps when resuming without pruning.")
    parser.add_argument("--kl-weight", type=float, default=0.85)
    parser.add_argument("--learning-rate", type=float, default=8.0e-6)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--teacher-cot-jsonl", type=Path, default=None)
    parser.add_argument("--cached-logits-dir", type=Path, default=None, help="Precomputed top-K teacher logit shards (avoids loading teacher GPU model).")
    parser.add_argument("--lora-rank", type=int, default=0, help="If >0, inject LoRA adapters for healing and merge before saving.")
    parser.add_argument("--lora-alpha", type=float, default=0.0, help="LoRA alpha (defaults to 2 * lora_rank).")
    parser.add_argument("--align-multiple", type=int, default=8, help="Round kept MLP widths down to a multiple of this alignment.")
    parser.add_argument("--score-batch-size", type=int, default=2)
    parser.add_argument("--score-max-length", type=int, default=384)
    parser.add_argument("--stop-after-one-stage", action="store_true", help="Exit cleanly after completing the next uncompleted schedule stage.")
    parser.add_argument("--cleanup-ckpts", action="store_true", help="Delete intermediate *_ckpt and stage_*_healed dirs after healed_model is exported.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for calibration shuffling, LoRA init, and healing.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-wall-minutes", type=float, default=300.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    seed_everything(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    stages: list[tuple[float, int]] = []
    if args.schedule.strip():
        for tok_s in args.schedule.split(","):
            r_s, h_s = tok_s.strip().split(":")
            stages.append((float(r_s), int(h_s)))

    init_src = str(args.init_from_dir.expanduser()) if args.init_from_dir else args.teacher_id
    start_stage_idx = 0
    for st_idx, (cum_ratio, _hs) in enumerate(stages):
        st_healed = out_dir / f"stage_{st_idx + 1}_mlp{int(round(cum_ratio * 100))}_healed"
        if (st_healed / "pruning_report.json").exists():
            init_src = str(st_healed)
            start_stage_idx = st_idx + 1
        else:
            break
    if start_stage_idx > 0:
        print(f"[ParetoPrune] Fast-forwarding to stage {start_stage_idx + 1}: loading {init_src}", flush=True)

    load_dev_map = "cuda:0" if device.type == "cuda" else None
    if Path(init_src).exists():
        student, tok = load_pruned_model(init_src, torch_dtype=torch.bfloat16, device_map=load_dev_map)
    else:
        tok = AutoTokenizer.from_pretrained(init_src, local_files_only=True)
        student = AutoModelForCausalLM.from_pretrained(
            init_src,
            dtype=torch.bfloat16,
            local_files_only=True,
            device_map=load_dev_map,
            low_cpu_mem_usage=bool(load_dev_map is not None),
        )
    if tok is None:
        tok = AutoTokenizer.from_pretrained(args.teacher_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    use_cached_kl = args.cached_logits_dir is not None
    if use_cached_kl:
        # Score calibration needs tiny slices, avoid loading full heal pairs when using precomputed teacher logit shards
        calib_fact, calib_reason, heal_pairs = _build_calib_and_heal_data(
            tok, slot1_dir, bake_dir, wp1_dir, seed=int(args.seed), code_calib_weight=int(args.code_calib_weight)
        )
    else:
        calib_fact, calib_reason, heal_pairs = _build_calib_and_heal_data(
            tok,
            slot1_dir,
            bake_dir,
            wp1_dir,
            seed=int(args.seed),
            teacher_cot_jsonl=args.teacher_cot_jsonl.expanduser() if args.teacher_cot_jsonl else None,
            code_calib_weight=int(args.code_calib_weight),
        )
    layers = get_decoder_layers(student)
    n_layers = len(layers)
    cur_widths = [int(l.mlp.down_proj.in_features) for l in layers]
    orig_inter = int(args.orig_intermediate_size) if args.orig_intermediate_size else max(cur_widths)
    if not args.orig_intermediate_size:
        teacher_cfg_p = Path(args.teacher_id).expanduser() / "config.json"
        if teacher_cfg_p.exists():
            orig_inter = int(json.loads(teacher_cfg_p.read_text(encoding="utf-8")).get("intermediate_size", orig_inter))

    prev_orig_indices: list[list[int]] | None = None
    if Path(init_src).exists():
        init_rep_p = Path(init_src) / "pruning_report.json"
        if init_rep_p.exists():
            init_rep = json.loads(init_rep_p.read_text(encoding="utf-8"))
            prev_orig_indices = init_rep.get("kept_orig_indices_per_layer")
            if prev_orig_indices is None and init_rep.get("kept_indices_per_layer") and int(init_rep.get("original_intermediate_size") or orig_inter) == orig_inter:
                prev_orig_indices = init_rep.get("kept_indices_per_layer")

    stage_logs: list[dict[str, Any]] = []
    last_report: Any = {
        "method": args.prune_method,
        "prune_ratio_requested": 0.0,
        "prune_ratio_actual": 1.0 - (sum(cur_widths) / float(n_layers * orig_inter)),
        "original_intermediate_size": orig_inter,
        "kept_intermediate_size": sum(cur_widths) // n_layers,
        "params_before": sum(p.numel() for p in student.parameters()),
        "params_after": sum(p.numel() for p in student.parameters()),
        "kept_intermediate_sizes": cur_widths,
        "kept_orig_indices_per_layer": prev_orig_indices,
    }
    stopped_early_stage = False

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        teacher_model = _load_4bit_teacher(args.teacher_id, device) if (args.kl_weight > 0.0 and not use_cached_kl) else None

        for st_idx in range(start_stage_idx, len(stages)):
            cum_ratio, heal_steps = stages[st_idx]
            if guard.should_stop():
                break
            st_name = f"stage_{st_idx + 1}_mlp{int(round(cum_ratio * 100))}"
            st_healed = out_dir / f"{st_name}_healed"

            if args.non_uniform:
                cum_ratios = compute_non_uniform_prune_ratios(n_layers, cum_ratio)
            else:
                cum_ratios = [cum_ratio] * n_layers

            align = max(1, int(args.align_multiple))
            cur_w_now = [int(l.mlp.down_proj.in_features) for l in get_decoder_layers(student)]
            inc_ratios: list[float] = []
            for l_i, cw in enumerate(cur_w_now):
                target_w = int(round(orig_inter * (1.0 - cum_ratios[l_i])))
                target_w = max(align, (target_w // align) * align)
                inc_r = max(0.0, min(0.9, 1.0 - (target_w / float(cw))))
                inc_ratios.append(inc_r)

            print(f"[ParetoPrune] {st_name}: scoring & slicing non_uniform={args.non_uniform} alpha={args.contrastive_alpha} code_w={args.code_calib_weight}...", flush=True)
            student.to(device)
            scores = score_mlp_neurons(
                student,
                tok,
                calib_fact,
                calib_reason,
                method=args.prune_method,
                lam=float(args.contrastive_alpha),
                batch_size=int(args.score_batch_size),
                max_length=int(args.score_max_length),
                device=device,
            )
            rep = compact_swiglu_mlps(
                student,
                scores,
                prune_ratio=cum_ratio,
                method=args.prune_method,
                align_multiple=align,
                non_uniform=args.non_uniform,
                per_layer_ratios=inc_ratios,
            )
            prev_orig_indices = compose_original_indices(prev_orig_indices, rep.kept_indices_per_layer)
            rep.kept_orig_indices_per_layer = prev_orig_indices
            last_report = rep
            is_intermediate_stage = (st_idx < len(stages) - 1) or (args.drop_layers_to is not None and int(args.drop_layers_to) < len(get_decoder_layers(student)))
            if int(args.lora_rank) > 0:
                eff_alpha = float(args.lora_alpha) if float(args.lora_alpha) > 0 else float(2 * int(args.lora_rank))
                tr_n = inject_lora_layers(student, rank=int(args.lora_rank), alpha=eff_alpha)
                tot_n = sum(p.numel() for p in student.parameters())
                print(f"[ParetoPrune] {st_name}: LoRA r={args.lora_rank} alpha={eff_alpha:.0f} trainable={tr_n:,}/{tot_n:,}", flush=True)
            else:
                tr_n, tot_n = _configure_heal_trainable_params(student, intermediate_mlp_only=is_intermediate_stage)
                print(f"[ParetoPrune] {st_name}: trainable={tr_n:,}/{tot_n:,} (intermediate_mlp_only={is_intermediate_stage})", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            cfg = HealConfig(
                max_steps=heal_steps,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                learning_rate=args.learning_rate,
                warmup_steps=min(40, max(5, heal_steps // 10)),
                max_length=args.max_length,
                save_every_steps=max(250, heal_steps // 2),
                log_every_steps=25,
                use_8bit_adam=True,
                gradient_checkpointing=True,
                kl_weight=args.kl_weight,
            )
            ckpt = AtomicCheckpointer(out_dir / f"{st_name}_ckpt", keep_last=1, keep_best=1)
            logger = MetricLogger(out_dir / f"{st_name}_logs", use_tensorboard=False)
            manifest = build_run_manifest({"stage": st_name, "cum_ratio": cum_ratio}, seed=int(args.seed), repo_dir=Path(__file__).resolve().parents[1])
            try:
                if use_cached_kl:
                    lora_ckpt = (out_dir / f"{st_name}_lora_ckpt.pt") if int(args.lora_rank) > 0 else None
                    hres = run_cached_kl_healing(
                        student,
                        args.cached_logits_dir,
                        cfg,
                        ckpt,
                        guard,
                        logger,
                        manifest,
                        device=device,
                        resume_from_latest=True,
                        lora_ckpt_path=lora_ckpt,
                    )
                else:
                    hres = run_healing_sft(student, tok, heal_pairs, cfg, ckpt, guard, logger, manifest, device=device, resume_from_latest=True, teacher_model=teacher_model)
            finally:
                logger.close()

            if int(args.lora_rank) > 0:
                n_merged = merge_lora_layers(student)
                print(f"[ParetoPrune] {st_name}: merged {n_merged} LoRA layers into dense weights.", flush=True)
            _unfreeze_all(student)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Keep tensors on current device for large (>4.5B) models so save_pretrained streams shards cleanly without a 16GB CPU copy
            if sum(p.numel() for p in student.parameters()) <= 4_500_000_000:
                student.to("cpu", dtype=torch.bfloat16)
            save_pruned_model(student, tok, rep, st_healed)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            stage_logs.append({"stage": st_name, "params": rep.params_after, "cum_ratio": cum_ratio, "heal": {k: v for k, v in hres.items() if k not in {"losses", "kl_losses"}}})
            if args.stop_after_one_stage and st_idx < len(stages) - 1:
                stopped_early_stage = True
                print(f"[ParetoPrune] --stop-after-one-stage: saved {st_healed}; exiting cleanly before next stage.", flush=True)
                break

        # Optional Standalone KL Healing (when refining an existing pruned checkpoint)
        if args.heal_only_steps > 0 and not stages and args.drop_layers_to is None and not guard.should_stop():
            if int(args.lora_rank) > 0:
                eff_alpha = float(args.lora_alpha) if float(args.lora_alpha) > 0 else float(2 * int(args.lora_rank))
                tr_h = inject_lora_layers(student, rank=int(args.lora_rank), alpha=eff_alpha)
                tot_h = sum(p.numel() for p in student.parameters())
                print(
                    f"[ParetoPrune] heal_only ({args.heal_only_steps} steps): LoRA r={args.lora_rank} "
                    f"alpha={eff_alpha:.0f} trainable={tr_h:,}/{tot_h:,}",
                    flush=True,
                )
            else:
                tr_h, tot_h = _configure_heal_trainable_params(student, intermediate_mlp_only=False)
                print(f"[ParetoPrune] heal_only ({args.heal_only_steps} steps): trainable={tr_h:,}/{tot_h:,}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            cfg_h = HealConfig(
                max_steps=args.heal_only_steps,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                learning_rate=args.learning_rate,
                warmup_steps=min(30, max(10, args.heal_only_steps // 10)),
                max_length=args.max_length,
                save_every_steps=max(100, args.heal_only_steps // 2),
                log_every_steps=25,
                use_8bit_adam=True,
                gradient_checkpointing=True,
                kl_weight=args.kl_weight,
            )
            ckpt_h = AtomicCheckpointer(out_dir / "heal_only_ckpt", keep_last=1, keep_best=1)
            log_h = MetricLogger(out_dir / "heal_only_logs", use_tensorboard=False)
            man_h = build_run_manifest({"stage": "heal_only", "init_src": init_src}, seed=int(args.seed), repo_dir=Path(__file__).resolve().parents[1])
            try:
                if use_cached_kl:
                    heal_lora_ckpt = (out_dir / "heal_only_lora_ckpt.pt") if int(args.lora_rank) > 0 else None
                    hres_o = run_cached_kl_healing(
                        student,
                        args.cached_logits_dir,
                        cfg_h,
                        ckpt_h,
                        guard,
                        log_h,
                        man_h,
                        device=device,
                        resume_from_latest=True,
                        lora_ckpt_path=heal_lora_ckpt,
                    )
                else:
                    hres_o = run_healing_sft(student, tok, heal_pairs, cfg_h, ckpt_h, guard, log_h, man_h, device=device, resume_from_latest=True, teacher_model=teacher_model)
            finally:
                log_h.close()
            if int(args.lora_rank) > 0:
                n_merged_h = merge_lora_layers(student)
                print(f"[ParetoPrune] heal_only: merged {n_merged_h} LoRA layers into dense weights.", flush=True)
            _unfreeze_all(student)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            stage_logs.append({"stage": "heal_only", "params": sum(p.numel() for p in student.parameters()), "heal": {k: v for k, v in hres_o.items() if k not in {"losses", "kl_losses"}}})

        # Optional Middle-Layer Reduction (Explicit indices or Block Influence) + Healing
        explicit_drop = {int(x.strip()) for x in str(args.drop_layer_indices).split(",") if x.strip()} if getattr(args, "drop_layer_indices", None) else set()
        want_layer_drop = (bool(explicit_drop) or (args.drop_layers_to is not None))
        if want_layer_drop and not stopped_early_stage and not guard.should_stop():
            n_now = len(get_decoder_layers(student))
            keep_list: list[int] | None = None
            bi_scores: list[float] = []
            if explicit_drop:
                keep_list = [i for i in range(n_now) if i not in explicit_drop]
                print(f"[ParetoPrune] Explicit layer drop {sorted(explicit_drop)} -> keeping {len(keep_list)}/{n_now} layers...", flush=True)
            elif args.drop_layers_to is not None and int(args.drop_layers_to) < n_now:
                target_l = int(args.drop_layers_to)
                print(f"[ParetoPrune] Computing ShortGPT Block Influence to drop {n_now} -> {target_l} layers...", flush=True)
                student.to(device)
                bi_scores = score_layer_block_influence(student, tok, calib_reason[:48], batch_size=2, max_length=256, device=device)
                end_keep = {0, 1, n_now - 2, n_now - 1}
                layer_types = getattr(student.config, "layer_types", None) or ["full_attention"] * n_now
                full_attn_mid = [i for i in range(2, n_now - 2) if layer_types[i] == "full_attention"]
                keep_set = set(end_keep)
                if len(keep_set) + len(full_attn_mid) <= target_l:
                    keep_set.update(full_attn_mid)
                mid_candidates = sorted([i for i in range(n_now) if i not in keep_set], key=lambda i: bi_scores[i], reverse=True)
                while len(keep_set) < target_l and mid_candidates:
                    keep_set.add(mid_candidates.pop(0))
                keep_list = sorted(keep_set)
            if keep_list is not None and len(keep_list) < n_now:
                drop_res = compact_drop_layers(student, keep_list)
                if int(args.lora_rank) > 0:
                    eff_alpha = float(args.lora_alpha) if float(args.lora_alpha) > 0 else float(2 * int(args.lora_rank))
                    tr_d = inject_lora_layers(student, rank=int(args.lora_rank), alpha=eff_alpha)
                    tot_d = sum(p.numel() for p in student.parameters())
                    print(f"[ParetoPrune] Dropped layers -> kept {keep_list} | params={drop_res['params_after']:,} | LoRA r={args.lora_rank} alpha={eff_alpha:.0f} trainable={tr_d:,}/{tot_d:,}", flush=True)
                else:
                    tr_d, tot_d = _configure_heal_trainable_params(student, intermediate_mlp_only=False)
                    print(f"[ParetoPrune] Dropped layers -> kept {keep_list} | params={drop_res['params_after']:,} | trainable={tr_d:,}/{tot_d:,}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                cfg_d = HealConfig(
                    max_steps=args.post_drop_heal_steps,
                    batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum,
                    learning_rate=args.learning_rate,
                    warmup_steps=20,
                    max_length=args.max_length,
                    save_every_steps=max(100, args.post_drop_heal_steps // 2),
                    log_every_steps=25,
                    use_8bit_adam=True,
                    gradient_checkpointing=True,
                    kl_weight=args.kl_weight,
                )
                ckpt_d = AtomicCheckpointer(out_dir / "drop_layers_ckpt", keep_last=1, keep_best=1)
                log_d = MetricLogger(out_dir / "drop_layers_logs", use_tensorboard=False)
                man_d = build_run_manifest({"stage": "drop_layers", "kept_layers": keep_list}, seed=int(args.seed), repo_dir=Path(__file__).resolve().parents[1])
                try:
                    if use_cached_kl:
                        dl_lora_ckpt = (out_dir / "drop_layers_lora_ckpt.pt") if int(args.lora_rank) > 0 else None
                        hres_d = run_cached_kl_healing(
                            student,
                            args.cached_logits_dir,
                            cfg_d,
                            ckpt_d,
                            guard,
                            log_d,
                            man_d,
                            device=device,
                            resume_from_latest=True,
                            lora_ckpt_path=dl_lora_ckpt,
                        )
                    else:
                        hres_d = run_healing_sft(student, tok, heal_pairs, cfg_d, ckpt_d, guard, log_d, man_d, device=device, resume_from_latest=True, teacher_model=teacher_model)
                finally:
                    log_d.close()
                if int(args.lora_rank) > 0:
                    n_dl_merged = merge_lora_layers(student)
                    print(f"[ParetoPrune] drop_layers: merged {n_dl_merged} LoRA layers into dense weights.", flush=True)
                _unfreeze_all(student)
                if prev_orig_indices is not None:
                    prev_orig_indices = [prev_orig_indices[i] for i in keep_list]
                if isinstance(last_report, dict):
                    last_report["kept_layer_indices"] = keep_list
                    last_report["params_after"] = drop_res["params_after"]
                    last_report["kept_orig_indices_per_layer"] = prev_orig_indices
                else:
                    last_report.kept_layer_indices = keep_list
                    last_report.params_after = drop_res["params_after"]
                    last_report.kept_orig_indices_per_layer = prev_orig_indices
                stage_logs.append({"stage": "drop_layers", **drop_res, "bi_scores": [round(x, 4) for x in bi_scores], "heal_steps": hres_d["completed_steps"]})

        if teacher_model is not None:
            del teacher_model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if not stopped_early_stage:
            healed_dir = out_dir / "healed_model"
            if sum(p.numel() for p in student.parameters()) <= 4_500_000_000:
                student.to("cpu", dtype=torch.bfloat16)
            save_pruned_model(student, tok, last_report, healed_dir)
            if args.cleanup_ckpts and not guard.should_stop():
                import shutil

                for sub in out_dir.iterdir():
                    if sub.is_dir() and (sub.name.endswith("_ckpt") or (sub.name.startswith("stage_") and sub.name.endswith("_healed"))):
                        shutil.rmtree(sub, ignore_errors=True)
                    elif sub.is_file() and sub.name.endswith("_lora_ckpt.pt"):
                        sub.unlink(missing_ok=True)

    summary = {
        "teacher_id": args.teacher_id,
        "init_src": init_src,
        "final_params": sum(p.numel() for p in student.parameters()),
        "healed_model_dir": str(out_dir / "healed_model"),
        "stages": stage_logs,
    }
    (out_dir / "pareto_prune_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
