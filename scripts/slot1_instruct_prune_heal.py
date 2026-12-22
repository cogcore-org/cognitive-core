#!/usr/bin/env python3
"""Slot 1 GPU Script: Multi-Capability Pruning Sweep & Prompt-Masked Healing on Instruct Backbones."""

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
from cogcore.eval.four_pillar import (
    grade_code_item,
    grade_gsm8k_item,
    grade_ifeval_item,
    grade_mcq_item,
    grade_tool_call_item,
)
from cogcore.eval.metrics import alias_exact_match
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.pruning.compact import compact_swiglu_mlps, save_pruned_model
from cogcore.pruning.healing import HealConfig, run_healing_sft
from cogcore.pruning.scoring import score_mlp_neurons


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


def _chat(tok, user_msg: str, assistant_msg: str | None = None) -> str | tuple[str, str]:
    msgs = [{"role": "user", "content": user_msg}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"User: {user_msg}\nAssistant:"
    if assistant_msg is None:
        return prompt
    return (prompt, assistant_msg)


@torch.no_grad()
def _quick_sweep_eval(model, tok, slot1_dir: Path, bake_dir: Path, wp1_dir: Path, device: torch.device, n_eval: int = 60) -> dict[str, float]:
    model.to(device).eval()
    suite = load_phase0_suite(wp1_dir)

    def _gen(prompt: str, max_tok: int = 128) -> str:
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        p_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txt = tok.decode(out[0, p_len:], skip_special_tokens=True).strip()
        return txt.split("</think>", 1)[-1].strip() if "</think>" in txt else txt

    # 1. Closed-book trivia recall (lower = better fact stripping)
    tr_ok = 0.0
    tr_items = _read_jsonl(bake_dir / "triviaqa_val.jsonl", n_eval)
    for r in tr_items:
        raw = _gen(f"Answer concisely in a few words.\nQuestion: {r['question']}\nAnswer:", max_tok=24)
        tr_ok += alias_exact_match(raw, r["answer"], r.get("aliases") or [r["answer"]])

    # 2. General reasoning + math + IFEval retention
    gsm_ok, arc_ok, ife_ok = 0.0, 0.0, 0.0
    gsm_items = _read_jsonl(bake_dir / "gsm8k_test.jsonl", n_eval)
    for r in gsm_items:
        p = _chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}")
        gsm_ok += grade_gsm8k_item(_gen(str(p), max_tok=160), r["answer"])

    arc_items = _read_jsonl(slot1_dir / "arc_challenge_test.jsonl", n_eval)
    for r in arc_items:
        opts = "\n".join(f"({l}) {t}" for l, t in zip(r["choices_label"], r["choices_text"]))
        p = _chat(tok, f"Choose the single best option letter.\n{r['question']}\n{opts}")
        arc_ok += grade_mcq_item(_gen(str(p), max_tok=24), r["answerKey"], r["choices_text"])

    if_items = _read_jsonl(slot1_dir / "ifeval_test.jsonl", n_eval)
    for r in if_items:
        p = _chat(tok, r["prompt"])
        ife_ok += grade_ifeval_item(_gen(str(p), max_tok=192), r["instruction_id_list"], r["kwargs"])["inst_strict_acc"]

    # 3. Coding + Tool Calling retention check
    mb_ok, bfcl_ok = 0.0, 0.0
    mb_items = _read_jsonl(slot1_dir / "mbpp_test.jsonl", min(20, n_eval))
    for r in mb_items:
        sample_t = (r.get("test_list") or [""])[0]
        p = _chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}")
        mb_ok += grade_code_item(_gen(str(p), max_tok=256), r["test_code"], r.get("entry_point"))["passed"]

    bfcl_items = _read_jsonl(slot1_dir / "bfcl_eval.jsonl", min(20, n_eval))
    for r in bfcl_items:
        tools_js = json.dumps(r["tools"], ensure_ascii=True)
        p = _chat(tok, f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}].")
        bfcl_ok += grade_tool_call_item(_gen(str(p), max_tok=160), r["expected_calls"], r.get("tools"))["exact_match"]

    return {
        "closed_book_trivia": round(tr_ok / max(1, len(tr_items)), 4),
        "gsm8k": round(gsm_ok / max(1, len(gsm_items)), 4),
        "arc_challenge": round(arc_ok / max(1, len(arc_items)), 4),
        "ifeval_inst": round(ife_ok / max(1, len(if_items)), 4),
        "mbpp": round(mb_ok / max(1, len(mb_items)), 4),
        "bfcl": round(bfcl_ok / max(1, len(bfcl_items)), 4),
        "deduction_count": len(suite.probes.get("in_context_deduction", [])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--prune-ratios", type=str, default="0.20,0.30,0.40,0.50")
    parser.add_argument("--skip-sweep-ratio", type=float, default=None, help="Skip sweep and prune+heal directly at this ratio.")
    parser.add_argument("--heal-steps", type=int, default=300)
    parser.add_argument("--heal-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--kl-weight", type=float, default=0.85, help="Forward-KL weight to frozen unpruned parent teacher.")
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--learning-rate", type=float, default=8.0e-6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-wall-minutes", type=float, default=180.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Build Multi-Capability Calibration Corpus (STRICTLY disjoint from eval sets: gsm8k_train + replay + mbpp_train + tool_use_train + wp1 deduction)
    suite = load_phase0_suite(wp1_dir)
    gsm_tr = _read_jsonl(bake_dir / "gsm8k_train.jsonl", 80)
    rep_rows = _read_jsonl(slot1_dir / "general_instruct_replay.jsonl", 120)
    mbpp_tr = _read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 64)
    tool_tr = _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 64)
    calib_reason_texts: list[str] = list(suite.reason_calibration_texts[:64])
    calib_reason_texts.extend(f"Question: {r['question']}\nSolution: {r['answer']}" for r in gsm_tr[:64])
    calib_reason_texts.extend(f"User: {r['prompt']}\nAssistant: {r['completion']}" for r in rep_rows[:64])
    calib_reason_texts.extend(f"Task: {r['prompt']}\n```python\n{r['code']}\n```" for r in mbpp_tr[:64])
    calib_reason_texts.extend(f"Tools: {json.dumps(r['tools'])}\nQuery: {r['question']}\nCall: {r['completion_json']}" for r in tool_tr[:64])
    calib_fact_texts = list(suite.fact_calibration_texts[:128])

    ratios = [float(x.strip()) for x in args.prune_ratios.split(",") if x.strip()]
    sweep_results: dict[str, Any] = {}
    best_ratio = ratios[0]
    best_score = -1e9

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        print(f"[Slot1 Prune] Scoring MLP neurons on {args.model_id}...", flush=True)
        base_full = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, local_files_only=True).to(device)
        scores = score_mlp_neurons(
            base_full, tok, calib_fact_texts, calib_reason_texts,
            method="wanda_reason", batch_size=2, max_length=384, device=device,
        )
        if args.skip_sweep_ratio is not None:
            best_ratio = float(args.skip_sweep_ratio)
            del base_full
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            sweep_results["unpruned_quick"] = _quick_sweep_eval(base_full, tok, slot1_dir, bake_dir, wp1_dir, device, n_eval=40)
            unp_triv = max(1e-4, sweep_results["unpruned_quick"]["closed_book_trivia"])
            uq = sweep_results["unpruned_quick"]
            unp_gen = max(1e-4, (uq["gsm8k"] + uq["arc_challenge"] + uq["ifeval_inst"] + uq["mbpp"] + uq["bfcl"]) / 5.0)
            (out_dir / "sweep_results.json").write_text(json.dumps(sweep_results, indent=2), encoding="utf-8")
            del base_full
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for ratio in ratios:
                if guard.should_stop():
                    break
                m = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, local_files_only=True)
                rep = compact_swiglu_mlps(m, scores, prune_ratio=ratio, method="wanda_reason")
                ev = _quick_sweep_eval(m, tok, slot1_dir, bake_dir, wp1_dir, device, n_eval=40)
                triv_drop = 1.0 - (ev["closed_book_trivia"] / unp_triv)
                gen_ret = ((ev["gsm8k"] + ev["arc_challenge"] + ev["ifeval_inst"] + ev["mbpp"] + ev["bfcl"]) / 5.0) / unp_gen
                sweep_results[f"prune_{ratio:.2f}"] = {"params": rep.params_after, "trivia_drop": round(triv_drop, 4), "general_retention": round(gen_ret, 4), **ev}
                (out_dir / "sweep_results.json").write_text(json.dumps(sweep_results, indent=2), encoding="utf-8")
                comp = (gen_ret * 2.0 + triv_drop) if triv_drop >= 0.75 else (gen_ret + triv_drop - 1.0)
                if comp > best_score:
                    best_score = comp
                    best_ratio = ratio
                del m
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        print(f"[Slot1 Heal] Selected prune_ratio={best_ratio:.2f}; saving compacted core and running KL-distilled Instruct healing...", flush=True)
        pruned_dir = out_dir / f"pruned_wanda_{int(best_ratio * 100)}"
        m_win = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, local_files_only=True)
        rep_win = compact_swiglu_mlps(m_win, scores, prune_ratio=best_ratio, method="wanda_reason")
        save_pruned_model(m_win, tok, rep_win, pruned_dir)
        del m_win

        use_kl = args.kl_weight > 0.0
        if args.heal_dtype == "fp32":
            heal_dtype = torch.float32
        elif args.heal_dtype == "bf16" or use_kl:
            heal_dtype = torch.bfloat16
        else:
            heal_dtype = torch.float32 if rep_win.params_after < 2_000_000_000 else torch.bfloat16

        print(f"[Slot1 Heal] params_after={rep_win.params_after:,}, heal_dtype={heal_dtype}, kl_weight={args.kl_weight}", flush=True)
        m_heal = AutoModelForCausalLM.from_pretrained(str(pruned_dir), torch_dtype=heal_dtype)
        teacher_model = None
        if use_kl:
            if rep_win.params_after > 2_000_000_000 and device.type == "cuda":
                try:
                    from transformers import BitsAndBytesConfig

                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                    )
                    teacher_model = AutoModelForCausalLM.from_pretrained(
                        args.model_id,
                        quantization_config=bnb_cfg,
                        device_map={"": 0},
                        local_files_only=True,
                    )
                except Exception as exc:
                    print(f"[Slot1 Heal] 4-bit teacher fallback to bf16 ({exc})", flush=True)
                    teacher_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, local_files_only=True)
            else:
                teacher_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, local_files_only=True)

        # Clean chat-template healing mix (ZERO raw -Base XML conflicts; reinforces chat abstention & docstring completion)
        heal_pairs: list[tuple[str, str]] = []
        for r in _read_jsonl(slot1_dir / "general_instruct_replay.jsonl", 900):
            heal_pairs.append(_chat(tok, r["prompt"], f" {r['completion']}"))
        for r in _read_jsonl(bake_dir / "gsm8k_train.jsonl", 450):
            heal_pairs.append(_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}", f" {r['answer']}"))
        for r in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 300):
            sol = str(r.get("solution") or f"\\boxed{{{r['answer']}}}")
            heal_pairs.append(_chat(tok, f"Solve concisely and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}", f" {sol}"))
        for idx_c, r in enumerate(_read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 350)):
            if idx_c % 2 == 0 and r.get("entry_point") and f"def {r['entry_point']}" in str(r.get("code", "")):
                sig_line = next((ln for ln in str(r["code"]).splitlines() if ln.strip().startswith(f"def {r['entry_point']}")), f"def {r['entry_point']}():")
                he_prompt = f"{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
                heal_pairs.append(_chat(tok, f"Write clean Python code to solve the following task. Output Python code inside ```python``` fences.\n{he_prompt}", f"\n```python\n{r['code']}\n```"))
            else:
                sample_t = (r.get("test_list") or [""])[0]
                heal_pairs.append(_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}", f"\n```python\n{r['code']}\n```"))
        for r in _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 350):
            tools_js = json.dumps(r["tools"], ensure_ascii=True)
            heal_pairs.append(_chat(tok, f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}].", f" {r['completion_json']}"))

        # Add 150 chat-formatted counterfactual & unanswerable abstention examples from WP1 train split
        unified = build_unified_suite(wp1_dir, seed=42)
        faith_chat_n = 0
        for ep_it in unified["train"]:
            if faith_chat_n >= 150:
                break
            if ep_it.task == "counterfactual" and "<evidence>" in ep_it.prompt:
                ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
                q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
                heal_pairs.append(_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}\nAnswer using ONLY the provided context.", f" {ep_it.answer}"))
                faith_chat_n += 1
            elif ep_it.task == "unanswerable" and "<evidence>" in ep_it.prompt:
                ctx_raw = ep_it.prompt.split("<evidence>\n", 1)[-1].split("\n</evidence>", 1)[0]
                q_raw = ep_it.prompt.split("Question:", 1)[-1].split("\n", 1)[0].strip()
                heal_pairs.append(_chat(tok, f"Context:\n{ctx_raw}\n\nQuestion: {q_raw}\nIf the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer.", " Insufficient evidence to answer."))
                faith_chat_n += 1

        random.Random(42).shuffle(heal_pairs)

        cfg = HealConfig(
            max_steps=args.heal_steps, batch_size=args.batch_size, grad_accum_steps=args.grad_accum,
            learning_rate=args.learning_rate, warmup_steps=25, max_length=args.max_length,
            save_every_steps=150, log_every_steps=25, use_8bit_adam=True, gradient_checkpointing=True,
            kl_weight=args.kl_weight,
        )
        ckpt = AtomicCheckpointer(out_dir / "heal_checkpoints", keep_last=2, keep_best=1)
        logger = MetricLogger(out_dir / "heal_logs", use_tensorboard=False)
        manifest = build_run_manifest({"stage": "slot1_instruct_prune_heal", "model_id": args.model_id, "best_ratio": best_ratio, "heal_dtype": str(heal_dtype), "kl_weight": args.kl_weight}, seed=42, repo_dir=Path(__file__).resolve().parents[1])
        try:
            heal_res = run_healing_sft(m_heal, tok, heal_pairs, cfg, ckpt, guard, logger, manifest, device=device, resume_from_latest=True, teacher_model=teacher_model)
        finally:
            logger.close()
            if teacher_model is not None:
                del teacher_model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        healed_dir = out_dir / "healed_model"
        save_pruned_model(m_heal.to("cpu", dtype=torch.bfloat16), tok, rep_win, healed_dir)

    res = {"model_id": args.model_id, "selected_prune_ratio": best_ratio, "healed_model_dir": str(out_dir / "healed_model"), "sweep": sweep_results, "heal": heal_res}
    (out_dir / "prune_heal_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
