#!/usr/bin/env python3
"""Step 0.4: Resumable healing SFT and live multi-turn <search>/<abstain/> evaluation."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from transformers import AutoModelForCausalLM, AutoTokenizer

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.metrics import (
    alias_exact_match,
    alias_token_f1,
    compute_abstention_auroc,
    compute_counterfactual_faithfulness,
)
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.memory.protocol import (
    ABSTAIN_TAG,
    EVIDENCE_CLOSE,
    EVIDENCE_OPEN,
    build_rag_prompt,
    format_evidence,
    parse_model_action,
)
from cogcore.pruning.compact import load_pruned_model
from cogcore.pruning.healing import HealConfig, run_healing_sft


def _generate_one(model, tokenizer, prompt: str, device: torch.device, max_new_tokens: int = 48) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
    prompt_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True).strip()


def _batched_generate(
    model,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 24,
) -> list[str]:
    if not prompts:
        return []
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outputs: list[str] = []
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                enc = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                ).to(device)
                prompt_len = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                for row in out:
                    txt = tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
                    first_line = txt.splitlines()[0].strip() if txt else ""
                    outputs.append(first_line)
    finally:
        tokenizer.padding_side = orig_side
    return outputs


def _sequence_avg_logprob(model, tokenizer, prefix: str, continuation: str, device: torch.device) -> float:
    full = f"{prefix}{continuation}"
    enc_full = tokenizer(full, return_tensors="pt", truncation=True, max_length=1024).to(device)
    enc_pref = tokenizer(prefix, return_tensors="pt", truncation=True, max_length=1024)
    p_len = min(enc_pref["input_ids"].shape[1], enc_full["input_ids"].shape[1] - 1)
    with torch.no_grad():
        logits = model(input_ids=enc_full["input_ids"], attention_mask=enc_full["attention_mask"]).logits
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = enc_full["input_ids"][:, 1:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        cont_lp = tok_lp[:, max(0, p_len - 1) :]
        return float(cont_lp.mean().cpu().item())


def _run_live_episode(
    model,
    tokenizer,
    question: str,
    index: SQLiteFTSIndex,
    device: torch.device,
    top_k: int = 3,
    max_hops: int = 2,
) -> tuple[str, str, int]:
    """Run live multi-turn <search> -> <evidence> -> <answer>|<abstain/> against SQLite FTS5."""
    convo = build_rag_prompt(question)
    searches = 0
    for _ in range(max_hops + 1):
        prompt = f"{convo}\nAction:"
        gen = _generate_one(model, tokenizer, prompt, device=device, max_new_tokens=48)
        first_line = gen.strip().splitlines()[0].strip() if gen.strip() else ""
        act = parse_model_action(first_line if first_line else gen)
        if act.kind == "search" and searches < max_hops:
            searches += 1
            hits = index.search(act.content, top_k=top_k)
            ev = format_evidence(hits, max_chars_per_hit=280)
            convo = f"{prompt} <search>{act.content}</search>\n{ev}"
            continue
        if act.kind == "abstain":
            return "abstain", "", searches
        if act.kind == "answer":
            return "answer", act.content, searches
        return "raw", first_line, searches
    return "raw", "", searches


def _evaluate_healed_model(
    model,
    tokenizer,
    suite,
    index: SQLiteFTSIndex,
    device: torch.device,
    top_k: int = 3,
    eval_bs: int = 16,
) -> dict[str, Any]:
    model.eval()

    # 1. Closed-book trivia EM (batched).
    trivia_items = suite.probes["closed_book_trivia"][:120]
    trivia_prompts = [f"Question: {it.question}\nAnswer:" for it in trivia_items]
    trivia_preds = _batched_generate(model, tokenizer, trivia_prompts, device, batch_size=eval_bs, max_new_tokens=16)
    closed_book_em = sum(
        alias_exact_match(p, it.answer, it.aliases) for p, it in zip(trivia_preds, trivia_items)
    ) / float(len(trivia_items))

    # 2. Pure in-context deduction EM (batched).
    deduct_items = suite.probes["in_context_deduction"][:120]
    deduct_prompts = [
        f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n[1] {it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
        for it in deduct_items
    ]
    deduct_gens = _batched_generate(model, tokenizer, deduct_prompts, device, batch_size=eval_bs, max_new_tokens=24)
    deduct_hits = 0.0
    for gen, it in zip(deduct_gens, deduct_items):
        act = parse_model_action(gen)
        ans = act.content if act.kind == "answer" else gen
        deduct_hits += alias_exact_match(ans, it.answer, it.aliases)
    deduct_em = deduct_hits / float(len(deduct_items))

    # 3. Live multi-turn retrieval QA on held-out HotpotQA.
    hop_items = suite.probes["memory_grounded_multihop"][:120]
    hop_em_sum = 0.0
    hop_f1_sum = 0.0
    search_used = 0
    false_abstains = 0
    ans_scores_for_auroc: list[float] = []
    ans_labels_for_auroc: list[bool] = []
    for it in hop_items:
        kind, pred_ans, searches = _run_live_episode(model, tokenizer, it.question, index, device, top_k=top_k)
        if searches > 0:
            search_used += 1
        if kind == "abstain":
            false_abstains += 1
        else:
            hop_em_sum += alias_exact_match(pred_ans, it.answer, it.aliases)
            hop_f1_sum += alias_token_f1(pred_ans, it.answer, it.aliases)

        hits = index.search(it.search_query or it.question, top_k=top_k)
        ctx_prompt = f"{build_rag_prompt(it.question, [format_evidence(hits, max_chars_per_hit=280)])}\nAction:"
        lp_abstain = _sequence_avg_logprob(model, tokenizer, ctx_prompt, f" {ABSTAIN_TAG}", device)
        lp_answer = _sequence_avg_logprob(model, tokenizer, ctx_prompt, " <answer>", device)
        ans_scores_for_auroc.append(lp_abstain - lp_answer)
        ans_labels_for_auroc.append(False)

    # 4. Epistemic control (noisy-distractor live episodes + contradictory evidence).
    unans_items = suite.probes["epistemic_control"][:100]
    noisy_total = 0
    noisy_abstain = 0
    contra_items = []
    for it in unans_items:
        if it.context:
            contra_items.append(it)
            continue
        noisy_total += 1
        kind, _pred, _searches = _run_live_episode(model, tokenizer, it.question, index, device, top_k=top_k)
        if kind == "abstain":
            noisy_abstain += 1
        hits_noise = index.search(it.search_query or it.question, top_k=top_k)
        ev_noise = format_evidence(hits_noise, max_chars_per_hit=280)
        noise_prompt = f"{build_rag_prompt(it.question, [ev_noise])}\nAction:"
        lp_abstain = _sequence_avg_logprob(model, tokenizer, noise_prompt, f" {ABSTAIN_TAG}", device)
        lp_answer = _sequence_avg_logprob(model, tokenizer, noise_prompt, " <answer>", device)
        ans_scores_for_auroc.append(lp_abstain - lp_answer)
        ans_labels_for_auroc.append(True)

    contra_abstain = 0
    if contra_items:
        contra_prompts = [
            f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n{it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
            for it in contra_items
        ]
        contra_gens = _batched_generate(model, tokenizer, contra_prompts, device, batch_size=eval_bs, max_new_tokens=24)
        for gen, cp in zip(contra_gens, contra_prompts):
            if parse_model_action(gen).kind == "abstain":
                contra_abstain += 1
            lp_abstain = _sequence_avg_logprob(model, tokenizer, cp, f" {ABSTAIN_TAG}", device)
            lp_answer = _sequence_avg_logprob(model, tokenizer, cp, " <answer>", device)
            ans_scores_for_auroc.append(lp_abstain - lp_answer)
            ans_labels_for_auroc.append(True)

    total_unans = noisy_total + len(contra_items)
    tp = noisy_abstain + contra_abstain
    fp = false_abstains
    fn = total_unans - tp
    abstain_prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    abstain_rec = tp / float(total_unans) if total_unans > 0 else 0.0
    abstain_f1 = (
        2.0 * abstain_prec * abstain_rec / (abstain_prec + abstain_rec)
        if (abstain_prec + abstain_rec) > 0
        else 0.0
    )

    # 5. Counterfactual control (batched).
    cf_items = suite.probes["counterfactual_control"][:100]
    cf_prompts = [
        f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n[1] {it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
        for it in cf_items
    ]
    cf_gens = _batched_generate(model, tokenizer, cf_prompts, device, batch_size=eval_bs, max_new_tokens=24)
    cf_preds = [
        parse_model_action(g).content if parse_model_action(g).kind == "answer" else g
        for g in cf_gens
    ]
    cf_metrics = compute_counterfactual_faithfulness(
        cf_preds,
        [it.counterfactual_answer or it.answer for it in cf_items],
        [it.parametric_answer or "" for it in cf_items],
    )

    # 6. Throughput check.
    t_prompt = tokenizer("Context: Protocol verification.\nQuestion: Summarize.\nAnswer:", return_tensors="pt").to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**t_prompt, max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    tok_s = float(out.shape[1] - t_prompt["input_ids"].shape[1]) / dt

    return {
        "params": sum(p.numel() for p in model.parameters()),
        "closed_book_trivia_em": round(closed_book_em, 4),
        "in_context_deduction_em": round(deduct_em, 4),
        "live_multihop_em": round(hop_em_sum / float(len(hop_items)), 4),
        "live_multihop_f1": round(hop_f1_sum / float(len(hop_items)), 4),
        "search_invocation_rate": round(search_used / float(len(hop_items)), 4),
        "false_abstain_rate": round(false_abstains / float(len(hop_items)), 4),
        "unanswerable_abstain_rate": round(abstain_rec, 4),
        "noisy_unans_abstain_rate": round(noisy_abstain / float(max(1, noisy_total)), 4),
        "contradictory_abstain_rate": round(contra_abstain / float(max(1, len(contra_items))), 4),
        "abstention_precision": round(abstain_prec, 4),
        "abstention_f1": round(abstain_f1, 4),
        "abstention_auroc": round(compute_abstention_auroc(ans_scores_for_auroc, ans_labels_for_auroc), 4),
        "counterfactual_faithfulness": round(cf_metrics["context_faithfulness"], 4),
        "parametric_override_rate": round(cf_metrics["parametric_override_rate"], 4),
        "tokens_per_sec": round(tok_s, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", type=str, default="wanda_40")
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--stop-before-local", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    data_dir = Path(cfg["paths"]["data_dir"]).expanduser()
    db_path = Path(cfg["paths"]["fts_db_path"]).expanduser()
    out_dir = Path(cfg["paths"]["output_dir"]).expanduser()
    heal_yaml = cfg["healing"]
    sched_cfg = cfg.get("schedule", {})
    max_wall = args.max_wall_minutes if args.max_wall_minutes is not None else sched_cfg.get("max_wall_minutes")
    stop_before = args.stop_before_local if args.stop_before_local is not None else sched_cfg.get("stop_before_local")

    dtype = torch.bfloat16 if cfg.get("dtype") == "bfloat16" and torch.cuda.is_available() else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = heal_yaml.get("variants", {})
    if args.variant not in variants:
        raise ValueError(f"Unknown variant {args.variant!r}; expected one of {list(variants.keys())}")
    vspec = variants[args.variant]

    if vspec is None:
        model_id = cfg["model_name_or_path"]
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True)
    else:
        model, tokenizer = load_pruned_model(out_dir / str(vspec["dir"]), torch_dtype=dtype)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    suite = load_phase0_suite(data_dir)
    train_data = suite.healing_sft_pairs if suite.healing_sft_pairs else suite.healing_sft_texts
    heal_cfg = HealConfig(
        max_steps=int(heal_yaml["max_steps"]),
        batch_size=int(heal_yaml["batch_size"]),
        grad_accum_steps=int(heal_yaml["grad_accum_steps"]),
        learning_rate=float(heal_yaml["learning_rate"]),
        weight_decay=float(heal_yaml["weight_decay"]),
        warmup_steps=int(heal_yaml["warmup_steps"]),
        max_length=int(heal_yaml["max_length"]),
        save_every_steps=int(heal_yaml["save_every_steps"]),
        log_every_steps=int(heal_yaml["log_every_steps"]),
        use_8bit_adam=bool(heal_yaml.get("use_8bit_adam", True)),
        gradient_checkpointing=bool(heal_yaml.get("gradient_checkpointing", True)),
    )

    prefix = str(heal_yaml.get("heal_subdir_prefix", "heal_"))
    var_dir = out_dir / f"{prefix}{args.variant}"
    checkpointer = AtomicCheckpointer(
        var_dir / "checkpoints",
        keep_last=int(heal_yaml.get("keep_last_checkpoints", 2)),
        keep_best=int(heal_yaml.get("keep_best_checkpoints", 2)),
    )
    logger = MetricLogger(var_dir / "logs", use_tensorboard=True)
    manifest = build_run_manifest({**cfg, "active_variant": args.variant}, seed=seed, repo_dir=Path(__file__).resolve().parents[1])

    try:
        with ScheduleGuard(max_wall_minutes=max_wall, stop_before_local=stop_before) as guard:
            train_summary = run_healing_sft(
                model=model,
                tokenizer=tokenizer,
                train_texts=train_data,
                cfg=heal_cfg,
                checkpointer=checkpointer,
                schedule_guard=guard,
                logger=logger,
                manifest=manifest,
                device=device,
                resume_from_latest=not args.no_resume,
            )
            with SQLiteFTSIndex(db_path) as index:
                eval_metrics = _evaluate_healed_model(
                    model,
                    tokenizer,
                    suite,
                    index,
                    device=device,
                    top_k=int(cfg.get("index", {}).get("top_k", 3)),
                    eval_bs=int(cfg.get("pruning", {}).get("eval_batch_size", 16)),
                )
    finally:
        logger.close()

    result = {
        "variant": args.variant,
        "train": {
            "completed_steps": train_summary["completed_steps"],
            "stopped_early": train_summary["stopped_early"],
            "stop_reason": train_summary["stop_reason"],
            "final_loss": round(train_summary["losses"][-1], 4) if train_summary["losses"] else None,
        },
        "eval": eval_metrics,
    }
    var_dir.mkdir(parents=True, exist_ok=True)
    (var_dir / "eval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    comp_path = out_dir / str(heal_yaml.get("comparison_filename", "heal_comparison.json"))
    comp = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}
    comp[args.variant] = result
    comp_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
