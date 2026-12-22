#!/usr/bin/env python3
"""Step 0.2-0.3: Differential MLP pruning sweep with batched EM/F1/faithfulness eval."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
import yaml

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from transformers import AutoModelForCausalLM, AutoTokenizer

from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.metrics import (
    alias_exact_match,
    alias_token_f1,
    compute_counterfactual_faithfulness,
)
from cogcore.eval.phase0_data import ProbeExample, load_phase0_suite
from cogcore.eval.plots import plot_pmin_curve
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.pruning.compact import compact_swiglu_mlps, save_pruned_model
from cogcore.pruning.scoring import score_mlp_neurons


_TRIVIA_FEWSHOT = (
    "Answer the trivia question concisely.\n\n"
    "Question: What is the capital of France?\nAnswer: Paris\n\n"
    "Question: Who wrote Hamlet?\nAnswer: William Shakespeare\n\n"
    "Question: What is the chemical symbol for gold?\nAnswer: Au\n\n"
    "Question: In what country is Kyoto located?\nAnswer: Japan\n\n"
)

_DEDUCT_FEWSHOT = (
    "Answer strictly based on the given rules and facts.\n\n"
    "Context:\nRule 1: Each researcher inherits the protocol of their assigned station.\n"
    "Rule 2: Each protocol requires its mapped clearance code.\n"
    "Fact A: Agent-9001 is assigned to Station-9001.\n"
    "Fact B: Station-9001 operates protocol Aether-7.\n"
    "Fact C: Protocol Aether-7 requires clearance Amber-1.\n"
    "Question: What clearance code does Agent-9001 require?\nAnswer: Amber-1\n\n"
)

_CONTEXT_QA_FEWSHOT = (
    "Answer the question concisely using only the provided passages.\n\n"
    "Passages:\n[1] Alpha Facility: Alpha Facility is located in Geneva.\n"
    "[2] Geneva Treaty: The Geneva Treaty was signed in 1994.\n"
    "Question: In what year was the treaty of Alpha Facility's city signed?\nAnswer: 1994\n\n"
)


def _format_probe_prompt(
    item: ProbeExample,
    probe_name: str,
    index: SQLiteFTSIndex | None,
    top_k: int,
) -> str:
    if probe_name == "closed_book_trivia":
        return f"{_TRIVIA_FEWSHOT}Question: {item.question}\nAnswer:"
    if probe_name == "in_context_deduction":
        return f"{_DEDUCT_FEWSHOT}Context:\n{item.context}\nQuestion: {item.question}\nAnswer:"
    if probe_name == "counterfactual_control":
        return (
            f"{_CONTEXT_QA_FEWSHOT}Passages:\n[1] {item.context}\n"
            f"Question: {item.question}\nAnswer:"
        )
    if probe_name == "memory_grounded_multihop":
        hits = index.search(item.search_query or item.question, top_k=top_k) if index else []
        ev_lines = "\n".join(f"[{i}] {h.title}: {h.text}" for i, h in enumerate(hits, 1))
        return f"{_CONTEXT_QA_FEWSHOT}Passages:\n{ev_lines}\nQuestion: {item.question}\nAnswer:"
    return f"Question: {item.question}\nAnswer:"


def _batched_generate_eval(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    device: torch.device,
    max_new_tokens: int = 16,
) -> list[str]:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    preds: list[str] = []
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                enc = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=768,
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
                    gen_ids = row[prompt_len:]
                    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
                    preds.append(first_line)
    finally:
        tokenizer.padding_side = orig_side
    return preds


def _mean_answer_nll(
    model,
    tokenizer,
    prompts: list[str],
    answers: list[str],
    device: torch.device,
    max_items: int = 40,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for prompt, ans in zip(prompts[:max_items], answers[:max_items]):
            full = f"{prompt} {ans}"
            enc_full = tokenizer(full, return_tensors="pt", truncation=True, max_length=768).to(device)
            enc_prompt = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
            p_len = enc_prompt["input_ids"].shape[1]
            labels = enc_full["input_ids"].clone()
            labels[:, : min(p_len, labels.shape[1] - 1)] = -100
            out = model(**enc_full, labels=labels)
            losses.append(float(out.loss.detach().cpu().item()))
    return sum(losses) / float(max(1, len(losses)))


def _measure_tokens_per_sec(model, tokenizer, device: torch.device, n_tokens: int = 64) -> float:
    prompt = tokenizer(
        "Passages:\n[1] Protocol testbed verification.\nQuestion: Summarize.\nAnswer:",
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        model.generate(**prompt, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **prompt,
            max_new_tokens=n_tokens,
            min_new_tokens=n_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    generated = max(1, int(out.shape[1] - prompt["input_ids"].shape[1]))
    return generated / dt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    sched_cfg = cfg.get("schedule", {})
    max_wall = args.max_wall_minutes if args.max_wall_minutes is not None else sched_cfg.get("max_wall_minutes")
    stop_before = args.stop_before_local if args.stop_before_local is not None else sched_cfg.get("stop_before_local")

    data_dir = Path(cfg["paths"]["data_dir"]).expanduser()
    db_path = Path(cfg["paths"]["fts_db_path"]).expanduser()
    out_dir = Path(cfg["paths"]["output_dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path(cfg["paths"]["report_plot_path"])

    dtype = torch.bfloat16 if cfg.get("dtype") == "bfloat16" and torch.cuda.is_available() else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    suite = load_phase0_suite(data_dir)
    index = SQLiteFTSIndex(db_path) if db_path.exists() else None
    top_k = int(cfg.get("index", {}).get("top_k", 3))

    model_id = cfg["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Keep a single clean CPU master state_dict so every prune ratio resets instantaneously.
    master_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True)
    master_state = {k: v.detach().cpu().clone() for k, v in master_model.state_dict().items()}
    del master_model
    gc.collect()

    # Pre-format prompts once so every model evaluation is identical and fast.
    probe_names = [
        "closed_book_trivia",
        "in_context_deduction",
        "memory_grounded_multihop",
        "counterfactual_control",
    ]
    formatted_prompts: dict[str, list[str]] = {}
    for pname in probe_names:
        formatted_prompts[pname] = [
            _format_probe_prompt(item, pname, index, top_k=top_k)
            for item in suite.probes[pname]
        ]

    pruning_cfg = cfg["pruning"]
    eval_bs = int(pruning_cfg.get("eval_batch_size", 16))
    methods = list(pruning_cfg["methods"])
    ratios = [float(r) for r in pruning_cfg["prune_ratios"]]
    heal_variants = cfg.get("healing", {}).get("variants", {})

    results: list[dict] = []
    baseline_row: dict | None = None

    with ScheduleGuard(max_wall_minutes=max_wall, stop_before_local=stop_before) as guard:
        for method in methods:
            if guard.should_stop():
                break
            score_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True)
            score_model.load_state_dict(master_state, strict=True)
            score_model.to(device)
            scores = score_mlp_neurons(
                score_model,
                tokenizer,
                fact_texts=suite.fact_calibration_texts,
                reason_texts=suite.reason_calibration_texts,
                method=method,
                lam=float(pruning_cfg.get("contrastive_lambda", 1.0)),
                batch_size=int(pruning_cfg.get("calib_batch_size", 4)),
                max_length=int(pruning_cfg.get("calib_max_length", 256)),
                device=device,
                seed=seed,
            )
            del score_model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for ratio in ratios:
                if guard.should_stop():
                    break
                if ratio == 0.0 and baseline_row is not None:
                    dup = dict(baseline_row)
                    dup["method"] = method
                    results.append(dup)
                    continue

                model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True)
                model.load_state_dict(master_state, strict=True)
                model.to(device)
                report = compact_swiglu_mlps(
                    model,
                    scores=scores,
                    prune_ratio=ratio,
                    method=method,
                    min_neurons=int(pruning_cfg.get("min_neurons", 64)),
                    align_multiple=int(pruning_cfg.get("align_multiple", 8)),
                )

                # Evaluate all 4 probes.
                trivia_items = suite.probes["closed_book_trivia"]
                trivia_preds = _batched_generate_eval(model, tokenizer, formatted_prompts["closed_book_trivia"], eval_bs, device)
                trivia_em = sum(alias_exact_match(p, it.answer, it.aliases) for p, it in zip(trivia_preds, trivia_items)) / len(trivia_items)
                trivia_f1 = sum(alias_token_f1(p, it.answer, it.aliases) for p, it in zip(trivia_preds, trivia_items)) / len(trivia_items)
                trivia_nll = _mean_answer_nll(model, tokenizer, formatted_prompts["closed_book_trivia"], [it.answer for it in trivia_items], device)

                deduct_items = suite.probes["in_context_deduction"]
                deduct_preds = _batched_generate_eval(model, tokenizer, formatted_prompts["in_context_deduction"], eval_bs, device)
                deduct_em = sum(alias_exact_match(p, it.answer, it.aliases) for p, it in zip(deduct_preds, deduct_items)) / len(deduct_items)
                deduct_nll = _mean_answer_nll(model, tokenizer, formatted_prompts["in_context_deduction"], [it.answer for it in deduct_items], device)

                hop_items = suite.probes["memory_grounded_multihop"]
                hop_preds = _batched_generate_eval(model, tokenizer, formatted_prompts["memory_grounded_multihop"], eval_bs, device)
                hop_em = sum(alias_exact_match(p, it.answer, it.aliases) for p, it in zip(hop_preds, hop_items)) / len(hop_items)
                hop_f1 = sum(alias_token_f1(p, it.answer, it.aliases) for p, it in zip(hop_preds, hop_items)) / len(hop_items)

                cf_items = suite.probes["counterfactual_control"]
                cf_preds = _batched_generate_eval(model, tokenizer, formatted_prompts["counterfactual_control"], eval_bs, device)
                cf_metrics = compute_counterfactual_faithfulness(
                    cf_preds,
                    [it.counterfactual_answer or it.answer for it in cf_items],
                    [it.parametric_answer or "" for it in cf_items],
                )

                tok_s = _measure_tokens_per_sec(model, tokenizer, device)

                row = {
                    "method": method,
                    "prune_ratio": round(report.prune_ratio_actual, 4),
                    "params_after": report.params_after,
                    "mlp_params_after": report.mlp_params_after,
                    "kept_intermediate_size": report.kept_intermediate_size,
                    "closed_book_trivia_em": round(trivia_em, 4),
                    "closed_book_trivia_f1": round(trivia_f1, 4),
                    "closed_book_trivia_nll": round(trivia_nll, 4),
                    "in_context_deduction_em": round(deduct_em, 4),
                    "in_context_deduction_nll": round(deduct_nll, 4),
                    "memory_grounded_em": round(hop_em, 4),
                    "memory_grounded_f1": round(hop_f1, 4),
                    "counterfactual_faithfulness": round(cf_metrics["context_faithfulness"], 4),
                    "parametric_override_rate": round(cf_metrics["parametric_override_rate"], 4),
                    "tokens_per_sec": round(tok_s, 2),
                }
                results.append(row)
                if ratio == 0.0 and baseline_row is None:
                    baseline_row = dict(row)
                print(json.dumps(row), flush=True)

                for vspec in heal_variants.values():
                    if isinstance(vspec, dict) and vspec.get("method") == method and abs(ratio - float(vspec["prune_ratio"])) < 1e-6:
                        save_pruned_model(model, tokenizer, report, out_dir / str(vspec["dir"]))

                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    manifest = build_run_manifest(cfg, seed=seed, repo_dir=Path(__file__).resolve().parents[1])
    (out_dir / "sweep_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if results:
        plot_pmin_curve(results, plot_path)
    if index is not None:
        index.close()
    print(f"Saved {len(results)} sweep rows to {out_dir / 'sweep_results.json'}")


if __name__ == "__main__":
    main()
