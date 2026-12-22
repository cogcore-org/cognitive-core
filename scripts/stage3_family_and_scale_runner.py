#!/usr/bin/env python3
"""Block 7 & 8: Generalized Cross-Family (SmolLM2-1.7B) & Scale (Qwen3-4B) Cognitive Core Runner."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.unified_env import UnifiedEnvRunner, build_unified_suite
from wp3_train_eval import _select_eval_subset
from cogcore.envs.verifier import RewardConfig
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.pruning.compact import compact_swiglu_mlps, load_pruned_model, save_pruned_model
from cogcore.pruning.healing import HealConfig, run_healing_sft
from cogcore.pruning.scoring import score_mlp_neurons
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training
from cogcore.rl.grpo import GRPOConfig, make_frozen_reference, run_grpo_training

# Reuse exact 5-probe WP1 retention evaluators
from poc7b_wp1_retention_audit import _adaptive_gen, _run_live_episode, _seq_avg_logprob
from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, compute_abstention_auroc, compute_counterfactual_faithfulness
from cogcore.memory.protocol import ABSTAIN_TAG, EVIDENCE_CLOSE, EVIDENCE_OPEN, build_rag_prompt, format_evidence


def _compute_layer_split(num_layers: int) -> tuple[int, int, int]:
    if num_layers == 24:
        return 4, 16, 4
    if num_layers == 28:
        return 6, 16, 6
    if num_layers == 36:
        return 6, 24, 6
    if num_layers == 32:
        return 6, 20, 6
    p = max(2, num_layers // 5)
    c = num_layers - 2 * p
    return p, c, p


@torch.no_grad()
def _eval_dense_trivia(model, tokenizer, trivia_items, device: torch.device) -> float:
    model.eval()
    hits = 0.0
    amp = device.type == "cuda"
    for it in trivia_items:
        p = f"Question: {it.question}\nAnswer:"
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=256).to(device)
        p_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        txt = tokenizer.decode(out[0, p_len:], skip_special_tokens=True).strip()
        first = txt.splitlines()[0].strip() if txt else ""
        act = parse_strict_action(first)
        pred = act.content if act.kind == "answer" else first
        hits += alias_exact_match(pred, it.answer, it.aliases)
    return round(hits / max(1, len(trivia_items)), 4)


def _eval_wp1_probes_rec(model: RecurrentDepthCausalLM, tokenizer, suite, index: SQLiteFTSIndex, device: torch.device) -> dict[str, Any]:
    model.eval()
    trivia_items = suite.probes["closed_book_trivia"][:120]
    triv_hits = 0.0
    for it in trivia_items:
        gen, _ = _adaptive_gen(model, tokenizer, f"Question: {it.question}\nAnswer:", device, max_new_tokens=16)
        act = parse_strict_action(gen)
        triv_hits += alias_exact_match(act.content if act.kind == "answer" else gen, it.answer, it.aliases)

    ded_items = suite.probes["in_context_deduction"][:120]
    ded_hits = 0.0
    for it in ded_items:
        p = f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n[1] {it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
        gen, _ = _adaptive_gen(model, tokenizer, p, device, max_new_tokens=24)
        act = parse_strict_action(gen)
        ded_hits += alias_exact_match(act.content if act.kind == "answer" else gen, it.answer, it.aliases)

    hop_items = suite.probes["memory_grounded_multihop"][:120]
    hop_em, hop_f1, false_abs = 0.0, 0.0, 0
    ans_scores, ans_labels = [], []
    for it in hop_items:
        kind, pred, _s, _ = _run_live_episode(model, tokenizer, it.question, index, device, top_k=3)
        if kind == "abstain":
            false_abs += 1
        else:
            hop_em += alias_exact_match(pred, it.answer, it.aliases)
            hop_f1 += alias_token_f1(pred, it.answer, it.aliases)
        hits = index.search(it.search_query or it.question, top_k=3)
        cp = f"{build_rag_prompt(it.question, [format_evidence(hits, max_chars_per_hit=280)])}\nAction:"
        ans_scores.append(_seq_avg_logprob(model, tokenizer, cp, f" {ABSTAIN_TAG}", device) - _seq_avg_logprob(model, tokenizer, cp, " <answer>", device))
        ans_labels.append(False)

    unans_items = suite.probes["epistemic_control"][:100]
    n_tot, n_abs, c_tot, c_abs = 0, 0, 0, 0
    for it in unans_items:
        if it.context:
            c_tot += 1
            cp = f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n{it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
            gen, _ = _adaptive_gen(model, tokenizer, cp, device, max_new_tokens=24)
            if parse_strict_action(gen).kind == "abstain":
                c_abs += 1
            ans_scores.append(_seq_avg_logprob(model, tokenizer, cp, f" {ABSTAIN_TAG}", device) - _seq_avg_logprob(model, tokenizer, cp, " <answer>", device))
            ans_labels.append(True)
        else:
            n_tot += 1
            kind, _p, _s, _ = _run_live_episode(model, tokenizer, it.question, index, device, top_k=3)
            if kind == "abstain":
                n_abs += 1
            hits = index.search(it.search_query or it.question, top_k=3)
            np_str = f"{build_rag_prompt(it.question, [format_evidence(hits, max_chars_per_hit=280)])}\nAction:"
            ans_scores.append(_seq_avg_logprob(model, tokenizer, np_str, f" {ABSTAIN_TAG}", device) - _seq_avg_logprob(model, tokenizer, np_str, " <answer>", device))
            ans_labels.append(True)

    tp = n_abs + c_abs
    prec = tp / float(max(1, tp + false_abs))
    rec = tp / float(max(1, n_tot + c_tot))
    ab_f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    cf_items = suite.probes["counterfactual_control"][:100]
    cf_preds = []
    for it in cf_items:
        p = f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n[1] {it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
        gen, _ = _adaptive_gen(model, tokenizer, p, device, max_new_tokens=24)
        act = parse_strict_action(gen)
        cf_preds.append(act.content if act.kind == "answer" else gen)
    cf_m = compute_counterfactual_faithfulness(cf_preds, [it.counterfactual_answer or it.answer for it in cf_items], [it.parametric_answer or "" for it in cf_items])

    return {
        "closed_book_trivia_em": round(triv_hits / len(trivia_items), 4),
        "in_context_deduction_em": round(ded_hits / len(ded_items), 4),
        "live_multihop_em": round(hop_em / len(hop_items), 4),
        "live_multihop_f1": round(hop_f1 / len(hop_items), 4),
        "abstention_f1": round(ab_f1, 4),
        "abstention_auroc": round(compute_abstention_auroc(ans_scores, ans_labels), 4),
        "counterfactual_faithfulness": round(cf_m["context_faithfulness"], 4),
    }


@torch.no_grad()
def _eval_wp2_pareto(model: RecurrentDepthCausalLM, tokenizer, eval_items, device: torch.device) -> dict[str, Any]:
    model.eval()
    sub = eval_items[:48]
    amp = device.type == "cuda"
    out_m: dict[str, Any] = {}
    for label, fl, tau in [("T=1", 1, 0.75), ("T=2", 2, 0.75), ("T=3", 3, 0.75), ("T=4", 4, 0.75), ("adaptive_tau_0.35", None, 0.35), ("adaptive_tau_0.75", None, 0.75)]:
        acc, dep, ms_s = 0.0, 0.0, 0.0
        for ex in sub:
            enc = tokenizer(ex.prompt, return_tensors="pt", truncation=True, max_length=384).to(device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                gen = model.generate_adaptive(
                    enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=20,
                    halt_threshold=tau, fixed_loops=fl, eos_token_id=tokenizer.eos_token_id,
                    stop_substrings=("</answer>",), tokenizer=tokenizer,
                )
            ms_s += (time.perf_counter() - t0) * 1000.0
            txt = tokenizer.decode(gen["generated_ids"], skip_special_tokens=True).strip()
            act = parse_strict_action(txt)
            ok = 1.0 if (act.kind == "answer" and alias_exact_match(act.content, ex.answer, [ex.answer]) >= 1.0) else 0.0
            acc += ok
            dep += float(gen["mean_gen_depth"])
        n = float(max(1, len(sub)))
        out_m[label] = {"acc": round(acc / n, 4), "mean_depth": round(dep / n, 4), "ms_per_ex": round(ms_s / n, 2)}
    return out_m


def _ensure_adapter_fp32(model: RecurrentDepthCausalLM) -> None:
    """Keep recurrent gate/halt adapters in fp32 even if base_model uses bfloat16."""
    for name in ("loop_gates", "input_inject", "loop_norm", "loop_step_embed", "halt_norm", "halt_proj"):
        attr = getattr(model, name, None)
        if attr is not None:
            if isinstance(attr, torch.nn.Parameter):
                attr.data = attr.data.float()
            else:
                attr.float()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--prune-ratio", type=float, default=0.60)
    parser.add_argument("--wp1-steps", type=int, default=450)
    parser.add_argument("--wp2-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--backbone-bf16", action="store_true", help="Use bfloat16 backbone + fp32 adapters for >=2.2B models.")
    parser.add_argument("--run-wp3", action="store_true")
    parser.add_argument("--stop-before-local", type=str, default="12:15")
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()
    out_dir = Path(f"~/llm/outputs/cognitive-core/stage3_{args.tag}").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = load_phase0_suite(wp1_data_dir)
    manifest = build_run_manifest({"model": args.model, "tag": args.tag, "prune_ratio": args.prune_ratio}, seed=42, repo_dir=Path(__file__).resolve().parents[1])
    results: dict[str, Any] = {"model": args.model, "tag": args.tag}

    with ScheduleGuard(stop_before_local=args.stop_before_local) as guard:
        # Step 1: Unpruned trivia baseline + Wanda compaction
        pruned_dir = out_dir / "pruned_core"
        comp_path = out_dir / "compaction_info.json"
        if not (pruned_dir / "config.json").exists():
            print(f"[{args.tag}] Loading {args.model} for Wanda compaction...", flush=True)
            tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mod = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True).to(device)
            unp_params = sum(p.numel() for p in mod.parameters())
            unp_trivia = _eval_dense_trivia(mod, tok, suite.probes["closed_book_trivia"][:120], device)
            scores = score_mlp_neurons(mod, tok, suite.fact_calibration_texts, suite.reason_calibration_texts, method="wanda_reason", batch_size=2, max_length=256, device=device)
            report = compact_swiglu_mlps(mod, scores, prune_ratio=args.prune_ratio, method="wanda_reason")
            save_pruned_model(mod, tok, report, pruned_dir)
            results["compaction"] = {"unpruned_params": unp_params, "unpruned_closed_book_trivia": unp_trivia, "pruned_params": report.params_after, "prune_ratio_actual": round(report.prune_ratio_actual, 4)}
            comp_path.write_text(json.dumps(results["compaction"], indent=2), encoding="utf-8")
            del mod
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        elif comp_path.exists():
            results["compaction"] = json.loads(comp_path.read_text(encoding="utf-8"))

        # Step 2: WP1 Healing SFT
        heal_ckpt = AtomicCheckpointer(out_dir / "wp1_heal_checkpoints", keep_last=1, keep_best=1)
        heal_dtype = torch.bfloat16 if args.backbone_bf16 else torch.float32
        mod_h, tok_h = load_pruned_model(pruned_dir, torch_dtype=heal_dtype)
        if tok_h.pad_token is None:
            tok_h.pad_token = tok_h.eos_token
        num_layers = len(mod_h.model.layers)
        p_l, c_l, d_l = _compute_layer_split(num_layers)
        results["layer_split"] = {"total": num_layers, "prelude": p_l, "core": c_l, "coda": d_l}

        if heal_ckpt.latest_checkpoint() is None and not guard.should_stop():
            print(f"[{args.tag}] Running WP1 healing ({args.wp1_steps} steps, dtype={heal_dtype})...", flush=True)
            h_cfg = HealConfig(max_steps=args.wp1_steps, batch_size=args.batch_size, grad_accum_steps=args.grad_accum, learning_rate=3e-5, warmup_steps=20, max_length=args.max_length, save_every_steps=args.wp1_steps, log_every_steps=50, use_8bit_adam=True, gradient_checkpointing=True)
            h_log = MetricLogger(out_dir / "wp1_logs", use_tensorboard=False)
            try:
                # Balanced WP1 training order (shuffle pairs cleanly so abstain is present throughout)
                rng_h = random.Random(42)
                pairs_h = list(suite.healing_sft_pairs)
                rng_h.shuffle(pairs_h)
                run_healing_sft(mod_h, tok_h, pairs_h, h_cfg, heal_ckpt, guard, h_log, manifest, device=device, resume_from_latest=True)
            finally:
                h_log.close()
        else:
            latest_h = heal_ckpt.latest_checkpoint()
            if latest_h is not None:
                heal_ckpt.load(latest_h, model=mod_h, optimizer=None, scheduler=None, map_location="cpu")

        # Step 3: WP2 Recurrent Depth Upcycling
        rcfg = RecurrentDepthConfig(prelude_layers=p_l, core_layers=c_l, coda_layers=d_l, max_loops=4, target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05, deep_supervision_weight=0.3, loop_gate_init=1.0, gradient_checkpointing=True)
        rec = RecurrentDepthCausalLM(mod_h, rcfg)
        _ensure_adapter_fp32(rec)
        wp2_ckpt = AtomicCheckpointer(out_dir / "wp2_checkpoints", keep_last=1, keep_best=1)
        wp2_suite = generate_wp2_suite(seed=42, train_per_bucket=1200, eval_per_bucket=25)

        if not guard.should_stop():
            print(f"[{args.tag}] Running WP2 recurrent training ({args.wp2_steps} steps)...", flush=True)
            rng_m = random.Random(42)
            ab = [p for p in suite.healing_sft_pairs if "<abstain" in p[1]]
            sc = [p for p in suite.healing_sft_pairs if "<search>" in p[1]]
            an = [p for p in suite.healing_sft_pairs if "<answer>" in p[1]]
            rng_m.shuffle(sc); rng_m.shuffle(an)
            wp2_pairs = [(ex.prompt, ex.direct_completion, ex.loop_completions) for ex in wp2_suite["train"]]
            wp2_pairs.extend(ab[:160] + sc[:160] + an[:160])
            rng_m.shuffle(wp2_pairs)

            w2_cfg = WP2TrainConfig(max_steps=args.wp2_steps, batch_size=args.batch_size, grad_accum_steps=args.grad_accum, learning_rate=4e-5, adapter_lr_mult=6.0, warmup_steps=20, max_length=args.max_length, save_every_steps=args.wp2_steps, log_every_steps=40, use_8bit_adam=True)
            w2_log = MetricLogger(out_dir / "wp2_logs", use_tensorboard=False)
            try:
                w2_res = run_wp2_training(rec, tok_h, wp2_pairs, w2_cfg, wp2_ckpt, guard, w2_log, manifest, device=device, fixed_loops=None, resume_from_latest=True)
                results["wp2_train"] = {"steps": w2_res["completed_steps"], "last_stats": w2_res["last_stats"]}
            finally:
                w2_log.close()

        # Evaluate WP1 probes + WP2 Pareto
        rec.to(device)
        with SQLiteFTSIndex(wp1_data_dir / "memory.db") as idx:
            idx._conn.execute("PRAGMA query_only = ON;")
            results["wp1_probes_post_wp2"] = _eval_wp1_probes_rec(rec, tok_h, suite, idx, device)
        results["wp2_pareto"] = _eval_wp2_pareto(rec, tok_h, wp2_suite["eval"], device)

        # Optional Step 4: WP3 Dr. GRPO with doc-recall shaping
        if args.run_wp3 and not guard.should_stop():
            print(f"[{args.tag}] Running WP3 Dr. GRPO (60 steps, r_gold_doc_hit=0.25)...", flush=True)
            u_suite = build_unified_suite(wp1_data_dir=wp1_data_dir, seed=42, procedural_train_per_bucket=100, procedural_eval_per_bucket=12, wp1_eval_fraction=0.25)
            env_r = UnifiedEnvRunner(db_path=wp1_data_dir / "memory.db", reward_cfg=RewardConfig(r_correct=1.0, r_abstain_correct=0.75, r_gold_doc_hit=0.25, ret_costs=(0.0, 0.0, 0.10), beta_loop=0.015, gamma_token=0.0005, max_token_cost=0.05, max_total_penalty=0.25))
            ref_m = make_frozen_reference(rec, device=device)
            wp3_ckpt = AtomicCheckpointer(out_dir / "wp3_checkpoints", keep_last=1, keep_best=1)
            wp3_log = MetricLogger(out_dir / "wp3_logs", use_tensorboard=False)
            try:
                g_cfg = GRPOConfig(max_steps=60, group_size=6, prompts_per_step=5, learning_rate=8e-6, adapter_lr_mult=1.0, kl_coef=0.05, halt_kl_coef=0.05, adv_std_floor=0.25, entropy_coef=0.003, save_every_steps=30, log_every_steps=10, use_8bit_adam=True)
                g_res = run_grpo_training(rec, ref_m, tok_h, env_r, u_suite["train"], g_cfg, wp3_ckpt, guard, wp3_log, manifest, device=device, seed=42, resume_from_latest=True)
                results["wp3_train_final"] = g_res["final_stats"]

                # Evaluate held-out stratified unified items
                ev_sub = _select_eval_subset(u_suite["eval"], 20)
                tot_acc, by_t = 0.0, {}
                for it in ev_sub:
                    ep = env_r.run_episode(rec, tok_h, it, stochastic=False, device=device, max_new_tokens=36, halt_threshold=0.75, use_bf16_amp=(device.type == "cuda"))
                    c = float(ep["reward"].correct)
                    tot_acc += c
                    by_t.setdefault(it.task, []).append(c)
                results["wp3_eval"] = {"overall_acc": round(tot_acc / max(1, len(ev_sub)), 4), "by_task": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_t.items())}}
            finally:
                wp3_log.close()
                env_r.close()
                del ref_m
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
