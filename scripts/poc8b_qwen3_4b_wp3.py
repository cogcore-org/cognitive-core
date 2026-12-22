#!/usr/bin/env python3
"""Block 8b: Complete Qwen3-4B (2.41B) with full-length bridge (max_length=448), WP3 Dr. GRPO, and full eval."""

from __future__ import annotations

import gc
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.unified_env import UnifiedEnvRunner, build_unified_suite
from cogcore.envs.verifier import RewardConfig
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training
from cogcore.rl.grpo import GRPOConfig, make_frozen_reference, run_grpo_training

from poc6_build_and_eval_hybrid import _build_or_load_hybrid, _eval_zero_shot_model
from stage3_family_and_scale_runner import _ensure_adapter_fp32, _eval_wp1_probes_rec
from wp3_train_eval import _evaluate_unified, _select_eval_subset


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()
    base_stage_dir = Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wanda60").expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wp3").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    pruned_dir = base_stage_dir / "pruned_core"
    wp2_ckpt_w = base_stage_dir / "wp2_checkpoints/step_000350/model.safetensors"

    base, tok = load_pruned_model(pruned_dir, torch_dtype=torch.bfloat16)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=24, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0, gradient_checkpointing=True,
    )
    rec = RecurrentDepthCausalLM(base, rcfg)
    _ensure_adapter_fp32(rec)
    rec.load_state_dict(load_file(str(wp2_ckpt_w), device="cpu"), strict=False)
    manifest = build_run_manifest({"stage": "qwen3_4b_wp3", "seed": 42}, seed=42, repo_dir=Path(__file__).resolve().parents[1])

    suite = load_phase0_suite(wp1_data_dir)
    u_suite = build_unified_suite(wp1_data_dir=wp1_data_dir, seed=42, procedural_train_per_bucket=120, procedural_eval_per_bucket=15, wp1_eval_fraction=0.25)
    eval_items = _select_eval_subset(u_suite["eval"], 24)
    env_r = UnifiedEnvRunner(
        db_path=wp1_data_dir / "memory.db",
        reward_cfg=RewardConfig(r_correct=1.0, r_abstain_correct=0.75, r_malformed=-0.20, r_gold_doc_hit=0.25, ret_costs=(0.0, 0.0, 0.10), beta_loop=0.015, gamma_token=0.0005, max_token_cost=0.05, max_total_penalty=0.25),
        max_prompt_tokens=448,
    )

    results: dict[str, Any] = {}
    ref_m = None
    try:
        with ScheduleGuard(max_wall_minutes=270, stop_before_local="11:30") as guard:
            # Stage 1: 80-step full-length bridge (max_length=448 so multi-hop <answer> pairs aren't truncated)
            rng = random.Random(42)
            ab = [p for p in suite.healing_sft_pairs if "<abstain" in p[1]]
            sc = [p for p in suite.healing_sft_pairs if "<search>" in p[1]]
            an = [p for p in suite.healing_sft_pairs if "<answer>" in p[1]]
            rng.shuffle(sc); rng.shuffle(an)
            wp2_proc = generate_wp2_suite(seed=42, train_per_bucket=150, eval_per_bucket=5)["train"]
            bridge_pairs: list[tuple[Any, ...]] = []
            bridge_pairs.extend(ab[:240])
            bridge_pairs.extend(sc[:320])
            bridge_pairs.extend(an[:420])
            bridge_pairs.extend((ex.prompt, ex.direct_completion, ex.loop_completions) for ex in wp2_proc)
            rng.shuffle(bridge_pairs)

            br_cfg = WP2TrainConfig(max_steps=80, batch_size=1, grad_accum_steps=16, learning_rate=2e-5, adapter_lr_mult=2.0, warmup_steps=10, max_length=448, save_every_steps=80, log_every_steps=20, use_8bit_adam=True)
            br_ckpt = AtomicCheckpointer(out_dir / "bridge_checkpoints", keep_last=1, keep_best=1)
            br_log = MetricLogger(out_dir / "bridge_logs", use_tensorboard=False)
            print("[4B WP3] Stage 1: 80-step full-length bridge (max_length=448)...", flush=True)
            try:
                run_wp2_training(rec, tok, bridge_pairs, br_cfg, br_ckpt, guard, br_log, manifest, device=device, fixed_loops=None, resume_from_latest=True)
            finally:
                br_log.close()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            results["before_grpo_unified"] = _evaluate_unified(rec.to(device), tok, env_r, eval_items, device=device, halt_threshold=0.75, max_new_tokens=36, use_bf16_amp=(device.type == "cuda"), pareto_cap=40)
            print(f"[4B WP3] After bridge unified acc={results['before_grpo_unified']['overall_accuracy']} hp={results['before_grpo_unified']['by_task'].get('hotpot_live', {}).get('accuracy')}", flush=True)

            if not guard.should_stop():
                ref_m = make_frozen_reference(rec, device=device)
                g_cfg = GRPOConfig(max_steps=60, group_size=4, prompts_per_step=5, learning_rate=6e-6, adapter_lr_mult=1.0, weight_decay=0.01, clip_eps=0.2, kl_coef=0.05, halt_kl_coef=0.05, adv_std_floor=0.25, entropy_coef=0.003, temperature=0.8, max_new_tokens=36, save_every_steps=30, log_every_steps=10, use_8bit_adam=True)
                wp3_ckpt = AtomicCheckpointer(out_dir / "checkpoints", keep_last=1, keep_best=1)
                wp3_log = MetricLogger(out_dir / "logs", use_tensorboard=False)
                print("[4B WP3] Stage 2: 60-step Dr. GRPO (r_gold_doc_hit=0.25, group_size=4)...", flush=True)
                try:
                    g_res = run_grpo_training(rec, ref_m, tok, env_r, u_suite["train"], g_cfg, wp3_ckpt, guard, wp3_log, manifest, device=device, seed=42, resume_from_latest=True)
                    results["grpo_final_stats"] = g_res["final_stats"]
                finally:
                    wp3_log.close()

            results["after_grpo_unified"] = _evaluate_unified(rec, tok, env_r, eval_items, device=device, halt_threshold=0.75, max_new_tokens=36, use_bf16_amp=(device.type == "cuda"), pareto_cap=40)
            with SQLiteFTSIndex(wp1_data_dir / "memory.db") as idx:
                idx._conn.execute("PRAGMA query_only = ON;")
                results["wp1_probes_after_wp3"] = _eval_wp1_probes_rec(rec, tok, suite, idx, device)

            bake_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
            hidx, val_rows, tqa_rows = _build_or_load_hybrid(bake_dir, device)
            try:
                results["zero_shot_2wiki_hybrid"] = _eval_zero_shot_model(rec, tok, hidx, val_rows, tqa_rows, device, mode="hybrid")
            finally:
                hidx.close()
    finally:
        env_r.close()
        if ref_m is not None:
            del ref_m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
