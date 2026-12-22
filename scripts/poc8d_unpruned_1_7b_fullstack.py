#!/usr/bin/env python3
"""Step 2: Full-Stack Unpruned 1.72B Control (0% Pruned WP2 + WP3 RLVR) on identical suites."""

from __future__ import annotations

import gc
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.unified_env import UnifiedEnvRunner, build_unified_suite
from cogcore.envs.verifier import RewardConfig
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training
from cogcore.rl.grpo import GRPOConfig, make_frozen_reference, run_grpo_training

from poc6_build_and_eval_hybrid import _build_or_load_hybrid, _eval_zero_shot_model
from poc6b_1_7b_causal_comparison import _eval_closed_book, _eval_triworld_zero_shot, _gen_rec
from stage3_family_and_scale_runner import _ensure_adapter_fp32
from wp3_train_eval import _evaluate_unified, _select_eval_subset


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()
    unp_ckpt = Path("~/llm/outputs/cognitive-core/wp1_1.7b/heal_unpruned/checkpoints/step_000600/model.safetensors").expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/stage3_unpruned_1_7b_fullstack").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base", torch_dtype=torch.bfloat16, local_files_only=True)
    base.load_state_dict(load_file(str(unp_ckpt), device="cpu"), strict=False)
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0, gradient_checkpointing=True,
    )
    rec = RecurrentDepthCausalLM(base, rcfg)
    _ensure_adapter_fp32(rec)
    manifest = build_run_manifest({"stage": "unpruned_1_7b_fullstack", "seed": 42}, seed=42, repo_dir=Path(__file__).resolve().parents[1])

    suite = load_phase0_suite(wp1_data_dir)
    u_suite = build_unified_suite(wp1_data_dir=wp1_data_dir, seed=42, procedural_train_per_bucket=120, procedural_eval_per_bucket=15, wp1_eval_fraction=0.25)
    eval_items = _select_eval_subset(u_suite["eval"], 24)
    env_r = UnifiedEnvRunner(
        db_path=wp1_data_dir / "memory.db",
        reward_cfg=RewardConfig(r_correct=1.0, r_abstain_correct=0.75, r_malformed=-0.20, r_gold_doc_hit=0.25, ret_costs=(0.0, 0.0, 0.10), beta_loop=0.015, gamma_token=0.0005, max_token_cost=0.05, max_total_penalty=0.25),
    )

    results: dict[str, Any] = {"params": sum(p.numel() for p in base.parameters())}
    ref_m = None
    try:
        with ScheduleGuard(max_wall_minutes=110, stop_before_local="11:30") as guard:
            # 1. WP2 (300 steps, balanced WP2 + WP1 replay)
            rng = random.Random(42)
            ab = [p for p in suite.healing_sft_pairs if "<abstain" in p[1]]
            sc = [p for p in suite.healing_sft_pairs if "<search>" in p[1]]
            an = [p for p in suite.healing_sft_pairs if "<answer>" in p[1]]
            rng.shuffle(sc); rng.shuffle(an)
            wp2_proc = generate_wp2_suite(seed=42, train_per_bucket=1200, eval_per_bucket=10)["train"]
            wp2_pairs: list[tuple[Any, ...]] = [(ex.prompt, ex.direct_completion, ex.loop_completions) for ex in wp2_proc]
            wp2_pairs.extend(ab[:200] + sc[:250] + an[:250])
            rng.shuffle(wp2_pairs)

            w2_cfg = WP2TrainConfig(max_steps=300, batch_size=2, grad_accum_steps=8, learning_rate=4e-5, adapter_lr_mult=6.0, warmup_steps=20, max_length=384, save_every_steps=300, log_every_steps=50, use_8bit_adam=True)
            w2_ckpt = AtomicCheckpointer(out_dir / "wp2_checkpoints", keep_last=1, keep_best=1)
            w2_log = MetricLogger(out_dir / "wp2_logs", use_tensorboard=False)
            print("[Unpruned 1.72B] Running WP2 (300 steps)...", flush=True)
            try:
                w2_res = run_wp2_training(rec, tok, wp2_pairs, w2_cfg, w2_ckpt, guard, w2_log, manifest, device=device, fixed_loops=None, resume_from_latest=True)
                results["wp2_train"] = {"steps": w2_res["completed_steps"], "last_stats": w2_res["last_stats"]}
            finally:
                w2_log.close()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if not guard.should_stop():
                ref_m = make_frozen_reference(rec, device=device)
                g_cfg = GRPOConfig(max_steps=60, group_size=4, prompts_per_step=5, learning_rate=8e-6, adapter_lr_mult=1.0, weight_decay=0.01, clip_eps=0.2, kl_coef=0.05, halt_kl_coef=0.05, adv_std_floor=0.25, entropy_coef=0.003, temperature=0.8, max_new_tokens=36, save_every_steps=30, log_every_steps=10, use_8bit_adam=True)
                wp3_ckpt = AtomicCheckpointer(out_dir / "checkpoints", keep_last=1, keep_best=1)
                wp3_log = MetricLogger(out_dir / "logs", use_tensorboard=False)
                print("[Unpruned 1.72B] Running WP3 Dr. GRPO (60 steps, r_gold_doc_hit=0.25)...", flush=True)
                try:
                    g_res = run_grpo_training(rec, ref_m, tok, env_r, u_suite["train"], g_cfg, wp3_ckpt, guard, wp3_log, manifest, device=device, seed=42, resume_from_latest=True)
                    results["wp3_train_final"] = g_res["final_stats"]
                finally:
                    wp3_log.close()

            results["unified_eval"] = _evaluate_unified(rec.to(device), tok, env_r, eval_items, device=device, halt_threshold=0.75, max_new_tokens=36, use_bf16_amp=(device.type == "cuda"), pareto_cap=40)

            bake_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
            hidx, val_rows, tqa_rows = _build_or_load_hybrid(bake_dir, device)
            try:
                results["zero_shot_2wiki_hybrid"] = _eval_zero_shot_model(rec, tok, hidx, val_rows, tqa_rows, device, mode="hybrid")
            finally:
                hidx.close()

            rng_t = random.Random(42)
            tqa_all = [json.loads(l) for l in (bake_dir / "triviaqa_val.jsonl").read_text().splitlines() if l.strip()]
            rng_t.shuffle(tqa_all)
            tqa_ans = [str(r["answer"]).strip() for r in tqa_all if str(r["answer"]).strip()]
            tqa_items = []
            for r in tqa_all[160:240]:
                a_t = str(r["answer"]).strip()
                al = [str(x).strip() for x in (r.get("aliases") or [a_t]) if str(x).strip()]
                cands = [x for x in tqa_ans if x.lower() not in {y.lower() for y in al}]
                tqa_items.append({"question": r["question"], "a_true": a_t, "aliases": al, "a_cf": rng_t.choice(cands)})
            distractors = [f"Historical record unrelated to query {i}." for i in range(20)]
            fn = lambda p: _gen_rec(rec, tok, p, device)
            results["closed_book_triviaqa"] = _eval_closed_book(fn, tqa_items)
            results["triviaqa_triworld_zs"] = _eval_triworld_zero_shot(fn, tqa_items, distractors, 11)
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
