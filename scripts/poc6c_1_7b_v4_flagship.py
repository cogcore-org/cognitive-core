#!/usr/bin/env python3
"""Block 6 Part B: Flagship 1.09B Cognitive Core v4_unified (PoC 2 Doc-Recall RLVR + PoC 3 Dual Epistemic & Tri-World)."""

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
from cogcore.memory.protocol import (
    ABSTAIN_TAG,
    ANSWER_CLOSE,
    ANSWER_OPEN,
    EVIDENCE_CLOSE,
    EVIDENCE_OPEN,
    SEARCH_CLOSE,
    SEARCH_OPEN,
    build_rag_prompt,
)
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.dual_routing import DualRoutingRecurrentLM
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.rl.grpo import GRPOConfig, make_frozen_reference, run_grpo_training

from poc3_triworld_dual_routing import (
    DualSample,
    _build_triworld_datasets,
    _eval_quadrants,
    _eval_triworld,
    _train_model as _train_dual_bridge,
)
from poc6_build_and_eval_hybrid import _build_or_load_hybrid, _eval_zero_shot_model
from poc6b_1_7b_causal_comparison import _eval_triworld_zero_shot, _gen_rec
from wp3_train_eval import _evaluate_unified, _select_eval_subset


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
    v3_best = sorted(
        Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best").expanduser().glob("**/model.safetensors")
    )[-1]
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v4_unified").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0, gradient_checkpointing=True,
    )
    base, tok = load_pruned_model(model_dir, torch_dtype=torch.float32)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rec = RecurrentDepthCausalLM(base, rcfg)
    rec.load_state_dict(load_file(str(v3_best), device="cpu"), strict=False)
    dual = DualRoutingRecurrentLM(rec, epistemic_weight=0.25)

    # Stage 1: Lightweight 80-step Dual Epistemic + Tri-World + WP1/WP2 Bridge on 1.09B
    ds_tri = _build_triworld_datasets(seed=42)
    wp1_suite = load_phase0_suite(wp1_data_dir)
    rng = random.Random(42)
    bridge_samples: list[DualSample] = list(ds_tri["tri_train"])
    for p, c in wp1_suite.healing_sft_pairs[:400]:
        epi = 2 if "<abstain" in c else (1 if "<search>" in c else 0)
        bridge_samples.append(DualSample(p, c, (), epi))
    rng.shuffle(bridge_samples)

    results: dict[str, Any] = {}
    manifest = build_run_manifest({"stage": "v4_unified", "seed": 42}, seed=42, repo_dir=Path(__file__).resolve().parents[1])

    with ScheduleGuard(max_wall_minutes=95, stop_before_local="06:00") as guard:
        print("[v4_unified] Stage 1: 80-step Dual Epistemic + Tri-World bridge...", flush=True)
        br_res = _train_dual_bridge(
            dual, tok, bridge_samples,
            max_steps=80, batch_size=2, grad_accum=8, lr=1.5e-5,
            fixed_loops=None, is_dual=True, device=device, guard=guard, max_length=320,
        )
        results["stage1_dual_bridge"] = br_res
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Save epistemic head state cleanly while running Dr. GRPO on inner rec (or keep on dual)
        epi_head_state = {
            "epistemic_norm": {k: v.detach().cpu() for k, v in dual.epistemic_norm.state_dict().items()},
            "epistemic_proj": {k: v.detach().cpu() for k, v in dual.epistemic_proj.state_dict().items()},
        }

        # Stage 2: 80-step Dr. GRPO on rec with r_gold_doc_hit=0.25 + real-question M_empty unanswerables
        from cogcore.envs.unified_env import UnifiedEpisodeItem

        u_suite = build_unified_suite(wp1_data_dir=wp1_data_dir, seed=42, procedural_train_per_bucket=120, procedural_eval_per_bucket=15, wp1_eval_fraction=0.25)
        for idx_r, s_tr in enumerate(ds_tri["tri_train"]):
            if s_tr.epistemic_label == 2 and idx_r < 240:
                u_suite["train"].append(
                    UnifiedEpisodeItem(
                        uid=f"real_empty_{idx_r:04d}",
                        task="unanswerable",
                        difficulty=2,
                        prompt=s_tr.prompt,
                        answer="",
                        aliases=[],
                        is_unanswerable=True,
                        requires_search_before_abstain=False,
                    )
                )
        rng.shuffle(u_suite["train"])
        eval_items = _select_eval_subset(u_suite["eval"], 24)
        env_r = UnifiedEnvRunner(
            db_path=wp1_data_dir / "memory.db",
            reward_cfg=RewardConfig(r_correct=1.0, r_abstain_correct=0.75, r_malformed=-0.20, r_gold_doc_hit=0.25, ret_costs=(0.0, 0.0, 0.10), beta_loop=0.015, gamma_token=0.0005, max_token_cost=0.05, max_total_penalty=0.25),
        )
        ref_m = make_frozen_reference(rec, device=device)
        ckpt = AtomicCheckpointer(out_dir / "checkpoints", keep_last=1, keep_best=1)
        logger = MetricLogger(out_dir / "logs", use_tensorboard=False)
        try:
            g_cfg = GRPOConfig(max_steps=80, group_size=6, prompts_per_step=5, learning_rate=6e-6, adapter_lr_mult=1.0, weight_decay=0.01, clip_eps=0.2, kl_coef=0.05, halt_kl_coef=0.05, adv_std_floor=0.25, entropy_coef=0.003, temperature=0.8, max_new_tokens=36, save_every_steps=40, log_every_steps=10, use_8bit_adam=True)
            print("[v4_unified] Stage 2: 80-step Dr. GRPO (r_gold_doc_hit=0.25)...", flush=True)
            grpo_res = run_grpo_training(rec, ref_m, tok, env_r, u_suite["train"], g_cfg, ckpt, guard, logger, manifest, device=device, seed=42, resume_from_latest=True)
            results["stage2_grpo_final"] = grpo_res["final_stats"]
            results["unified_eval"] = _evaluate_unified(rec, tok, env_r, eval_items, device=device, halt_threshold=0.75, max_new_tokens=36, use_bf16_amp=(device.type == "cuda"), pareto_cap=40)
        finally:
            logger.close()
            env_r.close()
            del ref_m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Re-save DualRouting head alongside rec best weights & evaluate Dual Quadrants + Zero-Shot Hybrid 2Wiki
        torch.save(epi_head_state, out_dir / "epistemic_head.pt")
        dual.epistemic_norm.load_state_dict(epi_head_state["epistemic_norm"])
        dual.epistemic_proj.load_state_dict(epi_head_state["epistemic_proj"])
        dual.to(device).eval()

        results["quadrants"] = _eval_quadrants(dual, tok, ds_tri["quadrants"], device, fixed_loops=None, is_dual=True)
        results["popqa_triworld"] = _eval_triworld(dual, tok, ds_tri["pop_eval"], device, fixed_loops=None)
        results["triviaqa_ood_triworld"] = _eval_triworld(dual, tok, ds_tri["tqa_eval"], device, fixed_loops=None)

        bake_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
        hidx, val_rows, tqa_rows = _build_or_load_hybrid(bake_dir, device)
        try:
            results["zero_shot_2wiki_hybrid"] = _eval_zero_shot_model(dual, tok, hidx, val_rows, tqa_rows, device, mode="hybrid")
        finally:
            hidx.close()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "stage2_grpo_history"}, indent=2))


if __name__ == "__main__":
    main()
