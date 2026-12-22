#!/usr/bin/env python3
"""WP3: Unified RLVR / GRPO training and before-vs-after evaluation."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.unified_env import UnifiedEnvRunner, UnifiedEpisodeItem, build_unified_suite
from cogcore.envs.verifier import RewardConfig
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.eval.plots import plot_wp3_diagnostics
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training
from cogcore.rl.grpo import GRPOConfig, make_frozen_reference, run_grpo_training


def _load_recurrent_model(
    model_dir: Path,
    checkpoint_weights: Path,
    rcfg: RecurrentDepthConfig,
    dtype: torch.dtype,
):
    base, tokenizer = load_pruned_model(model_dir, torch_dtype=dtype)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rec = RecurrentDepthCausalLM(base, rcfg)
    sd = load_file(str(checkpoint_weights), device="cpu")
    missing, unexpected = rec.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if k != "base_model.lm_head.weight"]
    bad_unexpected = [k for k in unexpected if k != "base_model.lm_head.weight"]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Recurrent checkpoint mismatch ({checkpoint_weights}): missing={bad_missing}, unexpected={bad_unexpected}"
        )
    return rec, tokenizer


def _select_eval_subset(eval_items: list[UnifiedEpisodeItem], per_task_cap: int) -> list[UnifiedEpisodeItem]:
    if per_task_cap <= 0:
        return list(eval_items)
    by_task_diff: dict[str, dict[int, list[UnifiedEpisodeItem]]] = {}
    for item in eval_items:
        by_task_diff.setdefault(item.task, {}).setdefault(int(item.difficulty), []).append(item)

    selected: list[UnifiedEpisodeItem] = []
    for task in sorted(by_task_diff.keys()):
        diff_map = by_task_diff[task]
        diffs = sorted(diff_map.keys())
        taken_task = 0
        idx = 0
        while taken_task < per_task_cap:
            progressed = False
            for d in diffs:
                bucket = diff_map[d]
                if idx < len(bucket) and taken_task < per_task_cap:
                    selected.append(bucket[idx])
                    taken_task += 1
                    progressed = True
            if not progressed:
                break
            idx += 1
    return selected


def _evaluate_unified(
    model: RecurrentDepthCausalLM,
    tokenizer,
    env_runner: UnifiedEnvRunner,
    eval_items: list[UnifiedEpisodeItem],
    device: torch.device,
    *,
    halt_threshold: float = 0.75,
    max_new_tokens: int = 36,
    use_bf16_amp: bool = True,
    pareto_cap: int = 24,
) -> dict[str, Any]:
    model.eval()
    total_acc = 0.0
    total_rew = 0.0
    total_depth = 0.0
    total_rets = 0
    total_toks = 0
    total_ms = 0.0
    n_malformed = 0
    by_task: dict[str, dict[str, float]] = {}
    by_proc_diff: dict[int, dict[str, float]] = {}

    for item in eval_items:
        ep = env_runner.run_episode(
            model,
            tokenizer,
            item,
            stochastic=False,
            device=device,
            max_new_tokens=max_new_tokens,
            halt_threshold=halt_threshold,
            fixed_loops=None,
            use_bf16_amp=use_bf16_amp,
            collect_replay_tensors=False,
        )
        rew = ep["reward"]
        tr = ep["trace"]
        total_acc += rew.correct
        total_rew += rew.total
        total_depth += tr["mean_gen_depth"]
        total_rets += tr["n_retrievals"]
        total_toks += tr["total_gen_tokens"]
        total_ms += tr["ms_per_example"]
        if rew.outcome == "malformed":
            n_malformed += 1

        b = by_task.setdefault(
            item.task, {"n": 0.0, "correct": 0.0, "reward": 0.0, "depth": 0.0, "rets": 0.0}
        )
        b["n"] += 1.0
        b["correct"] += rew.correct
        b["reward"] += rew.total
        b["depth"] += tr["mean_gen_depth"]
        b["rets"] += float(tr["n_retrievals"])

        if item.task in {"graph_walk", "fsm_walk"}:
            bd = by_proc_diff.setdefault(int(item.difficulty), {"n": 0.0, "correct": 0.0, "depth": 0.0})
            bd["n"] += 1.0
            bd["correct"] += rew.correct
            bd["depth"] += tr["mean_gen_depth"]

    # Pareto sweep on difficulty-stratified balanced subset across all tasks
    pareto_sub = _select_eval_subset(eval_items, max(4, pareto_cap // max(1, len(by_task))))
    pareto_points: list[dict[str, Any]] = []
    for t_fix in range(1, model.rcfg.max_loops + 1):
        p_acc, p_depth, p_ms = 0.0, 0.0, 0.0
        for item in pareto_sub:
            ep = env_runner.run_episode(
                model,
                tokenizer,
                item,
                stochastic=False,
                device=device,
                max_new_tokens=max_new_tokens,
                fixed_loops=t_fix,
                use_bf16_amp=use_bf16_amp,
            )
            p_acc += ep["reward"].correct
            p_depth += ep["trace"]["mean_gen_depth"]
            p_ms += ep["trace"]["ms_per_example"]
        m = max(1, len(pareto_sub))
        pareto_points.append(
            {
                "kind": "fixed",
                "param": f"T={t_fix}",
                "accuracy": round(p_acc / m, 4),
                "mean_depth": round(p_depth / m, 4),
                "ms_per_example": round(p_ms / m, 2),
            }
        )
    for tau in (0.35, 0.75):
        p_acc, p_depth, p_ms = 0.0, 0.0, 0.0
        for item in pareto_sub:
            ep = env_runner.run_episode(
                model,
                tokenizer,
                item,
                stochastic=False,
                device=device,
                max_new_tokens=max_new_tokens,
                halt_threshold=tau,
                fixed_loops=None,
                use_bf16_amp=use_bf16_amp,
            )
            p_acc += ep["reward"].correct
            p_depth += ep["trace"]["mean_gen_depth"]
            p_ms += ep["trace"]["ms_per_example"]
        m = max(1, len(pareto_sub))
        pareto_points.append(
            {
                "kind": "adaptive",
                "param": f"tau={tau}",
                "accuracy": round(p_acc / m, 4),
                "mean_depth": round(p_depth / m, 4),
                "ms_per_example": round(p_ms / m, 2),
            }
        )

    n = max(1, len(eval_items))
    return {
        "overall_accuracy": round(total_acc / n, 4),
        "mean_reward": round(total_rew / n, 4),
        "mean_gen_depth": round(total_depth / n, 4),
        "mean_retrievals": round(total_rets / n, 4),
        "mean_gen_tokens": round(total_toks / n, 2),
        "ms_per_example": round(total_ms / n, 2),
        "malformed_rate": round(n_malformed / n, 4),
        "by_task": {
            t: {
                "n": int(v["n"]),
                "accuracy": round(v["correct"] / v["n"], 4),
                "mean_reward": round(v["reward"] / v["n"], 4),
                "mean_gen_depth": round(v["depth"] / v["n"], 4),
                "mean_retrievals": round(v["rets"] / v["n"], 4),
            }
            for t, v in sorted(by_task.items())
        },
        "procedural_by_difficulty": {
            str(d): {
                "n": int(v["n"]),
                "accuracy": round(v["correct"] / v["n"], 4),
                "mean_gen_depth": round(v["depth"] / v["n"], 4),
            }
            for d, v in sorted(by_proc_diff.items())
        },
        "pareto_points": pareto_points,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    model_dir = Path(cfg["model_dir"]).expanduser()
    ckpt_weights = Path(cfg["recurrent_weights_path"]).expanduser()
    wp1_data_dir = Path(cfg["wp1_data_dir"]).expanduser()
    out_dir = Path(cfg["output_dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path(cfg["report_plot_path"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16_amp = str(cfg.get("amp_dtype", "bfloat16")) == "bfloat16" and device.type == "cuda"
    rcfg = RecurrentDepthConfig(**cfg["recurrent"])
    reward_cfg = RewardConfig(**cfg.get("reward", {}))
    grpo_cfg = GRPOConfig(**cfg["grpo"])

    sched_cfg = cfg.get("schedule", {})
    max_wall = args.max_wall_minutes if args.max_wall_minutes is not None else sched_cfg.get("max_wall_minutes")
    stop_before = args.stop_before_local if args.stop_before_local is not None else sched_cfg.get("stop_before_local")

    data_cfg = cfg["data"]
    suite = build_unified_suite(
        wp1_data_dir=wp1_data_dir,
        seed=seed,
        procedural_train_per_bucket=int(data_cfg.get("procedural_train_per_bucket", 80)),
        procedural_eval_per_bucket=int(data_cfg.get("procedural_eval_per_bucket", 12)),
        wp1_eval_fraction=float(data_cfg.get("wp1_eval_fraction", 0.25)),
    )
    eval_items = _select_eval_subset(suite["eval"], int(data_cfg.get("eval_per_task_cap", 24)))

    db_path = wp1_data_dir / "memory.db"
    env_cfg = cfg.get("env", {})
    env_runner = UnifiedEnvRunner(
        db_path=db_path if db_path.exists() else None,
        reward_cfg=reward_cfg,
        max_turns=int(env_cfg.get("max_turns", 3)),
        max_retrievals=int(env_cfg.get("max_retrievals", 2)),
        max_query_words=int(env_cfg.get("max_query_words", 12)),
        top_k=int(env_cfg.get("top_k", 2)),
        max_prompt_tokens=int(env_cfg.get("max_prompt_tokens", 512)),
    )

    model, tokenizer = _load_recurrent_model(model_dir, ckpt_weights, rcfg, dtype=torch.float32)

    eval_cfg = cfg.get("eval", {})
    halt_thr = float(eval_cfg.get("halt_threshold", 0.75))
    eval_toks = int(eval_cfg.get("max_new_tokens", grpo_cfg.max_new_tokens))

    bridge_cfg = cfg.get("bridge", {})
    bridge_steps = int(bridge_cfg.get("steps", 0))
    ckpt = AtomicCheckpointer(out_dir / "checkpoints", keep_last=1, keep_best=1)
    logger = MetricLogger(out_dir / "logs", use_tensorboard=True)
    manifest = build_run_manifest(cfg, seed=seed, repo_dir=Path(__file__).resolve().parents[1])

    ref_model: Any = None
    before_res: dict[str, Any] = {}
    after_res: dict[str, Any] = {}
    train_res: dict[str, Any] = {"history": [], "final_stats": {}}

    try:
        with ScheduleGuard(max_wall_minutes=max_wall, stop_before_local=stop_before) as guard:
            if bridge_steps > 0 and (wp1_data_dir / "calibration.json").exists():
                wp1_suite = load_phase0_suite(wp1_data_dir)
                rng_b = random.Random(seed + 77)
                abstain_p = [p for p in wp1_suite.healing_sft_pairs if "<abstain" in p[1]]
                search_p = [p for p in wp1_suite.healing_sft_pairs if "<search>" in p[1]]
                answer_p = [p for p in wp1_suite.healing_sft_pairs if "<answer>" in p[1]]
                rng_b.shuffle(search_p)
                rng_b.shuffle(answer_p)
                proc_bridge = generate_wp2_suite(seed=seed + 77, train_per_bucket=150, eval_per_bucket=5)["train"]
                bridge_pairs: list[tuple[Any, ...]] = []
                bridge_pairs.extend(abstain_p[:320])
                bridge_pairs.extend(search_p[:400])
                bridge_pairs.extend(answer_p[:400])
                bridge_pairs.extend((ex.prompt, ex.direct_completion, ex.loop_completions) for ex in proc_bridge)
                rng_b.shuffle(bridge_pairs)

                bridge_tcfg = WP2TrainConfig(
                    max_steps=bridge_steps,
                    batch_size=int(bridge_cfg.get("batch_size", 2)),
                    grad_accum_steps=int(bridge_cfg.get("grad_accum_steps", 8)),
                    learning_rate=float(bridge_cfg.get("learning_rate", 2.0e-5)),
                    adapter_lr_mult=float(bridge_cfg.get("adapter_lr_mult", 2.0)),
                    warmup_steps=int(bridge_cfg.get("warmup_steps", 12)),
                    max_length=int(bridge_cfg.get("max_length", 384)),
                    save_every_steps=bridge_steps,
                    log_every_steps=20,
                    use_8bit_adam=bool(bridge_cfg.get("use_8bit_adam", True)),
                )
                bridge_ckpt = AtomicCheckpointer(out_dir / "bridge_checkpoints", keep_last=1, keep_best=1)
                bridge_logger = MetricLogger(out_dir / "bridge_logs", use_tensorboard=True)
                try:
                    run_wp2_training(
                        model=model,
                        tokenizer=tokenizer,
                        train_pairs=bridge_pairs,
                        cfg=bridge_tcfg,
                        checkpointer=bridge_ckpt,
                        schedule_guard=guard,
                        logger=bridge_logger,
                        manifest={**manifest, "stage": "bridge"},
                        device=device,
                        fixed_loops=None,
                        resume_from_latest=True,
                    )
                finally:
                    bridge_logger.close()
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            ref_model = make_frozen_reference(model, device=device)
            before_res = _evaluate_unified(
                model.to(device),
                tokenizer,
                env_runner,
                eval_items,
                device=device,
                halt_threshold=halt_thr,
                max_new_tokens=eval_toks,
                use_bf16_amp=use_bf16_amp,
                pareto_cap=int(eval_cfg.get("pareto_cap", 20)),
            )

            if not guard.should_stop():
                train_res = run_grpo_training(
                    model=model,
                    ref_model=ref_model,
                    tokenizer=tokenizer,
                    env_runner=env_runner,
                    train_items=suite["train"],
                    cfg=grpo_cfg,
                    checkpointer=ckpt,
                    schedule_guard=guard,
                    logger=logger,
                    manifest=manifest,
                    device=device,
                    seed=seed,
                    resume_from_latest=True,
                )
            after_res = _evaluate_unified(
                model,
                tokenizer,
                env_runner,
                eval_items,
                device=device,
                halt_threshold=halt_thr,
                max_new_tokens=eval_toks,
                use_bf16_amp=use_bf16_amp,
                pareto_cap=int(eval_cfg.get("pareto_cap", 20)),
            )
    finally:
        logger.close()
        env_runner.close()
        if ref_model is not None:
            del ref_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "db_sha256": env_runner.db_sha256,
        "train_items": len(suite["train"]),
        "eval_items": len(eval_items),
        "before": before_res,
        "after": after_res,
        "train_final_stats": train_res["final_stats"],
        "train_history": train_res["history"],
    }
    (out_dir / "wp3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_wp3_diagnostics(summary, plot_path)
    print(json.dumps({k: v for k, v in summary.items() if k != "train_history"}, indent=2))


if __name__ == "__main__":
    main()
