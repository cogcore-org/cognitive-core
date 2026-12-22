#!/usr/bin/env python3
"""WP2: Post-training upcycling & matched comparison (dense_direct vs dense_cot vs recurrent_adaptive)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.metrics import alias_exact_match
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.eval.plots import plot_wp2_diagnostics
from cogcore.memory.protocol import parse_model_action
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import WP2Example, generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training


def _load_base(model_dir: Path, dtype: torch.dtype, init_weights_path: Path | None = None):
    model, tokenizer = load_pruned_model(model_dir, torch_dtype=dtype)
    if init_weights_path is not None:
        from safetensors.torch import load_file

        sd = load_file(str(init_weights_path), device="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if k != "lm_head.weight"]
        bad_unexpected = [k for k in unexpected if k != "lm_head.weight"]
        if bad_missing or bad_unexpected:
            raise RuntimeError(f"Weight load mismatch from {init_weights_path}: missing={bad_missing}, unexpected={bad_unexpected}")
        if hasattr(model, "tie_weights") and getattr(model.config, "tie_word_embeddings", False):
            model.tie_weights()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def _evaluate_control(
    rec_model: RecurrentDepthCausalLM,
    tokenizer,
    eval_items: list[WP2Example],
    device: torch.device,
    halt_threshold: float = 0.75,
    fixed_loops: int | None = None,
    max_new_tokens: int = 24,
    use_bf16_amp: bool = True,
) -> dict[str, Any]:
    rec_model.eval()
    base_tok_flops = rec_model.estimate_forward_flops_per_token(1.0)

    total_correct = 0.0
    total_ms = 0.0
    total_gen_toks = 0
    total_gen_depth = 0.0
    total_peak_gen_depth = 0.0
    total_prompt_depth = 0.0
    total_flops = 0.0

    by_diff: dict[int, dict[str, Any]] = {}
    by_task: dict[str, dict[str, Any]] = {}
    amp_enabled = device.type == "cuda" and use_bf16_amp
    for item in eval_items:
        enc = tokenizer(item.prompt, return_tensors="pt", truncation=True, max_length=384).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            out = rec_model.generate_adaptive(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                halt_threshold=halt_threshold,
                fixed_loops=fixed_loops,
                eos_token_id=tokenizer.eos_token_id,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_text = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
        act = parse_model_action(gen_text)
        pred = act.content if act.kind == "answer" else gen_text.splitlines()[0].strip() if gen_text else ""
        acc = alias_exact_match(pred, item.answer)

        n_gen = len(out["generated_ids"])
        mean_gd = float(out["mean_gen_depth"])
        peak_gd = max(out["token_depths"]) if out["token_depths"] else 1
        mean_pd = sum(out["prompt_depths"]) / float(max(1, len(out["prompt_depths"])))
        ex_flops = sum(rec_model.estimate_forward_flops_per_token(d) for d in out["token_depths"])

        total_correct += acc
        total_ms += elapsed_ms
        total_gen_toks += n_gen
        total_gen_depth += mean_gd * n_gen
        total_peak_gen_depth += peak_gd
        total_prompt_depth += mean_pd
        total_flops += ex_flops

        for store, key in ((by_diff, item.difficulty), (by_task, item.task)):
            bucket = store.setdefault(
                key,
                {
                    "n": 0,
                    "correct": 0.0,
                    "gen_depth_sum": 0.0,
                    "peak_gen_depth_sum": 0.0,
                    "prompt_depth_sum": 0.0,
                    "ms_sum": 0.0,
                },
            )
            bucket["n"] += 1
            bucket["correct"] += acc
            bucket["gen_depth_sum"] += mean_gd
            bucket["peak_gen_depth_sum"] += peak_gd
            bucket["prompt_depth_sum"] += mean_pd
            bucket["ms_sum"] += elapsed_ms

    n = max(1, len(eval_items))
    diff_summary = {
        str(d): {
            "accuracy": round(b["correct"] / b["n"], 4),
            "mean_gen_depth": round(b["gen_depth_sum"] / b["n"], 4),
            "mean_peak_gen_depth": round(b["peak_gen_depth_sum"] / b["n"], 4),
            "mean_prompt_depth": round(b["prompt_depth_sum"] / b["n"], 4),
            "ms_per_example": round(b["ms_sum"] / b["n"], 2),
        }
        for d, b in sorted(by_diff.items())
    }
    task_summary = {
        t: {
            "accuracy": round(b["correct"] / b["n"], 4),
            "mean_gen_depth": round(b["gen_depth_sum"] / b["n"], 4),
            "mean_peak_gen_depth": round(b["peak_gen_depth_sum"] / b["n"], 4),
            "mean_prompt_depth": round(b["prompt_depth_sum"] / b["n"], 4),
            "ms_per_example": round(b["ms_sum"] / b["n"], 2),
        }
        for t, b in sorted(by_task.items())
    }
    return {
        "overall_accuracy": round(total_correct / n, 4),
        "ms_per_example": round(total_ms / n, 2),
        "mean_gen_tokens": round(total_gen_toks / n, 2),
        "mean_gen_depth": round(total_gen_depth / max(1, total_gen_toks), 4),
        "mean_peak_gen_depth": round(total_peak_gen_depth / n, 4),
        "mean_prompt_depth": round(total_prompt_depth / n, 4),
        "mean_rel_flops": round((total_flops / n) / max(1.0, base_tok_flops), 2),
        "by_difficulty": diff_summary,
        "by_task": task_summary,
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
    init_weights_path = Path(cfg["init_weights_path"]).expanduser() if cfg.get("init_weights_path") else None
    wp1_data_dir = Path(cfg["wp1_data_dir"]).expanduser()
    out_dir = Path(cfg["output_dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path(cfg["report_plot_path"])

    param_dtype_str = str(cfg.get("param_dtype", cfg.get("dtype", "float32")))
    amp_dtype_str = str(cfg.get("amp_dtype", "bfloat16"))
    dtype = torch.bfloat16 if param_dtype_str == "bfloat16" and torch.cuda.is_available() else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16_amp = amp_dtype_str == "bfloat16" and device.type == "cuda"

    rcfg_dict = cfg["recurrent"]
    rcfg = RecurrentDepthConfig(**rcfg_dict)

    sched_cfg = cfg.get("schedule", {})
    max_wall = args.max_wall_minutes if args.max_wall_minutes is not None else sched_cfg.get("max_wall_minutes")
    stop_before = args.stop_before_local if args.stop_before_local is not None else sched_cfg.get("stop_before_local")

    # 1. Step-0 exact identity check (T=1 always 0; T=max_loops only 0 when loop_gate_init=0)
    base0, tokenizer = _load_base(model_dir, dtype, init_weights_path=init_weights_path)
    base0.to(device).eval()
    probe_x = tokenizer("Track register x modulo 7.\nAction:", return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        raw_logits = base0(input_ids=probe_x).logits
    rec0 = RecurrentDepthCausalLM(base0, rcfg).to(device).eval()
    with torch.no_grad():
        t1_diff = float((raw_logits - rec0(probe_x, num_loops=1)["logits"]).abs().max().item())
        tmax_diff = float((raw_logits - rec0(probe_x, num_loops=rcfg.max_loops)["logits"]).abs().max().item())
    del base0, rec0
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Build WP2 dataset + mix WP1 grounded QA pairs
    data_cfg = cfg["data"]
    suite = generate_wp2_suite(
        seed=seed,
        train_per_bucket=int(data_cfg.get("train_per_bucket", 250)),
        eval_per_bucket=int(data_cfg.get("eval_per_bucket", 35)),
    )
    direct_pairs: list[tuple[Any, ...]] = [(ex.prompt, ex.direct_completion) for ex in suite["train"]]
    cot_pairs: list[tuple[Any, ...]] = [(ex.prompt, ex.cot_completion) for ex in suite["train"]]
    recurrent_pairs: list[tuple[Any, ...]] = [
        (ex.prompt, ex.direct_completion, ex.loop_completions) for ex in suite["train"]
    ]

    wp1_mix = int(data_cfg.get("wp1_mix_count", 0))
    if wp1_mix > 0 and (wp1_data_dir / "calibration.json").exists():
        wp1_suite = load_phase0_suite(wp1_data_dir)
        rng = random.Random(seed)
        extra = wp1_suite.healing_sft_pairs[:wp1_mix]
        direct_pairs.extend(extra)
        cot_pairs.extend(extra)
        recurrent_pairs.extend(extra)
        rng.shuffle(direct_pairs)
        rng.shuffle(cot_pairs)
        rng.shuffle(recurrent_pairs)

    tcfg_dict = cfg["train"]
    tcfg = WP2TrainConfig(**tcfg_dict)
    eval_cfg = cfg["eval"]

    controls_spec = [
        ("dense_direct", direct_pairs, 1, 20),
        ("dense_cot", cot_pairs, 1, 144),
        ("recurrent_adaptive", recurrent_pairs, None, 24),
    ]

    summary: dict[str, Any] = {
        "step0_identity_max_diff": {"t1": t1_diff, "t_max": tmax_diff},
        "controls": {},
        "pareto_points": [],
        "adaptive_by_difficulty": {},
    }

    with ScheduleGuard(max_wall_minutes=max_wall, stop_before_local=stop_before) as guard:
        for name, pairs, fixed_loops, gen_toks in controls_spec:
            if guard.should_stop():
                break
            seed_everything(seed)
            base_m, tok = _load_base(model_dir, dtype, init_weights_path=init_weights_path)
            rec_m = RecurrentDepthCausalLM(base_m, rcfg)
            run_dir = out_dir / name
            ckpt = AtomicCheckpointer(run_dir / "checkpoints", keep_last=1, keep_best=1)
            logger = MetricLogger(run_dir / "logs", use_tensorboard=True)
            manifest = build_run_manifest({**cfg, "control": name}, seed=seed, repo_dir=Path(__file__).resolve().parents[1])
            try:
                train_res = run_wp2_training(
                    model=rec_m,
                    tokenizer=tok,
                    train_pairs=pairs,
                    cfg=tcfg,
                    checkpointer=ckpt,
                    schedule_guard=guard,
                    logger=logger,
                    manifest=manifest,
                    device=device,
                    fixed_loops=fixed_loops,
                    resume_from_latest=True,
                )
                eval_res = _evaluate_control(
                    rec_m,
                    tok,
                    suite["eval"],
                    device=device,
                    halt_threshold=float(eval_cfg.get("halt_threshold", 0.75)),
                    fixed_loops=fixed_loops,
                    max_new_tokens=gen_toks,
                    use_bf16_amp=use_bf16_amp,
                )
                extra_diag: dict[str, Any] = {}
                if name == "recurrent_adaptive":
                    raw_g = [round(float(x), 4) for x in rec_m.loop_gates.detach().float().cpu().tolist()]
                    tanh_g = [round(float(x), 4) for x in torch.tanh(rec_m.loop_gates.detach().float()).cpu().tolist()]
                    extra_diag["loop_gates"] = {"raw": raw_g, "tanh": tanh_g}
                summary["controls"][name] = {
                    "train_final_loss": round(train_res["losses"][-1], 4) if train_res["losses"] else None,
                    "last_stats": train_res["last_stats"],
                    **extra_diag,
                    **eval_res,
                }

                if name == "recurrent_adaptive":
                    summary["adaptive_by_difficulty"] = eval_res["by_difficulty"]
                    # Pareto sweep on a balanced subset (per task, difficulty)
                    per_b = int(eval_cfg.get("pareto_eval_per_bucket", 12))
                    per_pair = max(4, per_b // 2)
                    sub_eval: list[WP2Example] = []
                    counts: dict[tuple[str, int], int] = {}
                    for item in suite["eval"]:
                        k = (item.task, item.difficulty)
                        c = counts.get(k, 0)
                        if c < per_pair:
                            sub_eval.append(item)
                            counts[k] = c + 1

                    for t_fix in eval_cfg.get("pareto_fixed_loops", [1, 2, 3, 4]):
                        res_f = _evaluate_control(
                            rec_m,
                            tok,
                            sub_eval,
                            device=device,
                            fixed_loops=int(t_fix),
                            max_new_tokens=24,
                            use_bf16_amp=use_bf16_amp,
                        )
                        summary["pareto_points"].append(
                            {
                                "kind": "fixed",
                                "param": f"T={t_fix}",
                                "accuracy": res_f["overall_accuracy"],
                                "mean_depth": res_f["mean_gen_depth"],
                                "ms_per_example": res_f["ms_per_example"],
                                "rel_flops": res_f["mean_rel_flops"],
                                "by_task": {k: v["accuracy"] for k, v in res_f["by_task"].items()},
                            }
                        )
                    for tau in eval_cfg.get("pareto_thresholds", [0.35, 0.55, 0.75, 0.90]):
                        res_a = _evaluate_control(
                            rec_m,
                            tok,
                            sub_eval,
                            device=device,
                            halt_threshold=float(tau),
                            fixed_loops=None,
                            max_new_tokens=24,
                            use_bf16_amp=use_bf16_amp,
                        )
                        summary["pareto_points"].append(
                            {
                                "kind": "adaptive",
                                "param": f"tau={tau}",
                                "accuracy": res_a["overall_accuracy"],
                                "mean_depth": res_a["mean_gen_depth"],
                                "ms_per_example": res_a["ms_per_example"],
                                "rel_flops": res_a["mean_rel_flops"],
                                "by_task": {k: v["accuracy"] for k, v in res_a["by_task"].items()},
                            }
                        )
            finally:
                logger.close()
                del rec_m, base_m
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    (out_dir / "wp2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_wp2_diagnostics(summary, plot_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
