#!/usr/bin/env python3
"""PoC 2 (Idea 5): Evaluate Think-to-Query retrieval recall and EM across loop depths T=1..4."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.envs.unified_env import UnifiedEnvRunner, build_unified_suite
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()

    base, tokenizer = load_pruned_model(model_dir, torch_dtype=torch.float32)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0,
    )
    model = RecurrentDepthCausalLM(base, rcfg)
    w_path = args.weights.expanduser()
    if w_path.is_dir():
        cands = sorted(w_path.glob("**/model.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No model.safetensors found under {w_path}")
        w_path = cands[-1]
    sd = load_file(str(w_path), device="cpu")
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    suite = build_unified_suite(
        wp1_data_dir=wp1_data_dir,
        seed=args.seed,
        procedural_train_per_bucket=120,
        procedural_eval_per_bucket=15,
        wp1_eval_fraction=0.25,
    )
    hp_eval = [it for it in suite["eval"] if it.task == "hotpot_live"][:24]
    env_runner = UnifiedEnvRunner(db_path=wp1_data_dir / "memory.db")

    modes: list[tuple[str, int | None, float]] = [
        ("T=1", 1, 0.75),
        ("T=2", 2, 0.75),
        ("T=3", 3, 0.75),
        ("T=4", 4, 0.75),
        ("adaptive_tau_0.75", None, 0.75),
    ]
    results: dict[str, Any] = {"weights": str(args.weights), "n_items": len(hp_eval), "modes": {}}

    try:
        for label, fix_t, tau in modes:
            em_sum = 0.0
            rec_sum = 0.0
            any_hit_sum = 0.0
            ret_sum = 0.0
            depth_sum = 0.0
            ms_sum = 0.0
            for item in hp_eval:
                ep = env_runner.run_episode(
                    model, tokenizer, item, stochastic=False, device=device,
                    max_new_tokens=36, halt_threshold=tau, fixed_loops=fix_t, use_bf16_amp=True,
                )
                tr = ep["trace"]
                em_sum += float(ep["reward"].correct)
                rec_sum += float(tr.get("gold_doc_recall", 0.0))
                any_hit_sum += 1.0 if int(tr.get("gold_doc_hits", 0)) > 0 else 0.0
                ret_sum += float(tr["n_retrievals"])
                depth_sum += float(tr["mean_gen_depth"])
                ms_sum += float(tr["ms_per_example"])
            n = float(max(1, len(hp_eval)))
            results["modes"][label] = {
                "em": round(em_sum / n, 4),
                "gold_doc_recall": round(rec_sum / n, 4),
                "any_gold_doc_hit": round(any_hit_sum / n, 4),
                "mean_retrievals": round(ret_sum / n, 4),
                "mean_gen_depth": round(depth_sum / n, 4),
                "ms_per_example": round(ms_sum / n, 2),
            }
    finally:
        env_runner.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
