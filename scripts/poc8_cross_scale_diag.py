#!/usr/bin/env python3
"""Diagnostic: Inspect Qwen3-4B (2.41B) & SmolLM2-1.7B (986M) on hard d=1..4 Pareto + 10 live multihop traces."""

from __future__ import annotations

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


def _inspect_model(tag: str, model_dir: Path, weights_path: Path, rcfg: RecurrentDepthConfig, wp1_data_dir: Path, device: torch.device) -> dict[str, Any]:
    base, tok = load_pruned_model(model_dir, torch_dtype=torch.bfloat16)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rec = RecurrentDepthCausalLM(base, rcfg)
    for name in ("loop_gates", "input_inject", "loop_norm", "loop_step_embed", "halt_norm", "halt_proj"):
        attr = getattr(rec, name, None)
        if attr is not None:
            if isinstance(attr, torch.nn.Parameter):
                attr.data = attr.data.float()
            else:
                attr.float()
    rec.load_state_dict(load_file(str(weights_path), device="cpu"), strict=False)
    rec.to(device).eval()

    suite = build_unified_suite(wp1_data_dir=wp1_data_dir, seed=42, procedural_train_per_bucket=40, procedural_eval_per_bucket=10, wp1_eval_fraction=0.25)
    proc_eval = [it for it in suite["eval"] if it.task in {"graph_walk", "fsm_walk"}][:40]
    hp_eval = [it for it in suite["eval"] if it.task == "hotpot_live"][:10]
    env_r = UnifiedEnvRunner(db_path=wp1_data_dir / "memory.db")

    pareto = {}
    try:
        for label, fl, tau in [("T=1", 1, 0.75), ("T=2", 2, 0.75), ("T=3", 3, 0.75), ("T=4", 4, 0.75), ("adaptive_tau_0.75", None, 0.75)]:
            acc, dep = 0.0, 0.0
            for it in proc_eval:
                ep = env_r.run_episode(rec, tok, it, stochastic=False, device=device, max_new_tokens=20, halt_threshold=tau, fixed_loops=fl, use_bf16_amp=(device.type == "cuda"))
                acc += float(ep["reward"].correct)
                dep += float(ep["trace"]["mean_gen_depth"])
            pareto[label] = {"acc": round(acc / len(proc_eval), 4), "mean_depth": round(dep / len(proc_eval), 4)}

        samples = []
        for it in hp_eval:
            ep = env_r.run_episode(rec, tok, it, stochastic=False, device=device, max_new_tokens=36, halt_threshold=0.75, use_bf16_amp=(device.type == "cuda"))
            samples.append({
                "uid": it.uid,
                "gold": it.answer,
                "correct": ep["reward"].correct,
                "outcome": ep["reward"].outcome,
                "n_ret": ep["trace"]["n_retrievals"],
                "gold_rec": ep["trace"]["gold_doc_recall"],
                "turns": [t["text"][:100] for t in ep["turns"]],
            })
    finally:
        env_r.close()

    del rec, base
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"tag": tag, "hard_proc_pareto": pareto, "hp_samples": samples}


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wp1_data = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()

    res = [
        _inspect_model(
            "qwen3_4b_post_wp2",
            Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wanda60/pruned_core").expanduser(),
            Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wanda60/wp2_checkpoints/step_000350/model.safetensors").expanduser(),
            RecurrentDepthConfig(prelude_layers=6, core_layers=24, coda_layers=6, max_loops=4, loop_gate_init=1.0),
            wp1_data,
            device,
        ),
        _inspect_model(
            "smollm2_1.7b_post_wp3",
            Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/pruned_core").expanduser(),
            sorted(Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/wp3_checkpoints/best").expanduser().glob("**/model.safetensors"))[-1],
            RecurrentDepthConfig(prelude_layers=4, core_layers=16, coda_layers=4, max_loops=4, loop_gate_init=1.0),
            wp1_data,
            device,
        ),
    ]
    out = Path("~/llm/outputs/cognitive-core/poc8_cross_scale_diag.json").expanduser()
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
