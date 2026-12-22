#!/usr/bin/env python3
"""PoC 7 (Part A): OOD Depth Extrapolation (T=1..6 on d=1..6) for 1.7B Cognitive Core."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.envs.unified_env import (
    UnifiedEnvRunner,
    UnifiedEpisodeItem,
    _make_directed_graph_walk,
    _make_fsm_walk_rl,
)
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _build_ood_items(seed: int = 7777, per_bucket: int = 12) -> list[UnifiedEpisodeItem]:
    rng = random.Random(seed)
    items: list[UnifiedEpisodeItem] = []
    for d in (1, 2, 3, 4, 5, 6):
        for i in range(per_bucket):
            items.append(_make_directed_graph_walk(f"ood_gw_d{d}_{i:03d}", d, rng))
            items.append(_make_fsm_walk_rl(f"ood_fw_d{d}_{i:03d}", d, rng))
    return items


def _eval_checkpoint(
    name: str,
    weights_path: Path,
    base_dir: Path,
    items: list[UnifiedEpisodeItem],
    device: torch.device,
) -> dict[str, Any]:
    base, tokenizer = load_pruned_model(base_dir, torch_dtype=torch.float32)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0,
    )
    model = RecurrentDepthCausalLM(base, rcfg)
    w_path = weights_path.expanduser()
    if w_path.is_dir():
        cands = sorted(w_path.glob("**/model.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No model.safetensors found under {w_path}")
        w_path = cands[-1]
    sd = load_file(str(w_path), device="cpu")
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    env_runner = UnifiedEnvRunner(db_path=None)
    # Build accuracy matrix (d=1..6 x T=1..6) using direct generate_adaptive with allow_extrapolate=True
    matrix: dict[str, dict[str, float]] = {str(d): {} for d in (1, 2, 3, 4, 5, 6)}
    by_task_d: dict[str, dict[str, dict[str, float]]] = {}
    amp_enabled = device.type == "cuda"

    try:
        from cogcore.envs.protocol_strict import parse_strict_action
        from cogcore.eval.metrics import alias_exact_match

        for t_fix in (1, 2, 3, 4, 5, 6):
            buckets: dict[int, list[float]] = {d: [] for d in (1, 2, 3, 4, 5, 6)}
            for it in items:
                enc = tokenizer(it.prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    out = model.generate_adaptive(
                        enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=20,
                        fixed_loops=t_fix,
                        allow_extrapolate=True,
                        eos_token_id=tokenizer.eos_token_id,
                        stop_substrings=("</answer>", "</search>", "<abstain/>"),
                        tokenizer=tokenizer,
                    )
                txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
                act = parse_strict_action(txt)
                ok = 1.0 if (act.is_valid and act.kind == "answer" and alias_exact_match(act.content, it.answer, it.aliases) >= 1.0) else 0.0
                buckets[it.difficulty].append(ok)
                by_task_d.setdefault(it.task, {}).setdefault(str(it.difficulty), {}).setdefault(f"T={t_fix}", 0.0)
                by_task_d[it.task][str(it.difficulty)][f"T={t_fix}"] += ok
            for d in (1, 2, 3, 4, 5, 6):
                matrix[str(d)][f"T={t_fix}"] = round(sum(buckets[d]) / max(1, len(buckets[d])), 4)
        per_bucket = len(items) // 12  # 2 tasks * 6 depths
        for task_m in by_task_d.values():
            for d_m in task_m.values():
                for k in list(d_m.keys()):
                    d_m[k] = round(d_m[k] / max(1, per_bucket), 4)
    finally:
        env_runner.close()

    del model, base
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"name": name, "weights": str(weights_path), "matrix_d_by_T": matrix, "by_task": by_task_d}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-name", type=str, default=None)
    parser.add_argument("--extra-weights", type=Path, default=None)
    args = parser.parse_args()

    seed_everything(7777)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/poc7_ood_depth").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    items = _build_ood_items(seed=7777, per_bucket=12)

    runs = [
        _eval_checkpoint(
            "wp3_1.7b_wanda60_v2",
            Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v2/checkpoints/best/best_step_000060/model.safetensors"),
            base_dir,
            items,
            device,
        )
    ]
    if args.extra_weights is not None and args.extra_weights.expanduser().exists():
        runs.append(
            _eval_checkpoint(args.extra_name or "extra", args.extra_weights, base_dir, items, device)
        )

    res = {"n_items": len(items), "runs": runs}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
