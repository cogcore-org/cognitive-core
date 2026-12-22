#!/usr/bin/env python3
"""Final Cross-Scale Causal Reliance & Hard Reasoning Pareto Audit (0.6B / 1.7B / SmolLM2-1.7B / Qwen3-4B)."""

from __future__ import annotations

import gc
import json
import os
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig

from poc6b_1_7b_causal_comparison import _eval_closed_book, _eval_triworld_zero_shot, _gen_rec, _gen_unpruned


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("~/llm/outputs/cognitive-core/poc8_causal_scaling").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path("/home/moy/workspaces/projects/cognitive-core/reports/scaling_and_cross_family.png")

    rng = random.Random(42)
    tqa_rows = [json.loads(l) for l in Path("~/llm/datasets/cognitive-core/poc_bakeoff/triviaqa_val.jsonl").expanduser().read_text().splitlines() if l.strip()]
    rng.shuffle(tqa_rows)
    tqa_ans = [str(r["answer"]).strip() for r in tqa_rows if str(r["answer"]).strip()]
    tqa_items = []
    for r in tqa_rows[160:240]:
        a_t = str(r["answer"]).strip()
        al = [str(x).strip() for x in (r.get("aliases") or [a_t]) if str(x).strip()]
        cands = [x for x in tqa_ans if x.lower() not in {y.lower() for y in al}]
        tqa_items.append({"question": r["question"], "a_true": a_t, "aliases": al, "a_cf": rng.choice(cands)})
    distractors = [f"Historical record unrelated to query {i}." for i in range(20)]

    # Evaluate Unpruned 4B Base vs Pruned 4B (2.41B) WP3 + Unpruned SmolLM2 vs Pruned SmolLM2 on identical unseen TriviaQA Tri-World!
    results: dict[str, Any] = {}

    for label, hf_id, unp_dtype in [
        ("unpruned_qwen3_0.6b", "Qwen/Qwen3-0.6B-Base", torch.bfloat16),
        ("unpruned_qwen3_4b", "Qwen/Qwen3-4B-Base", torch.bfloat16),
        ("unpruned_smollm2_1.7b", "HuggingFaceTB/SmolLM2-1.7B", torch.bfloat16),
    ]:
        tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mod = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=unp_dtype, local_files_only=True).to(device).eval()
        fn = lambda p, m=mod, t=tok: _gen_unpruned(m, t, p, device)
        results[label] = {
            "params": sum(p.numel() for p in mod.parameters()),
            "closed_book_triviaqa": _eval_closed_book(fn, tqa_items),
            "triviaqa_triworld_zs": _eval_triworld_zero_shot(fn, tqa_items, distractors, 11),
        }
        del mod
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Load healed unpruned 1.7B and CogCore checkpoints from poc6b + qwen3_4b_wp3 + smollm2 + v5
    poc6b_path = Path("~/llm/outputs/cognitive-core/poc6b_1_7b_causal/results.json").expanduser()
    if poc6b_path.exists():
        p6b = json.loads(poc6b_path.read_text(encoding="utf-8"))
        results["healed_unpruned_1.7b"] = {"params": 1720574976, **p6b["unpruned_1.7b"]}
        results["cogcore_qwen3_1.7b_v3"] = {"params": 1086120960, **p6b["cogcore_1.09b_v3"]}

    cog_specs = [
        (
            "cogcore_qwen3_0.6b_wp3",
            Path("~/llm/outputs/cognitive-core/wp1_phase0/pruned_wanda_40"),
            Path("~/llm/outputs/cognitive-core/wp3_micro_0.6b/checkpoints/best"),
            RecurrentDepthConfig(6, 16, 6, 4, loop_gate_init=1.0),
        ),
        (
            "cogcore_smollm2_1.7b_wp3",
            Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/pruned_core"),
            Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/wp3_checkpoints/best"),
            RecurrentDepthConfig(4, 16, 4, 4, loop_gate_init=1.0),
        ),
        (
            "cogcore_qwen3_4b_wp3",
            Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wanda60/pruned_core"),
            Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wp3/checkpoints/best"),
            RecurrentDepthConfig(6, 24, 6, 4, loop_gate_init=1.0),
        ),
    ]
    v5_best = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v5/checkpoints/best").expanduser()
    if v5_best.exists():
        cog_specs.append((
            "cogcore_qwen3_1.7b_v5",
            Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60"),
            v5_best,
            RecurrentDepthConfig(6, 16, 6, 4, loop_gate_init=1.0),
        ))

    for cname, p_dir, ck_dir, rcfg in cog_specs:
        cands = sorted(ck_dir.expanduser().glob("**/model.safetensors"))
        if not cands:
            continue
        base, tok = load_pruned_model(p_dir.expanduser(), torch_dtype=torch.bfloat16)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        rec = RecurrentDepthCausalLM(base, rcfg)
        rec.load_state_dict(load_file(str(cands[-1]), device="cpu"), strict=False)
        rec.to(device).eval()
        fn = lambda p, m=rec, t=tok: _gen_rec(m, t, p, device)
        results[cname] = {
            "params": sum(p.numel() for p in base.parameters()),
            "closed_book_triviaqa": _eval_closed_book(fn, tqa_items),
            "triviaqa_triworld_zs": _eval_triworld_zero_shot(fn, tqa_items, distractors, 11),
        }
        del rec, base
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2-panel Cross-Scale & Cross-Family Visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))
    pairs = [
        ("Qwen3-0.6B\n(596M->490M)", "unpruned_qwen3_0.6b", "cogcore_qwen3_0.6b_wp3"),
        ("Qwen3-1.7B\n(1.72B->1.09B)", "healed_unpruned_1.7b", "cogcore_qwen3_1.7b_v5" if "cogcore_qwen3_1.7b_v5" in results else "cogcore_qwen3_1.7b_v3"),
        ("SmolLM2-1.7B\n(1.71B->986M)", "unpruned_smollm2_1.7b", "cogcore_smollm2_1.7b_wp3"),
        ("Qwen3-4B\n(4.02B->2.41B)", "unpruned_qwen3_4b", "cogcore_qwen3_4b_wp3"),
    ]
    px = np.arange(len(pairs))
    unp_triv = [results.get(u, {}).get("closed_book_triviaqa", 0.0) for _, u, _ in pairs]
    cog_triv = [results.get(c, {}).get("closed_book_triviaqa", 0.0) for _, _, c in pairs]
    ax1.bar(px - 0.18, unp_triv, 0.35, label="Unpruned Closed-Book TriviaQA")
    ax1.bar(px + 0.18, cog_triv, 0.35, label="Cognitive Core Closed-Book TriviaQA")
    ax1.set_xticks(px)
    ax1.set_xticklabels([l for l, _, _ in pairs], fontsize=8)
    ax1.set_ylim(0, 0.50)
    ax1.set_ylabel("Closed-Book Recall (Lower = Better Stripped)")
    ax1.set_title("Cross-Scale & Cross-Family Fact Stripping")
    ax1.legend(fontsize=8)

    unp_ov = [results.get(u, {}).get("triviaqa_triworld_zs", {}).get("parametric_override_cf", 0.0) for _, u, _ in pairs]
    cog_ov = [results.get(c, {}).get("triviaqa_triworld_zs", {}).get("parametric_override_cf", 0.0) for _, _, c in pairs]
    unp_cf = [results.get(u, {}).get("triviaqa_triworld_zs", {}).get("m_cf_acc", 0.0) for _, u, _ in pairs]
    cog_cf = [results.get(c, {}).get("triviaqa_triworld_zs", {}).get("m_cf_acc", 0.0) for _, _, c in pairs]
    ax2.bar(px - 0.27, unp_cf, 0.25, label="Unpruned CF Faithfulness")
    ax2.bar(px - 0.02, cog_cf, 0.25, label="Cognitive Core CF Faithfulness")
    ax2.bar(px + 0.27, unp_ov, 0.25, label="Unpruned Param Override Rate")
    ax2.set_xticks(px)
    ax2.set_xticklabels([l for l, _, _ in pairs], fontsize=8)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Rate")
    ax2.set_title("Zero-Shot Counterfactual Faithfulness & Parametric Overrides")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
