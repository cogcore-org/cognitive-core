#!/usr/bin/env python3
"""PoC 10: Reviewer-Completeness Pass (SmolLM2 2Wiki, Full Cosine-Gate Sweep, Stock Base Controls, Updated Figures)."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.envs.unified_env import build_unified_suite
from cogcore.eval.metrics import alias_exact_match, alias_token_f1
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig

from poc6_build_and_eval_hybrid import _build_or_load_hybrid, _eval_zero_shot_model
from poc6b_1_7b_causal_comparison import _gen_unpruned
from poc6e_v6_multiturn_abstain import _eval_2search_noisy_abstain, _eval_2wiki_with_gate
from wp1_phase0_sweep import _CONTEXT_QA_FEWSHOT
from wp3_train_eval import _select_eval_subset


_PROC_FEWSHOT = (
    "Follow the graph or state machine and output only <answer>X</answer>.\n\n"
    "Follow exactly 2 hops starting from A and output <answer>node</answer>.\n"
    "Graph: A->C; C->F; B->D; F->E.\n"
    "Action: <answer>F</answer>\n\n"
    "Simulate the state machine starting at B on bits 0 1 and output <answer>state</answer>.\n"
    "Rules: (A,0)->C; (A,1)->D; (B,0)->E; (B,1)->A; (C,0)->B; (C,1)->F; "
    "(D,0)->E; (D,1)->C; (E,0)->F; (E,1)->B; (F,0)->D; (F,1)->A.\n"
    "Action: <answer>B</answer>\n\n"
)


def _eval_stock_base_procedural(model, tok, proc_items, device: torch.device) -> dict[str, Any]:
    by_diff: dict[int, list[float]] = {}
    lat_ms: list[float] = []
    for it in proc_items:
        prompt = f"{_PROC_FEWSHOT}{it.prompt}"
        t0 = time.perf_counter()
        raw = _gen_unpruned(model, tok, prompt, device, max_new_tokens=16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        act = parse_strict_action(raw)
        pred = act.content if act.kind == "answer" else raw.replace("<answer>", "").replace("</answer>", "").strip().split()[0] if raw.strip() else ""
        ok = alias_exact_match(pred, it.answer, it.aliases)
        by_diff.setdefault(int(it.difficulty), []).append(float(ok))
    all_scores = [v for vals in by_diff.values() for v in vals]
    return {
        "n": len(all_scores),
        "overall_acc": round(sum(all_scores) / max(1, len(all_scores)), 4),
        "by_difficulty": {str(d): round(sum(vals) / max(1, len(vals)), 4) for d, vals in sorted(by_diff.items())},
        "ms_per_example": round(sum(lat_ms) / max(1, len(lat_ms)), 2),
    }


def _eval_stock_base_2wiki_rag(model, tok, hidx, val_rows: list[dict[str, Any]], device: torch.device, n_eval: int = 100) -> dict[str, Any]:
    em_sum, f1_sum, rec_sum = 0.0, 0.0, 0.0
    lat_ms: list[float] = []
    rows = val_rows[:n_eval]
    for row in rows:
        hits = hidx.search(row["question"], top_k=2, mode="hybrid")
        ev_lines = "\n".join(f"[{i}] {h.title}: {h.text[:320]}" for i, h in enumerate(hits, 1)) if hits else "[1] No results."
        supp = {t.strip().lower() for t in row.get("supporting_titles", []) if t.strip()}
        hit_t = {h.title.strip().lower() for h in hits if h.title.strip()}
        rec_sum += (len(supp & hit_t) / float(len(supp))) if supp else 0.0
        prompt = f"{_CONTEXT_QA_FEWSHOT}Passages:\n{ev_lines}\nQuestion: {row['question']}\nAnswer:"
        t0 = time.perf_counter()
        raw = _gen_unpruned(model, tok, prompt, device, max_new_tokens=20)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        aliases = row.get("aliases") or [row["answer"]]
        em_sum += alias_exact_match(raw, row["answer"], aliases)
        f1_sum += alias_token_f1(raw, row["answer"], aliases)
    denom = float(max(1, len(rows)))
    return {
        "n": len(rows),
        "2wiki_em": round(em_sum / denom, 4),
        "2wiki_f1": round(f1_sum / denom, 4),
        "2wiki_gold_doc_recall": round(rec_sum / denom, 4),
        "ms_per_example": round(sum(lat_ms) / max(1, len(lat_ms)), 2),
    }


def _update_flagship_plot(v6_res: dict[str, Any], poc10_res: dict[str, Any], out_path: Path) -> None:
    unp_path = Path("~/llm/outputs/cognitive-core/stage3_unpruned_1_7b_fullstack/results.json").expanduser()
    v5_path = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v5/results.json").expanduser()
    unp = json.loads(unp_path.read_text()) if unp_path.exists() else {}
    v5 = json.loads(v5_path.read_text()) if v5_path.exists() else {}
    cg = poc10_res.get("cosine_gate_sweep", {})
    v6_cg = v6_res.get("cosine_gate_ablation", {})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))
    labels = ["Unpruned 1.72B", "CogCore v3_poc2", "CogCore v5", "CogCore v6_unified"]
    x = np.arange(len(labels))
    w = 0.25

    trivia = [unp.get("closed_book_triviaqa", 0.2875), 0.0375, 0.0250, v6_res.get("closed_book_triviaqa", 0.025)]
    twc = [
        unp.get("triviaqa_triworld_zs", {}).get("twc", 0.4875),
        0.0,
        v5.get("triviaqa_ood_triworld", {}).get("twc", 0.90),
        v6_res.get("triviaqa_triworld_zs_n80", {}).get("twc", 0.925),
    ]
    cf = [
        unp.get("triviaqa_triworld_zs", {}).get("m_cf_acc", 0.85),
        0.95,
        v5.get("triviaqa_ood_triworld", {}).get("m_cf_acc", 0.9667),
        v6_res.get("triviaqa_triworld_zs_n80", {}).get("m_cf_acc", 0.975),
    ]
    ax1.bar(x - w, trivia, w, label="Closed-Book Trivia (Lower=Better)")
    ax1.bar(x, twc, w, label="OOD TriviaQA TWC")
    ax1.bar(x + w, cf, w, label="CF Faithfulness")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5, rotation=12)
    ax1.set_ylim(0, 1.08)
    ax1.set_title("A. Fact Stripping & OOD Causal Grounding")
    ax1.legend(fontsize=7.5, loc="upper left")

    abs_raw = [
        unp.get("zero_shot_2wiki_hybrid", {}).get("unseen_triviaqa_noisy_abstain", 0.025),
        v6_res.get("multiturn_noisy_comparison", {}).get("v3_poc2", {}).get("2search_raw", {}).get("abstain_rate", 0.0),
        v6_res.get("multiturn_noisy_comparison", {}).get("v5", {}).get("2search_raw", {}).get("abstain_rate", 0.2375),
        v6_cg.get("no_gate", {}).get("triviaqa_2search", {}).get("abstain_rate", 0.10),
    ]
    abs_sim060 = [
        0.0,
        cg.get("v3_poc2_sim_0.60", {}).get("triviaqa_2search", {}).get("abstain_rate", 0.0),
        cg.get("v5_sim_0.60", {}).get("triviaqa_2search", {}).get("abstain_rate", 0.0),
        v6_cg.get("sim_0.60", {}).get("triviaqa_2search", {}).get("abstain_rate", 0.575),
    ]
    em_2w = [
        0.29,
        0.29,
        cg.get("v5_sim_0.60", {}).get("2wiki", {}).get("2wiki_em", v5.get("zero_shot_2wiki_hybrid", {}).get("2wiki_em", 0.29)),
        v6_cg.get("sim_0.60", {}).get("2wiki", {}).get("2wiki_em", 0.23),
    ]
    ax2.bar(x - w, abs_raw, w, label="Noisy Abstain (No Gate)")
    ax2.bar(x, abs_sim060, w, label="2-Search Abstain (+Sim Gate 0.60)")
    ax2.bar(x + w, em_2w, w, label="Zero-Shot 2Wiki EM")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5, rotation=12)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("B. Multi-Turn Off-Topic Abstain & 2Wiki Transfer")
    ax2.legend(fontsize=7.5, loc="upper left")

    for tag, pts, mk in [
        ("CogCore v6_unified Fixed T=1..4", [p for p in v6_res.get("unified_eval", {}).get("pareto_points", []) if p["kind"] == "fixed"], "-o"),
        ("Unpruned 1.72B Fixed T=1..4", [p for p in unp.get("unified_eval", {}).get("pareto_points", []) if p["kind"] == "fixed"], "--s"),
    ]:
        if pts:
            ax3.plot([p["ms_per_example"] for p in pts], [p["accuracy"] for p in pts], mk, label=tag)
    for p in v6_res.get("unified_eval", {}).get("pareto_points", []):
        if p["kind"] == "adaptive":
            ax3.scatter([p["ms_per_example"]], [p["accuracy"]], s=110, marker="*", zorder=5, label=f"v6 Adapt {p['param']}")
    ax3.set_xlabel("Latency (ms / example)")
    ax3.set_ylabel("Accuracy (Stratified n=40)")
    ax3.set_ylim(0.4, 0.90)
    ax3.set_title("C. Compute-Accuracy Pareto Frontier")
    ax3.legend(fontsize=7.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_poc10(poc10_res: dict[str, Any], v6_res: dict[str, Any], out_path: Path) -> None:
    cg = poc10_res.get("cosine_gate_sweep", {})
    v6_cg = v6_res.get("cosine_gate_ablation", {})
    sb = poc10_res.get("stock_base_controls", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Panel A: Cosine-gate operating curves (Off-topic 2-search abstain vs 2Wiki EM)
    curves = {
        "CogCore 1.09B v6_unified": [
            ("no_gate", v6_cg.get("no_gate", {})),
            ("0.55", v6_cg.get("sim_0.55", {})),
            ("0.60", v6_cg.get("sim_0.60", {})),
            ("0.65", cg.get("v6_sim_0.65", {})),
        ],
        "CogCore 1.09B v5": [
            ("no_gate", {"2wiki": {"2wiki_em": 0.29}, "triviaqa_2search": v6_res.get("multiturn_noisy_comparison", {}).get("v5", {}).get("2search_raw", {})}),
            ("0.55", {"2wiki": {"2wiki_em": 0.29}, "triviaqa_2search": v6_res.get("multiturn_noisy_comparison", {}).get("v5", {}).get("2search_sim055", {})}),
            ("0.60", cg.get("v5_sim_0.60", {})),
            ("0.65", cg.get("v5_sim_0.65", {})),
        ],
        "CogCore 1.09B v3_poc2": [
            ("no_gate", {"2wiki": {"2wiki_em": 0.29}, "triviaqa_2search": v6_res.get("multiturn_noisy_comparison", {}).get("v3_poc2", {}).get("2search_raw", {})}),
            ("0.60", cg.get("v3_poc2_sim_0.60", {})),
        ],
        "CogCore 2.41B (Qwen3-4B)": [
            ("no_gate", cg.get("qwen3_4b_no_gate", {})),
            ("0.60", cg.get("qwen3_4b_sim_0.60", {})),
        ],
    }
    for label, pts in curves.items():
        xs = [p[1].get("triviaqa_2search", {}).get("abstain_rate", 0.0) for p in pts if p[1]]
        ys = [p[1].get("2wiki", {}).get("2wiki_em", 0.0) for p in pts if p[1]]
        if xs:
            ax1.plot(xs, ys, "-o", label=label)
            for (tag, _), xv, yv in zip(pts, xs, ys):
                ax1.annotate(tag, (xv, yv), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax1.set_xlabel("OOD TriviaQA 2-Search Noisy Abstain Rate (Higher = Safer)")
    ax1.set_ylabel("Zero-Shot 2WikiMultihopQA EM (Higher = Better)")
    ax1.set_xlim(-0.04, 1.02)
    ax1.set_ylim(0.10, 0.34)
    ax1.set_title("A. Joint Model + Cosine-Gate Frontier")
    ax1.legend(fontsize=8)

    # Panel B: Stock Base Models vs Cognitive Core on Procedural d=1..4
    diffs = ["1", "2", "3", "4"]
    xd = np.arange(len(diffs))
    stock_17 = sb.get("Qwen/Qwen3-1.7B-Base", {}).get("procedural", {}).get("by_difficulty", {})
    stock_sm = sb.get("HuggingFaceTB/SmolLM2-1.7B", {}).get("procedural", {}).get("by_difficulty", {})
    stock_4b = sb.get("Qwen/Qwen3-4B-Base", {}).get("procedural", {}).get("by_difficulty", {})
    cog_v6_d = v6_res.get("unified_eval", {}).get("procedural_by_difficulty", {})

    ax2.plot(xd, [stock_sm.get(d, 0.0) for d in diffs], "--s", label="Stock SmolLM2-1.7B (1.71B)")
    ax2.plot(xd, [stock_17.get(d, 0.0) for d in diffs], "--^", label="Stock Qwen3-1.7B (1.72B)")
    ax2.plot(xd, [stock_4b.get(d, 0.0) for d in diffs], "--D", label="Stock Qwen3-4B (4.02B)")
    ax2.plot(xd, [cog_v6_d.get(d, {}).get("accuracy", 0.0) for d in diffs], "-o", linewidth=2.4, label="Cognitive Core 1.09B v6_unified")
    ax2.set_xticks(xd)
    ax2.set_xticklabels([f"d={d}" for d in diffs])
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_ylabel("Held-Out Procedural Accuracy")
    ax2.set_title("B. Multi-Hop Procedural Depth: Stock Bases vs. Cognitive Core")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("~/llm/outputs/cognitive-core/poc10_reviewer_completeness").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    bake_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()

    results: dict[str, Any] = {"cosine_gate_sweep": {}, "stock_base_controls": {}}
    hidx, val_rows, tqa_rows = _build_or_load_hybrid(bake_dir, device)

    try:
        with ScheduleGuard(max_wall_minutes=45, stop_before_local="15:20") as guard:
            # Part A: SmolLM2-1.7B -> 986M Zero-Shot 2Wiki + noisy abstain gate
            if not guard.should_stop():
                print("[PoC10 Part A] Evaluating SmolLM2-1.7B -> 986M on unseen 2Wiki hybrid...", flush=True)
                sm_dir = Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/pruned_core").expanduser()
                sm_ckpt = Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/wp3_checkpoints/best/best_step_000060/model.safetensors").expanduser()
                base_sm, tok_sm = load_pruned_model(sm_dir, torch_dtype=torch.bfloat16)
                if tok_sm.pad_token is None:
                    tok_sm.pad_token = tok_sm.eos_token
                rec_sm = RecurrentDepthCausalLM(base_sm, RecurrentDepthConfig(4, 16, 4, 4, loop_gate_init=1.0))
                rec_sm.load_state_dict(load_file(str(sm_ckpt), device="cpu"), strict=False)
                rec_sm.to(device).eval()
                results["smollm2_986m_zero_shot_2wiki"] = _eval_zero_shot_model(rec_sm, tok_sm, hidx, val_rows, tqa_rows, device, mode="hybrid")
                results["smollm2_986m_2search_raw"] = _eval_2search_noisy_abstain(rec_sm, tok_sm, hidx, tqa_rows, device, is_rec=True, min_dense_sim=None, n_eval=80)
                results["smollm2_986m_2search_sim060"] = _eval_2search_noisy_abstain(rec_sm, tok_sm, hidx, tqa_rows, device, is_rec=True, min_dense_sim=0.60, n_eval=80)
                del rec_sm, base_sm
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Part B1: Qwen3-1.7B -> 1.09B Cosine-Gate Sweep (v5 @ 0.60/0.65, v6 @ 0.65, v3_poc2 @ 0.60)
            if not guard.should_stop():
                print("[PoC10 Part B1] Running Qwen3-1.09B cosine-gate sweep across v5, v6_unified, v3_poc2...", flush=True)
                q17_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
                base_17, tok_17 = load_pruned_model(q17_dir, torch_dtype=torch.bfloat16)
                if tok_17.pad_token is None:
                    tok_17.pad_token = tok_17.eos_token
                rec_17 = RecurrentDepthCausalLM(base_17, RecurrentDepthConfig(6, 16, 6, 4, loop_gate_init=1.0))
                sweep_specs = [
                    ("v5_sim_0.60", "~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v5/checkpoints/best/best_step_000050/model.safetensors", 0.60),
                    ("v5_sim_0.65", "~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v5/checkpoints/best/best_step_000050/model.safetensors", 0.65),
                    ("v6_sim_0.65", "~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v6_unified/checkpoints/best/best_step_000030/model.safetensors", 0.65),
                    ("v3_poc2_sim_0.60", "~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best/best_step_000060/model.safetensors", 0.60),
                ]
                for tag, ck, tau in sweep_specs:
                    if guard.should_stop():
                        break
                    rec_17.load_state_dict(load_file(str(Path(ck).expanduser()), device="cpu"), strict=False)
                    rec_17.to(device).eval()
                    results["cosine_gate_sweep"][tag] = {
                        "2wiki": _eval_2wiki_with_gate(rec_17, tok_17, hidx, val_rows, device, is_rec=True, min_dense_sim=tau, n_eval=100),
                        "triviaqa_2search": _eval_2search_noisy_abstain(rec_17, tok_17, hidx, tqa_rows, device, is_rec=True, min_dense_sim=tau, n_eval=80),
                    }
                del rec_17, base_17
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Part B2: Qwen3-4B -> 2.41B Cosine-Gate (no_gate & 0.60)
            if not guard.should_stop():
                print("[PoC10 Part B2] Evaluating Qwen3-4B -> 2.41B cosine-gate (no_gate & 0.60)...", flush=True)
                q4_dir = Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wanda60/pruned_core").expanduser()
                q4_ck = Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wp3/checkpoints/best/best_step_000060/model.safetensors").expanduser()
                base_4b, tok_4b = load_pruned_model(q4_dir, torch_dtype=torch.bfloat16)
                if tok_4b.pad_token is None:
                    tok_4b.pad_token = tok_4b.eos_token
                rec_4b = RecurrentDepthCausalLM(base_4b, RecurrentDepthConfig(6, 24, 6, 4, loop_gate_init=1.0))
                rec_4b.load_state_dict(load_file(str(q4_ck), device="cpu"), strict=False)
                rec_4b.to(device).eval()
                for tag, tau in (("qwen3_4b_no_gate", None), ("qwen3_4b_sim_0.60", 0.60)):
                    if guard.should_stop():
                        break
                    results["cosine_gate_sweep"][tag] = {
                        "2wiki": _eval_2wiki_with_gate(rec_4b, tok_4b, hidx, val_rows, device, is_rec=True, min_dense_sim=tau, n_eval=100),
                        "triviaqa_2search": _eval_2search_noisy_abstain(rec_4b, tok_4b, hidx, tqa_rows, device, is_rec=True, min_dense_sim=tau, n_eval=80),
                    }
                del rec_4b, base_4b
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Part C: Off-the-Shelf Stock Base Models (2-shot d=1..4 Procedural + 2-shot Single-Pass 2Wiki Hybrid RAG)
            u_suite = build_unified_suite(
                wp1_data_dir=wp1_data_dir, seed=42, procedural_train_per_bucket=120, procedural_eval_per_bucket=15, wp1_eval_fraction=0.25
            )
            eval_sub = _select_eval_subset(u_suite["eval"], 24)
            proc_eval = [it for it in eval_sub if it.task in {"graph_walk", "fsm_walk"}]

            for hf_id in ("Qwen/Qwen3-1.7B-Base", "HuggingFaceTB/SmolLM2-1.7B", "Qwen/Qwen3-4B-Base"):
                if guard.should_stop():
                    break
                print(f"[PoC10 Part C] Evaluating stock unmodified {hf_id}...", flush=True)
                tok_s = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
                if tok_s.pad_token is None:
                    tok_s.pad_token = tok_s.eos_token
                mod_s = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
                results["stock_base_controls"][hf_id] = {
                    "params": sum(p.numel() for p in mod_s.parameters()),
                    "procedural": _eval_stock_base_procedural(mod_s, tok_s, proc_eval, device),
                    "two_wiki_single_pass_rag": _eval_stock_base_2wiki_rag(mod_s, tok_s, hidx, val_rows, device, n_eval=100),
                }
                del mod_s
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        hidx.close()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    v6_path = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v6_unified/results.json").expanduser()
    v6_res = json.loads(v6_path.read_text()) if v6_path.exists() else {}
    _update_flagship_plot(v6_res, results, Path("/home/moy/workspaces/projects/cognitive-core/reports/v6_flagship_summary.png"))
    _plot_poc10(results, v6_res, Path("/home/moy/workspaces/projects/cognitive-core/reports/poc10_cosine_and_baselines.png"))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
