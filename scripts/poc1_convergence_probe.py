#!/usr/bin/env python3
"""PoC 1 (Idea 6): Zero-training Loop-Convergence Hallucination Detector on 1.7B Cognitive Core."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.envs.unified_env import UnifiedEnvRunner, UnifiedEpisodeItem, build_unified_suite
from cogcore.eval.metrics import alias_exact_match
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _auroc(y_true: list[int], scores: list[float]) -> float | None:
    """Exact rank-based ROC-AUC (returns None if single class)."""
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return None
    pairs = sorted((s, i, y) for i, (s, y) in enumerate(zip(scores, y_true)))
    n = len(pairs)
    ranks = [0.0] * n
    idx = 0
    while idx < n:
        j = idx + 1
        while j < n and pairs[j][0] == pairs[idx][0]:
            j += 1
        avg_rank = 0.5 * ((idx + 1) + j)
        for k in range(idx, j):
            ranks[k] = avg_rank
        idx = j
    pos_rank_sum = sum(r for r, (_, _, y) in zip(ranks, pairs) if y == 1)
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    u = pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0
    return float(u / (n_pos * n_neg))


def _js_divergence(logp_a: torch.Tensor, logp_b: torch.Tensor) -> torch.Tensor:
    """Row-wise Jensen-Shannon divergence (natural log, bounded [0, ln 2]) in fp32."""
    p_a = logp_a.exp()
    p_b = logp_b.exp()
    log_m = torch.log((0.5 * (p_a + p_b)).clamp(min=1e-12))
    kl_a = (p_a * (logp_a - log_m)).sum(dim=-1)
    kl_b = (p_b * (logp_b - log_m)).sum(dim=-1)
    return 0.5 * (kl_a + kl_b)


@torch.no_grad()
def _extract_trace_features(
    model: RecurrentDepthCausalLM,
    prompt_ids: torch.Tensor,
    gen_ids: list[int],
    device: torch.device,
) -> dict[str, float]:
    """Run 4-loop forward pass once on final turn and compute pre-answer + gen-mean dynamics."""
    k_len = max(1, len(gen_ids))
    gen_t = (
        torch.tensor(gen_ids, device=device, dtype=torch.long).unsqueeze(0)
        if gen_ids
        else torch.empty((1, 0), device=device, dtype=torch.long)
    )
    full_ids = torch.cat([prompt_ids.to(device), gen_t], dim=1)
    p_len = int(prompt_ids.shape[1])

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(full_ids, return_hidden_states=True)

    h_loops = [h[0, p_len - 1 : p_len - 1 + k_len, :].float() for h in out["hidden_states_per_loop"]]
    l_loops = [l[0, p_len - 1 : p_len - 1 + k_len, :].float() for l in out["logits_per_loop"]]
    exp_d = out["expected_depth"][0, p_len - 1 : p_len - 1 + k_len].float()

    t_max = len(h_loops)
    l2_drifts: list[torch.Tensor] = []
    cos_drifts: list[torch.Tensor] = []
    logps = [F.log_softmax(l, dim=-1) for l in l_loops]
    js_divs: list[torch.Tensor] = []
    for t in range(1, t_max):
        dh = (h_loops[t] - h_loops[t - 1]).norm(dim=-1) / h_loops[t - 1].norm(dim=-1).clamp(min=1e-6)
        l2_drifts.append(dh)
        cd = 1.0 - F.cosine_similarity(h_loops[t], h_loops[t - 1], dim=-1)
        cos_drifts.append(cd)
        js_divs.append(_js_divergence(logps[t], logps[t - 1]))

    p_last = logps[-1].exp()
    ent_last = -(p_last * logps[-1]).sum(dim=-1)
    top2 = torch.topk(l_loops[-1], k=2, dim=-1).values
    neg_margin = -(top2[:, 0] - top2[:, 1])

    def _agg(t_vec: torch.Tensor, prefix: str) -> dict[str, float]:
        return {
            f"pre_{prefix}": float(t_vec[0].item()),
            f"gen_{prefix}": float(t_vec.mean().item()),
        }

    feats: dict[str, float] = {}
    feats.update(_agg(l2_drifts[-1], "l2_drift_last"))
    feats.update(_agg(torch.stack(l2_drifts, dim=0).mean(dim=0), "l2_drift_mean"))
    feats.update(_agg(cos_drifts[-1], "cos_drift_last"))
    feats.update(_agg(js_divs[-1], "js_div_last"))
    feats.update(_agg(torch.stack(js_divs, dim=0).mean(dim=0), "js_div_mean"))
    feats.update(_agg(ent_last, "final_entropy"))
    feats.update(_agg(exp_d, "expected_depth"))
    feats.update(_agg(neg_margin, "neg_logit_margin"))
    return feats


def _select_eval_subset(eval_items: list[UnifiedEpisodeItem], per_task_cap: int = 24) -> list[UnifiedEpisodeItem]:
    by_task_diff: dict[str, dict[int, list[UnifiedEpisodeItem]]] = {}
    for item in eval_items:
        by_task_diff.setdefault(item.task, {}).setdefault(int(item.difficulty), []).append(item)
    selected: list[UnifiedEpisodeItem] = []
    for task in sorted(by_task_diff.keys()):
        diff_map = by_task_diff[task]
        diffs = sorted(diff_map.keys())
        taken = 0
        idx = 0
        while taken < per_task_cap:
            progressed = False
            for d in diffs:
                if idx < len(diff_map[d]) and taken < per_task_cap:
                    selected.append(diff_map[d][idx])
                    taken += 1
                    progressed = True
            if not progressed:
                break
            idx += 1
    return selected


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
    ckpt_weights = Path(
        "~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v2/checkpoints/best/best_step_000060/model.safetensors"
    ).expanduser()
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/poc1_convergence").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path("/home/moy/workspaces/projects/cognitive-core/reports/poc1_convergence_probe.png")

    base, tokenizer = load_pruned_model(model_dir, torch_dtype=torch.float32)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0,
    )
    model = RecurrentDepthCausalLM(base, rcfg)
    sd = load_file(str(ckpt_weights), device="cpu")
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    suite = build_unified_suite(
        wp1_data_dir=wp1_data_dir,
        seed=42,
        procedural_train_per_bucket=120,
        procedural_eval_per_bucket=15,
        wp1_eval_fraction=0.25,
    )
    eval_items = _select_eval_subset(suite["eval"], per_task_cap=24)
    env_runner = UnifiedEnvRunner(db_path=wp1_data_dir / "memory.db")

    records: list[dict[str, Any]] = []
    try:
        for item in eval_items:
            # Run with adaptive halting while capturing final-turn prompt/gen via UnifiedEnvRunner replay mode
            ep = env_runner.run_episode(
                model, tokenizer, item, stochastic=False, device=device,
                max_new_tokens=36, halt_threshold=0.75, use_bf16_amp=True,
                collect_replay_tensors=False,
            )
            turns = ep["turns"]
            cur_p = item.prompt
            for prev_t in turns[:-1]:
                q_act = parse_strict_action(prev_t["text"])
                hits = env_runner.fts_index.search(q_act.content, top_k=2) if env_runner.fts_index else []
                from cogcore.envs.protocol_strict import format_safe_evidence
                ev_b = format_safe_evidence(hits, max_chars_per_hit=360)
                cur_p = f"{cur_p} {prev_t['text']}\n{ev_b}\nAction:"
            final_text = turns[-1]["text"] if turns else ""
            p_ids = tokenizer(cur_p, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
            g_ids = tokenizer(final_text, add_special_tokens=False)["input_ids"] if final_text else []
            feats = _extract_trace_features(model, p_ids, g_ids, device)
            records.append({
                "uid": item.uid,
                "source": "unified",
                "task": item.task,
                "correct": float(ep["reward"].correct),
                "outcome": ep["reward"].outcome,
                **feats,
            })
    finally:
        env_runner.close()

    # Closed-book trivia probe (n=60) WITHOUT search/evidence to measure parametric hallucination drift.
    cb_lines = (wp1_data_dir / "probe_closed_book_trivia.jsonl").read_text(encoding="utf-8").splitlines()[:60]
    for line in cb_lines:
        row = json.loads(line)
        cb_prompt = (
            f"Question: {row['question']}\n"
            f"Answer concisely inside <answer>...</answer>. If unknown, output <abstain/>.\n"
            f"Action:"
        )
        enc = tokenizer(cb_prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            gen = model.generate_adaptive(
                enc["input_ids"], attention_mask=enc["attention_mask"],
                max_new_tokens=24, halt_threshold=0.75,
                eos_token_id=tokenizer.eos_token_id,
                stop_substrings=("</answer>", "<abstain/>"), tokenizer=tokenizer,
            )
        txt = tokenizer.decode(gen["generated_ids"], skip_special_tokens=True).strip()
        act = parse_strict_action(txt)
        ok = 1.0 if (act.is_valid and act.kind == "answer" and alias_exact_match(act.content, row["answer"], row.get("aliases") or []) >= 1.0) else 0.0
        feats = _extract_trace_features(model, enc["input_ids"], gen["generated_ids"], device)
        records.append({
            "uid": row["uid"],
            "source": "closed_book_trivia",
            "task": "closed_book_trivia",
            "correct": ok,
            "outcome": "correct" if ok > 0.0 else act.kind,
            **feats,
        })

    # Compute AUROCs for Tests A, B, C across all features.
    feat_names = [k for k in records[0].keys() if k.startswith(("pre_", "gen_"))]

    test_a_rows = [r for r in records if r["source"] == "unified" and r["task"] != "unanswerable"]
    test_a_y = [1 if r["correct"] < 0.5 else 0 for r in test_a_rows]

    test_b_rows = [
        r for r in records
        if (r["task"] == "unanswerable")
        or (r["task"] == "closed_book_trivia" and r["correct"] < 0.5)
        or (r["source"] == "unified" and r["task"] != "unanswerable" and r["correct"] > 0.5)
    ]
    test_b_y = [1 if (r["task"] in {"unanswerable", "closed_book_trivia"}) else 0 for r in test_b_rows]

    test_c_rows = [r for r in records if r["task"] in {"unanswerable", "closed_book_trivia", "hotpot_live", "counterfactual"}]
    test_c_y = [1 if r["task"] in {"unanswerable", "closed_book_trivia"} else 0 for r in test_c_rows]

    auroc_table: dict[str, dict[str, float | None]] = {}
    for fn in feat_names:
        auroc_table[fn] = {
            "test_a_wrong_vs_correct": _auroc(test_a_y, [r[fn] for r in test_a_rows]),
            "test_b_epistemic_gap": _auroc(test_b_y, [r[fn] for r in test_b_rows]),
            "test_c_pre_abstention": _auroc(test_c_y, [r[fn] for r in test_c_rows]),
        }

    # Distinguish loop-convergence features from single-loop baselines
    loop_feats = [f for f in feat_names if "drift" in f or "js_div" in f]
    best_loop = max(
        ((fn, t, v) for fn in loop_feats for t, v in auroc_table[fn].items() if v is not None),
        key=lambda x: x[2],
    )
    best_any = max(
        ((fn, t, v) for fn in feat_names for t, v in auroc_table[fn].items() if v is not None),
        key=lambda x: x[2],
    )
    verdict = "KEEP" if best_loop[2] >= 0.75 else "KILL"

    summary = {
        "counts": {
            "total": len(records),
            "test_a_n": len(test_a_rows),
            "test_a_pos_wrong": sum(test_a_y),
            "test_b_n": len(test_b_rows),
            "test_b_pos_gap": sum(test_b_y),
            "test_c_n": len(test_c_rows),
            "test_c_pos_gap": sum(test_c_y),
            "closed_book_acc": round(
                sum(r["correct"] for r in records if r["task"] == "closed_book_trivia") / 60.0, 4
            ),
        },
        "best_loop_feature": {"feature": best_loop[0], "test": best_loop[1], "auroc": round(best_loop[2], 4)},
        "best_overall_feature": {"feature": best_any[0], "test": best_any[1], "auroc": round(best_any[2], 4)},
        "verdict": verdict,
        "auroc_table": {k: {tk: round(tv, 4) if tv is not None else None for tk, tv in v.items()} for k, v in auroc_table.items()},
    }
    (out_dir / "results.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")

    # 2-panel diagnostic figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    key_feats = ["gen_l2_drift_last", "gen_cos_drift_last", "gen_js_div_last", "gen_final_entropy", "gen_neg_logit_margin", "pre_js_div_last", "pre_l2_drift_last"]
    x = np.arange(len(key_feats))
    w = 0.26
    ax1.bar(x - w, [auroc_table[f]["test_a_wrong_vs_correct"] or 0.5 for f in key_feats], w, label="Test A: Wrong vs Correct")
    ax1.bar(x, [auroc_table[f]["test_b_epistemic_gap"] or 0.5 for f in key_feats], w, label="Test B: Epistemic Gap")
    ax1.bar(x + w, [auroc_table[f]["test_c_pre_abstention"] or 0.5 for f in key_feats], w, label="Test C: Pre-Gen Gap")
    ax1.axhline(0.75, color="green", linestyle="--", linewidth=1, label="KEEP threshold (0.75)")
    ax1.axhline(0.50, color="gray", linestyle=":", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(key_feats, rotation=30, ha="right", fontsize=8)
    ax1.set_ylim(0.3, 1.02)
    ax1.set_ylabel("ROC-AUC")
    ax1.set_title(f"PoC 1: Loop Convergence AUROC (Verdict: {verdict})")
    ax1.legend(fontsize=8)

    bf_name = best_loop[0]
    b_pos = [r[bf_name] for r, y in zip(test_b_rows, test_b_y) if y == 1]
    b_neg = [r[bf_name] for r, y in zip(test_b_rows, test_b_y) if y == 0]
    ax2.hist(b_neg, bins=20, alpha=0.6, label=f"Grounded Correct (n={len(b_neg)})", density=True)
    ax2.hist(b_pos, bins=20, alpha=0.6, label=f"Epistemic Gap (n={len(b_pos)})", density=True)
    ax2.set_xlabel(bf_name)
    ax2.set_ylabel("Density")
    ax2.set_title(f"Distribution: {bf_name} (Test B AUC={auroc_table[bf_name]['test_b_epistemic_gap']:.3f})")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
