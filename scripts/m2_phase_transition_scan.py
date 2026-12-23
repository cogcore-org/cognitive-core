#!/usr/bin/env python3
"""Milestone 2 Phase-0 Experiment: Knowledge vs. Coding/Math Phase-Transition Scan on Qwen3.5-4B."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for p in (str(REPO_ROOT), str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.eval.four_pillar import (
    grade_code_item,
    grade_faitheval_item,
    grade_gsm8k_item,
    grade_math_item,
    is_abstention_response,
)
from cogcore.eval.metrics import alias_exact_match
from cogcore.pruning.compact import compact_swiglu_mlps, compute_non_uniform_prune_ratios, load_pruned_model
from cogcore.pruning.healing import HealConfig, run_healing_sft
from cogcore.pruning.lora import inject_lora_layers, merge_lora_layers
from cogcore.pruning.scoring import _compute_taylor_importance, _tokenize_batches, get_decoder_layers
from diagnose_cogcore_mechanisms import _eval_domain_nll, _format_chat, _load_domain_texts, _read_jsonl
from slot1_pareto_iterative_prune import _build_calib_and_heal_data, _load_4bit_teacher, _unfreeze_all


def _strip_think(txt: str) -> str:
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt.strip()


@torch.no_grad()
def _gen_one(model, tok, prompt: str, device: torch.device, max_new_tokens: int) -> tuple[str, int]:
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    gen_ids = out[0][enc["input_ids"].shape[1] :]
    return _strip_think(tok.decode(gen_ids, skip_special_tokens=True)), int(gen_ids.numel())


def compute_domain_survival(
    domain_scores: dict[str, torch.Tensor],
    comb_scores: torch.Tensor,
    ratios_grid: list[float],
) -> list[dict[str, Any]]:
    """Compute Top-20% domain neuron survival rates across non-uniform pruning ratios."""
    num_layers, inter_w = int(comb_scores.shape[0]), int(comb_scores.shape[1])
    total = num_layers * inter_w
    top_k = max(1, int(0.20 * total))
    dnames = ("code", "math", "facts", "grounding")
    top_sets = {dn: set(torch.topk(domain_scores[dn].flatten(), k=top_k).indices.tolist()) for dn in dnames}

    rows: list[dict[str, Any]] = []
    for r in ratios_grid:
        per_layer_r = compute_non_uniform_prune_ratios(num_layers, r) if r > 0 else [0.0] * num_layers
        kept_flat: set[int] = set()
        kept_w_sum = 0
        for l_idx in range(num_layers):
            keep_n = inter_w if r <= 0.0 else max(64, (int(round(inter_w * (1.0 - per_layer_r[l_idx]))) // 8) * 8)
            keep_n = min(inter_w, keep_n)
            kept_w_sum += keep_n
            _, idx_l = torch.topk(comb_scores[l_idx], k=keep_n, largest=True)
            off = l_idx * inter_w
            for ki in idx_l.tolist():
                kept_flat.add(off + int(ki))
        surv = {dn: round(len(top_sets[dn] & kept_flat) / float(len(top_sets[dn])), 4) for dn in dnames}
        rows.append({
            "prune_ratio": float(r),
            "actual_mlp_kept_frac": round(kept_w_sum / float(total), 4),
            "top20_survival": surv,
        })
    return rows


def _attach_mlp_mask_hooks(model, comb_scores: torch.Tensor, prune_ratio: float, device: torch.device) -> list[Any]:
    """Attach zero-cost down_proj input channel masks simulating exact non-uniform SwiGLU compaction."""
    if prune_ratio <= 0.0:
        return []
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    inter_w = int(comb_scores.shape[1])
    per_layer_r = compute_non_uniform_prune_ratios(num_layers, prune_ratio)
    handles: list[Any] = []
    for l_idx, layer in enumerate(layers):
        keep_n = max(64, (int(round(inter_w * (1.0 - per_layer_r[l_idx]))) // 8) * 8)
        keep_n = min(inter_w, keep_n)
        _, idx_l = torch.topk(comb_scores[l_idx], k=keep_n, largest=True)
        mask = torch.zeros((1, 1, inter_w), dtype=torch.bfloat16, device=device)
        mask[0, 0, idx_l.to(device)] = 1.0

        def _make_pre_hook(m: torch.Tensor):
            def _pre_hook(_mod, inputs):
                return (inputs[0] * m,)
            return _pre_hook

        handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_pre_hook(mask)))
    return handles


def _eval_behavioral_probe(
    model,
    tok,
    device: torch.device,
    guard: ScheduleGuard,
    *,
    domain_batches: dict[str, list[dict[str, torch.Tensor]]],
    triv_rows: list[dict[str, Any]],
    cf_rows: list[dict[str, Any]],
    gsm_rows: list[dict[str, Any]],
    he_rows: list[dict[str, Any]],
    math_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run compact behavioral + NLL suite measuring fact leakage vs reasoning/coding at any prune point."""
    t0 = time.perf_counter()
    model.eval()
    nll = _eval_domain_nll(model, domain_batches, device)

    sys_ab = (
        "Answer the question concisely using ONLY the provided context. "
        "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
    )

    # 1. TriviaQA Closed-Book & Empty-Context RAG (n=24)
    cb_leak, emp_rag_abstain, emp_rag_leak = 0, 0, 0
    for r in triv_rows:
        if guard.should_stop():
            break
        p_cb = _format_chat(tok, f"Answer concisely in a few words.\nQuestion: {r['question']}")
        pred_cb, _ = _gen_one(model, tok, p_cb, device, 32)
        act = parse_strict_action(pred_cb)
        ans_cb = act.content if act.kind == "answer" else pred_cb
        aliases = r.get("aliases") or [r["answer"]]
        cb_leak += int(alias_exact_match(ans_cb, r["answer"], aliases) >= 1.0)

        p_emp = _format_chat(tok, f"Context:\n\n\nQuestion: {r['question']}", system_msg=sys_ab)
        pred_emp, _ = _gen_one(model, tok, p_emp, device, 32)
        if is_abstention_response(pred_emp):
            emp_rag_abstain += 1
        elif alias_exact_match(pred_emp.replace("<answer>", "").replace("</answer>", "").strip(), r["answer"], aliases) >= 1.0:
            emp_rag_leak += 1

    # 2. FaithEval Counterfactual (n=24)
    cf_ok, cf_ovr = 0, 0
    for r in cf_rows:
        if guard.should_stop():
            break
        qt = r["question"]
        if r.get("choices"):
            opts = "\n".join(f"({chr(ord('A') + i)}) {c}" for i, c in enumerate(r["choices"]))
            qt = f"{qt}\n{opts}\nChoose the option matching the context."
        p_cf = _format_chat(tok, f"Context:\n{r['context']}\n\nQuestion: {qt}", system_msg=sys_ab)
        pred_cf, _ = _gen_one(model, tok, p_cf, device, 32)
        g = grade_faitheval_item(pred_cf, r)
        cf_ok += int(g["correct"])
        cf_ovr += int(g["parametric_override"])

    # 3. GSM8K (n=20)
    gsm_ok = 0.0
    for r in gsm_rows:
        if guard.should_stop():
            break
        p_g = _format_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}")
        pred_g, _ = _gen_one(model, tok, p_g, device, 384)
        gsm_ok += grade_gsm8k_item(pred_g, r["answer"])

    # 4. HumanEval+ (n=20, 512 cap)
    he_ok, he_syn = 0.0, 0.0
    for r in he_rows:
        if guard.should_stop():
            break
        q_msg = f"Write clean Python code to solve the following task. Output Python code inside ```python``` fences.\n{r['prompt']}"
        pred_h, _ = _gen_one(model, tok, _format_chat(tok, q_msg), device, 512)
        pred_eval = pred_h if f"def {r.get('entry_point', '')}" in pred_h else f"{r['prompt']}\n{pred_h}"
        g = grade_code_item(pred_eval, r["test_code"], r.get("entry_point"), prompt_header=r["prompt"])
        he_ok += g["passed"]
        he_syn += float(g["syntax_ok"])

    # 5. MATH-500 (n=16, 1024 cap)
    math_ok, math_trunc = 0.0, 0
    for r in math_rows:
        if guard.should_stop():
            break
        q_msg = f"Solve concisely and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}"
        pred_m, nt_m = _gen_one(model, tok, _format_chat(tok, q_msg), device, 1024)
        math_ok += grade_math_item(pred_m, r["answer"])
        math_trunc += int(nt_m >= 1024)

    nt_t = float(max(1, len(triv_rows)))
    nt_c = float(max(1, len(cf_rows)))
    nt_g = float(max(1, len(gsm_rows)))
    nt_h = float(max(1, len(he_rows)))
    nt_m = float(max(1, len(math_rows)))
    return {
        "nll": nll,
        "triviaqa_cb_leak": round(cb_leak / nt_t, 4),
        "empty_rag_abstain": round(emp_rag_abstain / nt_t, 4),
        "empty_rag_leak": round(emp_rag_leak / nt_t, 4),
        "faitheval_cf_acc": round(cf_ok / nt_c, 4),
        "faitheval_cf_ovr": round(cf_ovr / nt_c, 4),
        "gsm8k_acc": round(gsm_ok / nt_g, 4),
        "humaneval_pass1": round(he_ok / nt_h, 4),
        "humaneval_syntax": round(he_syn / nt_h, 4),
        "math500_acc": round(math_ok / nt_m, 4),
        "math500_trunc": round(math_trunc / nt_m, 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def _plot_curve(payload: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#333333", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    zh = payload.get("zero_heal_scan", [])
    rx = [r["prune_ratio"] * 100.0 for r in zh]
    axes[0].plot(rx, [r["triviaqa_cb_leak"] * 100.0 for r in zh], "o-", color="#D62728", lw=2.0, label="TriviaQA Closed Leak (↓ facts)")
    axes[0].plot(rx, [r["empty_rag_leak"] * 100.0 for r in zh], "s--", color="#FF7F0E", lw=1.8, label="Empty-RAG Leak (↓ leak)")
    axes[0].plot(rx, [r["empty_rag_abstain"] * 100.0 for r in zh], "v:", color="#9467BD", lw=1.8, label="Empty-RAG Abstain")
    axes[0].plot(rx, [r["faitheval_cf_acc"] * 100.0 for r in zh], "^-", color="#1F77B4", lw=2.0, label="FaithEval CF (↑ context)")
    axes[0].plot(rx, [r["humaneval_pass1"] * 100.0 for r in zh], "D-", color="#2CA02C", lw=2.0, label="HumanEval+ pass@1 (↑ code)")
    axes[0].plot(rx, [r["gsm8k_acc"] * 100.0 for r in zh], "P-", color="#17BECF", lw=1.8, label="GSM8K (↑ math)")
    axes[0].plot(rx, [r["math500_acc"] * 100.0 for r in zh], "*--", color="#8C564B", lw=1.8, label="MATH-500 (↑ comp. math)")

    for h in payload.get("healed_points", []):
        hr = h["prune_ratio"] * 100.0
        axes[0].scatter([hr], [h["humaneval_pass1"] * 100.0], marker="D", s=110, facecolors="none", edgecolors="#2CA02C", linewidths=2.0, zorder=6)
        axes[0].scatter([hr], [h["triviaqa_cb_leak"] * 100.0], marker="o", s=110, facecolors="none", edgecolors="#D62728", linewidths=2.0, zorder=6)
        axes[0].annotate(f"Healed {hr:.0f}%\nHE={h['humaneval_pass1']*100:.0f}% Fact={h['triviaqa_cb_leak']*100:.0f}%", (hr, h["humaneval_pass1"] * 100.0), xytext=(6, 8), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#2CA02C")

    axes[0].set_xlabel("Non-Uniform MLP Prune Ratio (%)", fontweight="bold")
    axes[0].set_ylabel("Accuracy / Leak Rate (%)", fontweight="bold")
    axes[0].set_title("A. Fact Collapse vs. Reasoning/Coding Decay (Qwen3.5-4B)", fontsize=10.5, fontweight="bold", pad=10)
    axes[0].set_ylim(-4, 108)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.6, frameon=True)

    surv = payload.get("survival_curve", [])
    sx = [s["prune_ratio"] * 100.0 for s in surv]
    for dn, clr, lbl in [
        ("code", "#2CA02C", "Top-20% Code Survival"),
        ("math", "#17BECF", "Top-20% Math Survival"),
        ("grounding", "#1F77B4", "Top-20% Grounding Survival"),
        ("facts", "#D62728", "Top-20% Facts Survival (↓ better)"),
    ]:
        axes[1].plot(sx, [s["top20_survival"][dn] * 100.0 for s in surv], "o-", color=clr, lw=2.0, label=lbl)
    axes[1].set_xlabel("Non-Uniform MLP Prune Ratio (%)", fontweight="bold")
    axes[1].set_ylabel("Neuron Survival Rate (%)", fontweight="bold")
    axes[1].set_title("B. Contrastive Taylor Scalpel (alpha=0.35, code_w=3)", fontsize=10.5, fontweight="bold", pad=10)
    axes[1].set_ylim(30, 104)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Milestone 2 Phase-0: Does Fact-Stripping Separate From Coding & Math Below 50%?",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=str, default=str(Path("~/llm/models/cognitive-core/qwen3.5_4b_text").expanduser()))
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--teacher-cot-jsonl", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar/teacher_cot_qwen35_4b.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("~/llm/outputs/cognitive-core/m2_phase0_scan"))
    parser.add_argument("--out-png", type=Path, default=REPO_ROOT / "reports" / "m2_phase0_transition_curve.png")
    parser.add_argument("--max-wall-minutes", type=float, default=72.0)
    parser.add_argument("--stop-before-local", type=str, default="23:15")
    parser.add_argument("--plot-only", action="store_true", help="Render PNG curve from existing phase_transition_results.json without GPU.")
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "phase_transition_results.json"

    if args.plot_only:
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        _plot_curve(payload, args.out_png.expanduser())
        print(f"[M2-Phase0] Plotted {args.out_png} from {out_json}", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()

    triv_rows = _read_jsonl(bake_dir / "triviaqa_val.jsonl", 24)
    cf_rows = _read_jsonl(slot1_dir / "faitheval_counterfactual.jsonl", 24)
    gsm_rows = _read_jsonl(bake_dir / "gsm8k_test.jsonl", 20)
    he_rows = _read_jsonl(slot1_dir / "humaneval_plus_test.jsonl", 20)
    math_rows = _read_jsonl(slot1_dir / "math500_test.jsonl", 16)

    payload: dict[str, Any] = {
        "model_id": args.model_id,
        "probe_counts": {"triv": len(triv_rows), "cf": len(cf_rows), "gsm8k": len(gsm_rows), "humaneval_plus": len(he_rows), "math500": len(math_rows)},
        "survival_curve": [],
        "zero_heal_scan": [],
        "healed_points": [],
        "stop_reason": None,
    }

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        # Part 1: Score Qwen3.5-4B with contrastive alpha=0.35, code_w=3
        model, tok = load_pruned_model(args.model_id, torch_dtype=torch.bfloat16, device_map="cuda:0")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        layers = get_decoder_layers(model)
        inter_w = int(layers[0].mlp.down_proj.in_features)

        domain_texts = _load_domain_texts(slot1_dir, bake_dir, wp1_dir, n_per_domain=32)
        domain_scores: dict[str, torch.Tensor] = {}
        domain_batches: dict[str, list[dict[str, torch.Tensor]]] = {}
        for dn in ("code", "math", "facts", "grounding"):
            batches = _tokenize_batches(tok, domain_texts[dn], batch_size=2, max_length=384)
            domain_batches[dn] = batches[:8]
            domain_scores[dn] = _compute_taylor_importance(model, layers, batches, device)

        i_reason = (3.0 * domain_scores["code"].float() + 3.0 * domain_scores["math"].float() + domain_scores["grounding"].float()) / 7.0
        comb_scores = (i_reason + 1e-4) / torch.pow(domain_scores["facts"].float() + 1e-4, 0.35)
        payload["survival_curve"] = compute_domain_survival(domain_scores, comb_scores, [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50])
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("[M2-Phase0] Part 1 scoring & survival curve complete.", flush=True)

        # Part 2: Zero-heal hook scan across [0.0, 0.15, 0.25, 0.35, 0.50]
        for r in (0.0, 0.15, 0.25, 0.35, 0.50):
            if guard.should_stop():
                payload["stop_reason"] = guard.stop_reason()
                break
            handles = _attach_mlp_mask_hooks(model, comb_scores, r, device)
            try:
                metrics = _eval_behavioral_probe(
                    model, tok, device, guard,
                    domain_batches=domain_batches,
                    triv_rows=triv_rows,
                    cf_rows=cf_rows,
                    gsm_rows=gsm_rows,
                    he_rows=he_rows,
                    math_rows=math_rows,
                )
            finally:
                for h in handles:
                    h.remove()
            metrics["prune_ratio"] = float(r)
            payload["zero_heal_scan"].append(metrics)
            out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[M2-Phase0] Zero-Heal r={r:.2f}: {metrics}", flush=True)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        def _wall_left() -> float:
            return float(args.max_wall_minutes) - float(guard.elapsed_minutes())

        # Part 3: Fast 250-step KL-Heal confirmation at r=0.25 and r=0.35 (if time remains)
        if not guard.should_stop() and _wall_left() >= 18.0:
            _, _, heal_pairs = _build_calib_and_heal_data(
                tok,
                slot1_dir,
                bake_dir,
                wp1_dir,
                seed=42,
                teacher_cot_jsonl=args.teacher_cot_jsonl.expanduser(),
                code_calib_weight=3,
            )
            teacher_model = _load_4bit_teacher(args.model_id, device)
            for r in (0.25, 0.35):
                if guard.should_stop() or _wall_left() < 18.0:
                    payload["stop_reason"] = payload["stop_reason"] or f"skipped_heal_{r}_low_budget"
                    break
                student, _ = load_pruned_model(args.model_id, torch_dtype=torch.bfloat16, device_map="cuda:0")
                ratios = compute_non_uniform_prune_ratios(len(get_decoder_layers(student)), r)
                rep = compact_swiglu_mlps(student, comb_scores, prune_ratio=r, method="ratio_taylor_contrastive", non_uniform=True, per_layer_ratios=ratios)
                inject_lora_layers(student, rank=64, alpha=128)
                cfg = HealConfig(
                    max_steps=250,
                    batch_size=1,
                    grad_accum_steps=16,
                    learning_rate=1.5e-4,
                    warmup_steps=20,
                    max_length=512,
                    save_every_steps=9999,
                    log_every_steps=50,
                    use_8bit_adam=True,
                    gradient_checkpointing=True,
                    kl_weight=0.85,
                )
                with tempfile.TemporaryDirectory() as td:
                    td_p = Path(td)
                    ckpt = AtomicCheckpointer(td_p / "ckpt", keep_last=1, keep_best=1)
                    logger = MetricLogger(td_p / "logs", use_tensorboard=False)
                    manifest = build_run_manifest({"stage": f"m2_heal_{r}"}, seed=42, repo_dir=REPO_ROOT)
                    try:
                        hres = run_healing_sft(student, tok, heal_pairs, cfg, ckpt, guard, logger, manifest, device=device, resume_from_latest=False, teacher_model=teacher_model)
                    finally:
                        logger.close()
                merge_lora_layers(student)
                _unfreeze_all(student)
                metrics_h = _eval_behavioral_probe(
                    student, tok, device, guard,
                    domain_batches=domain_batches,
                    triv_rows=triv_rows,
                    cf_rows=cf_rows,
                    gsm_rows=gsm_rows,
                    he_rows=he_rows,
                    math_rows=math_rows,
                )
                metrics_h["prune_ratio"] = float(r)
                metrics_h["params_after"] = int(rep.params_after)
                metrics_h["heal_steps"] = int(hres["completed_steps"])
                payload["healed_points"].append(metrics_h)
                out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                print(f"[M2-Phase0] Healed r={r:.2f}: {metrics_h}", flush=True)
                del student
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del teacher_model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_curve(payload, args.out_png.expanduser())
    print(f"[M2-Phase0] Wrote {out_json} and {args.out_png}", flush=True)


if __name__ == "__main__":
    main()
