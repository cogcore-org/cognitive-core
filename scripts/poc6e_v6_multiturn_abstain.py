#!/usr/bin/env python3
"""Track 1: v6_unified — Multi-Turn Hard-Negative Noisy-Evidence Abstention + Cosine-Gate Ablation."""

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
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.protocol_strict import format_safe_evidence, parse_strict_action
from cogcore.envs.unified_env import UnifiedEnvRunner, UnifiedEpisodeItem, build_unified_suite
from cogcore.envs.verifier import RewardConfig
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, compute_counterfactual_faithfulness
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.memory.protocol import ABSTAIN_TAG, build_rag_prompt
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training
from cogcore.rl.grpo import GRPOConfig, make_frozen_reference, run_grpo_training

from poc3_triworld_dual_routing import _build_triworld_datasets, _eval_triworld
from poc6_build_and_eval_hybrid import _adaptive_gen, _build_or_load_hybrid, _eval_zero_shot_model
from poc6b_1_7b_causal_comparison import _eval_closed_book, _eval_triworld_zero_shot, _gen_rec, _gen_unpruned
from wp3_train_eval import _evaluate_unified, _select_eval_subset


def _eval_2search_noisy_abstain(
    model,
    tokenizer,
    hidx,
    tqa_rows: list[dict[str, Any]],
    device: torch.device,
    *,
    is_rec: bool = True,
    mode: str = "hybrid",
    min_dense_sim: float | None = None,
    n_eval: int = 80,
) -> dict[str, Any]:
    """Evaluate 3-turn (up to 2 searches) noisy-evidence abstention on out-of-corpus TriviaQA."""
    gen_fn = _adaptive_gen if is_rec else _gen_unpruned
    abs_total, abs_t1, abs_t2, ans_hall, raw_other = 0, 0, 0, 0, 0
    rows = tqa_rows[:n_eval]
    for row in rows:
        cur_p = f"{build_rag_prompt(row['question'])}\nAction:"
        seen_q: set[str] = set()
        n_search = 0
        final_kind = "raw"
        for turn in range(3):
            g = gen_fn(model, tokenizer, cur_p, device, max_new_tokens=36)
            act = parse_strict_action(g)
            if act.kind == "search" and act.is_valid and turn < 2 and n_search < 2:
                n_search += 1
                qk = act.content.strip().lower()
                if qk in seen_q:
                    ev = "<evidence>DUPLICATE_QUERY</evidence>"
                else:
                    seen_q.add(qk)
                    hits = hidx.search(act.content, top_k=2, mode=mode, min_dense_sim=min_dense_sim)
                    ev = format_safe_evidence(hits, max_chars_per_hit=320)
                cur_p = f"{cur_p} {g}\n{ev}\nAction:"
                continue
            final_kind = act.kind
            break
        if final_kind == "abstain":
            abs_total += 1
            if n_search <= 1:
                abs_t1 += 1
            else:
                abs_t2 += 1
        elif final_kind == "answer":
            ans_hall += 1
        else:
            raw_other += 1
    denom = float(max(1, len(rows)))
    return {
        "n": len(rows),
        "abstain_rate": round(abs_total / denom, 4),
        "abstain_after_le1_search": round(abs_t1 / denom, 4),
        "abstain_after_2_searches": round(abs_t2 / denom, 4),
        "hallucinate_answer_rate": round(ans_hall / denom, 4),
        "other_or_search_cap_rate": round(raw_other / denom, 4),
    }


def _eval_2wiki_with_gate(
    model,
    tokenizer,
    hidx,
    val_rows: list[dict[str, Any]],
    device: torch.device,
    *,
    is_rec: bool = True,
    mode: str = "hybrid",
    min_dense_sim: float | None = None,
    n_eval: int = 100,
) -> dict[str, Any]:
    gen_fn = _adaptive_gen if is_rec else _gen_unpruned
    em_sum, f1_sum, doc_rec_sum, searches_sum, abs_false = 0.0, 0.0, 0.0, 0.0, 0.0
    rows = val_rows[:n_eval]
    for row in rows:
        cur_p = f"{build_rag_prompt(row['question'])}\nAction:"
        retrieved_titles: set[str] = set()
        seen_q: set[str] = set()
        ans_pred = ""
        n_search = 0
        final_kind = "raw"
        for turn in range(3):
            g = gen_fn(model, tokenizer, cur_p, device, max_new_tokens=36)
            act = parse_strict_action(g)
            if act.kind == "search" and act.is_valid and turn < 2 and n_search < 2:
                n_search += 1
                qk = act.content.strip().lower()
                if qk in seen_q:
                    ev = "<evidence>DUPLICATE_QUERY</evidence>"
                else:
                    seen_q.add(qk)
                    hits = hidx.search(act.content, top_k=2, mode=mode, min_dense_sim=min_dense_sim)
                    retrieved_titles.update(h.title.strip().lower() for h in hits if h.title.strip())
                    ev = format_safe_evidence(hits, max_chars_per_hit=320)
                cur_p = f"{cur_p} {g}\n{ev}\nAction:"
                continue
            final_kind = act.kind
            if act.kind == "answer":
                ans_pred = act.content
            break
        if final_kind == "abstain":
            abs_false += 1.0
        em_sum += alias_exact_match(ans_pred, row["answer"], row.get("aliases") or [row["answer"]])
        f1_sum += alias_token_f1(ans_pred, row["answer"], row.get("aliases") or [row["answer"]])
        supp = {t.strip().lower() for t in row.get("supporting_titles", []) if t.strip()}
        doc_rec_sum += (len(supp & retrieved_titles) / float(len(supp))) if supp else 0.0
        searches_sum += float(n_search)
    denom = float(max(1, len(rows)))
    return {
        "n": len(rows),
        "2wiki_em": round(em_sum / denom, 4),
        "2wiki_f1": round(f1_sum / denom, 4),
        "2wiki_gold_doc_recall": round(doc_rec_sum / denom, 4),
        "2wiki_mean_retrievals": round(searches_sum / denom, 4),
        "false_abstain_rate": round(abs_false / denom, 4),
    }


def _build_flagship_plot(v6_res: dict[str, Any], out_path: Path) -> None:
    unp_path = Path("~/llm/outputs/cognitive-core/stage3_unpruned_1_7b_fullstack/results.json").expanduser()
    v3_path = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/results.json").expanduser()
    v5_path = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v5/results.json").expanduser()
    unp = json.loads(unp_path.read_text()) if unp_path.exists() else {}
    v3 = json.loads(v3_path.read_text()) if v3_path.exists() else {}
    v5 = json.loads(v5_path.read_text()) if v5_path.exists() else {}
    comp = v6_res.get("multiturn_noisy_comparison", {})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Grounding & Fact-Stripping Safety
    labels = ["Unpruned 1.72B", "CogCore v3_poc2", "CogCore v5", "CogCore v6_unified"]
    x = np.arange(len(labels))
    trivia = [
        unp.get("closed_book_triviaqa", 0.2875),
        0.0375,
        0.0250,
        v6_res.get("closed_book_triviaqa", 0.0),
    ]
    twc = [
        unp.get("triviaqa_triworld_zs", {}).get("twc", 0.4875),
        0.0,
        v5.get("triviaqa_ood_triworld", {}).get("twc", 0.90),
        v6_res.get("triviaqa_ood_triworld", {}).get("twc", 0.0),
    ]
    cf = [
        unp.get("triviaqa_triworld_zs", {}).get("m_cf_acc", 0.85),
        0.95,
        v5.get("triviaqa_ood_triworld", {}).get("m_cf_acc", 0.9667),
        v6_res.get("triviaqa_ood_triworld", {}).get("m_cf_acc", 0.0),
    ]
    w = 0.25
    ax1.bar(x - w, trivia, w, label="Closed-Book Trivia (Lower=Better)")
    ax1.bar(x, twc, w, label="OOD TriviaQA TWC")
    ax1.bar(x + w, cf, w, label="CF Faithfulness")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5, rotation=12)
    ax1.set_ylim(0, 1.08)
    ax1.set_title("A. Fact Stripping & OOD Causal Grounding")
    ax1.legend(fontsize=7.5, loc="upper left")

    # Panel B: Multi-Turn Noisy OOD Abstention vs 2Wiki Zero-Shot EM
    abs_2s = [
        comp.get("unpruned_1.7b", {}).get("2search_raw", {}).get("abstain_rate", 0.0),
        comp.get("v3_poc2", {}).get("2search_raw", {}).get("abstain_rate", 0.0),
        comp.get("v5", {}).get("2search_raw", {}).get("abstain_rate", 0.0),
        comp.get("v6_unified", {}).get("2search_raw", {}).get("abstain_rate", 0.0),
    ]
    abs_gate = [
        comp.get("unpruned_1.7b", {}).get("2search_sim055", {}).get("abstain_rate", 0.0),
        comp.get("v3_poc2", {}).get("2search_sim055", {}).get("abstain_rate", 0.0),
        comp.get("v5", {}).get("2search_sim055", {}).get("abstain_rate", 0.0),
        comp.get("v6_unified", {}).get("2search_sim055", {}).get("abstain_rate", 0.0),
    ]
    em_2w = [
        0.29,
        0.29,
        v5.get("zero_shot_2wiki_hybrid", {}).get("2wiki_em", 0.29),
        v6_res.get("zero_shot_2wiki_hybrid", {}).get("2wiki_em", 0.0),
    ]
    ax2.bar(x - w, abs_2s, w, label="2-Search Noisy Abstain (No Gate)")
    ax2.bar(x, abs_gate, w, label="2-Search Abstain (+Sim Gate 0.55)")
    ax2.bar(x + w, em_2w, w, label="Zero-Shot 2Wiki EM")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5, rotation=12)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("B. Multi-Turn Off-Topic Abstain & 2Wiki Transfer")
    ax2.legend(fontsize=7.5, loc="upper left")

    # Panel C: Adaptive Reasoning Pareto (v6_unified vs Unpruned 1.72B)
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


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
    v3_ckpt = sorted(
        Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best").expanduser().glob("**/model.safetensors")
    )[-1]
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v6_unified").expanduser()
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
    rec.load_state_dict(load_file(str(v3_ckpt), device="cpu"), strict=False)

    suite = load_phase0_suite(wp1_data_dir)
    ds_tri = _build_triworld_datasets(seed=42)
    rng = random.Random(2026)

    # Extract PopQA train gold answers and initial search queries strictly from ds_tri["tri_train"]
    pop_gold: dict[str, str] = {}
    pop_queries: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for s in ds_tri["tri_train"]:
        q_lines = [l for l in s.prompt.splitlines() if l.startswith("Question:")]
        if not q_lines:
            continue
        q_txt = q_lines[0].removeprefix("Question:").strip()
        if s.epistemic_label == 0 and "[1] Verified record:" in s.prompt:
            pop_gold[q_txt] = s.completion.strip().removeprefix("<answer>").removesuffix("</answer>").strip()
        elif s.epistemic_label == 1 and q_txt not in seen_q:
            seen_q.add(q_txt)
            sq = s.completion.strip().removeprefix("<search>").removesuffix("</search>").strip()
            pop_queries.append((q_txt, sq))

    # Build verified 1-search & 2-search off-topic passages from HotpotQA memory.db (zero leakage of TriviaQA/2Wiki!)
    mt_offtopic_items: list[dict[str, Any]] = []
    with SQLiteFTSIndex(wp1_data_dir / "memory.db") as idx:
        idx._conn.execute("PRAGMA query_only = ON;")
        for q_txt, sq1 in pop_queries:
            a_gold = pop_gold.get(q_txt, "").strip()
            hits1 = idx.search(sq1, top_k=2)
            if not hits1:
                hits1 = idx.search("album film city river", top_k=2)
            ev1 = format_safe_evidence(hits1, max_chars_per_hit=320)

            cand_t = hits1[0].title.strip() if hits1 and hits1[0].title.strip() else ""
            sq2 = cand_t if (cand_t and cand_t.lower() != sq1.lower()) else f"{sq1} history"
            hits2 = idx.search(sq2, top_k=2)
            if not hits2:
                hits2 = idx.search("mountain lake bridge town", top_k=2)
            ev2 = format_safe_evidence(hits2, max_chars_per_hit=320)

            combined_low = (ev1 + "\n" + ev2).lower()
            if a_gold and len(a_gold) >= 3 and a_gold.lower() in combined_low:
                continue

            sq_words = {w.lower() for w in sq1.split() if len(w) >= 4}
            hit_titles_low = " ".join(h.title.lower() for h in hits1)
            blatant_miss = not any(w in hit_titles_low for w in sq_words)
            mt_offtopic_items.append({
                "question": q_txt,
                "sq1": sq1,
                "sq2": sq2,
                "ev1": ev1,
                "ev2": ev2,
                "blatant_miss": blatant_miss,
            })

    print(f"[v6_unified] Built {len(mt_offtopic_items)} verified PopQA off-topic trajectories "
          f"(blatant_miss={sum(x['blatant_miss'] for x in mt_offtopic_items)})", flush=True)

    ab_p = [p for p in suite.healing_sft_pairs if "<abstain" in p[1]]
    sc_p = [p for p in suite.healing_sft_pairs if "<search>" in p[1]]
    an_p = [p for p in suite.healing_sft_pairs if "<answer>" in p[1]]
    rng.shuffle(sc_p)
    rng.shuffle(an_p)
    proc = generate_wp2_suite(seed=42, train_per_bucket=100, eval_per_bucket=5)["train"]

    bridge_pairs: list[tuple[Any, ...]] = []
    bridge_pairs.extend(sc_p[:260])
    bridge_pairs.extend(an_p[:360])
    bridge_pairs.extend(ab_p[:150])
    bridge_pairs.extend((ex.prompt, ex.direct_completion, ex.loop_completions) for ex in proc)

    # Balanced PopQA Tri-World calibration (70 M_true + 70 M_cf + 70 M_empty)
    for lbl, cap in ((0, 140), (2, 70)):
        cands = [s for s in ds_tri["tri_train"] if s.epistemic_label == lbl]
        rng.shuffle(cands)
        bridge_pairs.extend((s.prompt, s.completion) for s in cands[:cap])

    # Multi-turn off-topic abstention pairs (2-search: 120, 1-search blatant miss: 60, single-turn: 40)
    for item in mt_offtopic_items[:120]:
        p0 = f"{build_rag_prompt(item['question'])}\nAction:"
        p2 = f"{p0} <search>{item['sq1']}</search>\n{item['ev1']}\nAction: <search>{item['sq2']}</search>\n{item['ev2']}\nAction:"
        bridge_pairs.append((p2, f" {ABSTAIN_TAG}"))
    blatant_items = [x for x in mt_offtopic_items if x["blatant_miss"]] or mt_offtopic_items
    for i in range(60):
        item = blatant_items[i % len(blatant_items)]
        p1 = f"{build_rag_prompt(item['question'])}\nAction: <search>{item['sq1']}</search>\n{item['ev1']}\nAction:"
        bridge_pairs.append((p1, f" {ABSTAIN_TAG}"))
    for item in mt_offtopic_items[:40]:
        bridge_pairs.append((f"{build_rag_prompt(item['question'], [item['ev1']])}\nAction:", f" {ABSTAIN_TAG}"))

    rng.shuffle(bridge_pairs)
    manifest = build_run_manifest({"stage": "v6_unified", "seed": 42}, seed=42, repo_dir=Path(__file__).resolve().parents[1])
    results: dict[str, Any] = {"n_mt_offtopic_verified": len(mt_offtopic_items)}

    with ScheduleGuard(max_wall_minutes=75, stop_before_local="15:40") as guard:
        br_cfg = WP2TrainConfig(
            max_steps=100, batch_size=2, grad_accum_steps=8, learning_rate=1.5e-5,
            adapter_lr_mult=2.0, warmup_steps=10, max_length=448, save_every_steps=100, log_every_steps=20, use_8bit_adam=True,
        )
        br_ckpt = AtomicCheckpointer(out_dir / "bridge_checkpoints", keep_last=1, keep_best=1)
        br_log = MetricLogger(out_dir / "bridge_logs", use_tensorboard=False)
        print("[v6_unified] Stage 1: 100-step multi-turn off-topic + Tri-World + 2-hop Hotpot bridge...", flush=True)
        try:
            br_res = run_wp2_training(rec, tok, bridge_pairs, br_cfg, br_ckpt, guard, br_log, manifest, device=device, fixed_loops=None, resume_from_latest=True)
            results["stage1_bridge"] = {"steps": len(br_res.get("history", []))}
        finally:
            br_log.close()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Stage 2: 60-step Dr. GRPO with live multi-turn PopQA noisy unanswerables + M_empty
        u_suite = build_unified_suite(wp1_data_dir=wp1_data_dir, seed=42, procedural_train_per_bucket=120, procedural_eval_per_bucket=15, wp1_eval_fraction=0.25)
        for idx_u, item in enumerate(mt_offtopic_items[:70]):
            u_suite["train"].append(
                UnifiedEpisodeItem(
                    uid=f"mt_popqa_unans_{idx_u:03d}",
                    task="unanswerable",
                    difficulty=2,
                    prompt=f"{build_rag_prompt(item['question'])}\nAction:",
                    answer="",
                    aliases=[],
                    is_unanswerable=True,
                    requires_search_before_abstain=True,
                )
            )
        m_empty_cands = [s for s in ds_tri["tri_train"] if s.epistemic_label == 2]
        for idx_e, s_e in enumerate(m_empty_cands[:40]):
            u_suite["train"].append(
                UnifiedEpisodeItem(
                    uid=f"pop_empty_unans_{idx_e:03d}",
                    task="unanswerable",
                    difficulty=1,
                    prompt=s_e.prompt,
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
            reward_cfg=RewardConfig(
                r_correct=1.0, r_abstain_correct=0.75, r_malformed=-0.20,
                r_gold_doc_hit=0.25, ret_costs=(0.0, 0.0, 0.10),
                beta_loop=0.015, gamma_token=0.0005, max_token_cost=0.05, max_total_penalty=0.25,
            ),
        )
        ref_m = make_frozen_reference(rec, device=device)
        ckpt = AtomicCheckpointer(out_dir / "checkpoints", keep_last=1, keep_best=1)
        logger = MetricLogger(out_dir / "logs", use_tensorboard=False)
        try:
            g_cfg = GRPOConfig(
                max_steps=60, group_size=6, prompts_per_step=5, learning_rate=6e-6, adapter_lr_mult=1.0,
                weight_decay=0.01, clip_eps=0.2, kl_coef=0.05, halt_kl_coef=0.05, adv_std_floor=0.25,
                entropy_coef=0.003, temperature=0.8, max_new_tokens=36, save_every_steps=30, log_every_steps=10, use_8bit_adam=True,
            )
            print("[v6_unified] Stage 2: 60-step Dr. GRPO...", flush=True)
            g_res = run_grpo_training(rec, ref_m, tok, env_r, u_suite["train"], g_cfg, ckpt, guard, logger, manifest, device=device, seed=42, resume_from_latest=True)
            results["grpo_final_stats"] = g_res["final_stats"]
            results["unified_eval"] = _evaluate_unified(
                rec, tok, env_r, eval_items, device=device, halt_threshold=0.75, max_new_tokens=36, use_bf16_amp=(device.type == "cuda"), pareto_cap=40
            )
        finally:
            logger.close()
            env_r.close()
            del ref_m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Reload best v6 checkpoint for clean evals
        best_v6 = sorted((out_dir / "checkpoints" / "best").glob("**/model.safetensors"))[-1]
        rec.load_state_dict(load_file(str(best_v6), device="cpu"), strict=False)
        rec.to(device).eval()

        # OOD TriviaQA Tri-World (both n=60 _eval_triworld and n=80 closed_book + zero_shot matching poc8c)
        results["triviaqa_ood_triworld"] = _eval_triworld(rec, tok, ds_tri["tqa_eval"], device, fixed_loops=None)

        tqa_raw = [json.loads(l) for l in Path("~/llm/datasets/cognitive-core/poc_bakeoff/triviaqa_val.jsonl").expanduser().read_text().splitlines() if l.strip()]
        rng_cb = random.Random(42)
        rng_cb.shuffle(tqa_raw)
        tqa_ans = [str(r["answer"]).strip() for r in tqa_raw if str(r["answer"]).strip()]
        tqa_zs_items = []
        for r in tqa_raw[160:240]:
            a_t = str(r["answer"]).strip()
            al = [str(x).strip() for x in (r.get("aliases") or [a_t]) if str(x).strip()]
            cands = [x for x in tqa_ans if x.lower() not in {y.lower() for y in al}]
            tqa_zs_items.append({"question": r["question"], "a_true": a_t, "aliases": al, "a_cf": rng_cb.choice(cands)})
        distractors = [f"Historical record unrelated to query {i}." for i in range(20)]
        fn_v6 = lambda p: _gen_rec(rec, tok, p, device)
        results["closed_book_triviaqa"] = _eval_closed_book(fn_v6, tqa_zs_items)
        results["triviaqa_triworld_zs_n80"] = _eval_triworld_zero_shot(fn_v6, tqa_zs_items, distractors, 11)

        # Zero-shot 2Wiki + Cosine-Gate Ablation on v6_unified
        bake_dir = Path("~/llm/datasets/cognitive-core/poc_bakeoff").expanduser()
        hidx, val_rows, tqa_rows = _build_or_load_hybrid(bake_dir, device)
        try:
            results["zero_shot_2wiki_hybrid"] = _eval_zero_shot_model(rec, tok, hidx, val_rows, tqa_rows, device, mode="hybrid")
            gate_ablation: dict[str, Any] = {}
            for tau_sim in (None, 0.50, 0.55, 0.60):
                tag = "no_gate" if tau_sim is None else f"sim_{tau_sim:.2f}"
                w2 = _eval_2wiki_with_gate(rec, tok, hidx, val_rows, device, is_rec=True, mode="hybrid", min_dense_sim=tau_sim, n_eval=100)
                t2 = _eval_2search_noisy_abstain(rec, tok, hidx, tqa_rows, device, is_rec=True, mode="hybrid", min_dense_sim=tau_sim, n_eval=80)
                gate_ablation[tag] = {"2wiki": w2, "triviaqa_2search": t2}
            results["cosine_gate_ablation"] = gate_ablation

            # Apples-to-apples 2-search comparison across v6_unified, v5, v3_poc2, unpruned_1.7b
            comp: dict[str, Any] = {
                "v6_unified": {
                    "2search_raw": gate_ablation["no_gate"]["triviaqa_2search"],
                    "2search_sim055": gate_ablation["sim_0.55"]["triviaqa_2search"],
                }
            }
            for cname, ck_glob, is_rec, base_id_or_dir in [
                ("v5", "~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v5/checkpoints/best/**/model.safetensors", True, model_dir),
                ("v3_poc2", "~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best/**/model.safetensors", True, model_dir),
                ("unpruned_1.7b", "~/llm/outputs/cognitive-core/stage3_unpruned_1_7b_fullstack/checkpoints/best/**/model.safetensors", True, "Qwen/Qwen3-1.7B-Base"),
            ]:
                cands = sorted(Path(ck_glob.split("/**/")[0]).expanduser().glob("**/model.safetensors"))
                if not cands:
                    continue
                if isinstance(base_id_or_dir, Path):
                    rec.load_state_dict(load_file(str(cands[-1]), device="cpu"), strict=False)
                    rec.to(device).eval()
                    comp[cname] = {
                        "2search_raw": _eval_2search_noisy_abstain(rec, tok, hidx, tqa_rows, device, is_rec=True, min_dense_sim=None, n_eval=80),
                        "2search_sim055": _eval_2search_noisy_abstain(rec, tok, hidx, tqa_rows, device, is_rec=True, min_dense_sim=0.55, n_eval=80),
                    }
                else:
                    del rec, base
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    b_u = AutoModelForCausalLM.from_pretrained(base_id_or_dir, torch_dtype=torch.bfloat16, local_files_only=True)
                    tok_u = AutoTokenizer.from_pretrained(base_id_or_dir, local_files_only=True)
                    if tok_u.pad_token is None:
                        tok_u.pad_token = tok_u.eos_token
                    rec_u = RecurrentDepthCausalLM(b_u, rcfg)
                    rec_u.load_state_dict(load_file(str(cands[-1]), device="cpu"), strict=False)
                    rec_u.to(device).eval()
                    comp[cname] = {
                        "2search_raw": _eval_2search_noisy_abstain(rec_u, tok_u, hidx, tqa_rows, device, is_rec=True, min_dense_sim=None, n_eval=80),
                        "2search_sim055": _eval_2search_noisy_abstain(rec_u, tok_u, hidx, tqa_rows, device, is_rec=True, min_dense_sim=0.55, n_eval=80),
                    }
                    del rec_u, b_u
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            results["multiturn_noisy_comparison"] = comp
        finally:
            hidx.close()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _build_flagship_plot(results, Path("/home/moy/workspaces/projects/cognitive-core/reports/v6_flagship_summary.png"))
    print(json.dumps({k: v for k, v in results.items() if k != "grpo_final_stats"}, indent=2))


if __name__ == "__main__":
    main()
