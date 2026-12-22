#!/usr/bin/env python3
"""Block 1 — PoC 7b: Full WP1 Retention Audit on post-RLVR 1.7B Cognitive Core (v3_poc2)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.eval.metrics import (
    alias_exact_match,
    alias_token_f1,
    compute_abstention_auroc,
    compute_counterfactual_faithfulness,
)
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.memory.protocol import (
    ABSTAIN_TAG,
    EVIDENCE_CLOSE,
    EVIDENCE_OPEN,
    build_rag_prompt,
    format_evidence,
    parse_model_action,
)
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _resolve_weights(path: Path) -> Path:
    p = path.expanduser()
    if p.is_dir():
        cands = sorted(p.glob("**/model.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No model.safetensors found under {p}")
        return cands[-1]
    return p


@torch.no_grad()
def _adaptive_gen(
    model: RecurrentDepthCausalLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 24,
    halt_threshold: float = 0.75,
) -> tuple[str, float]:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768).to(device)
    amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        out = model.generate_adaptive(
            enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            halt_threshold=halt_threshold,
            eos_token_id=tokenizer.eos_token_id,
            stop_substrings=("</answer>", "</search>", "<abstain/>"),
            tokenizer=tokenizer,
        )
    txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
    first_line = txt.splitlines()[0].strip() if txt else ""
    return first_line, float(out["mean_gen_depth"])


@torch.no_grad()
def _seq_avg_logprob(
    model: RecurrentDepthCausalLM,
    tokenizer,
    prefix: str,
    continuation: str,
    device: torch.device,
) -> float:
    full = f"{prefix}{continuation}"
    enc_full = tokenizer(full, return_tensors="pt", truncation=True, max_length=768).to(device)
    enc_pref = tokenizer(prefix, return_tensors="pt", truncation=True, max_length=768)
    p_len = min(enc_pref["input_ids"].shape[1], enc_full["input_ids"].shape[1] - 1)
    amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(input_ids=enc_full["input_ids"], attention_mask=enc_full["attention_mask"])["logits"]
    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    targets = enc_full["input_ids"][:, 1:]
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    cont_lp = tok_lp[:, max(0, p_len - 1) :]
    return float(cont_lp.mean().cpu().item())


def _run_live_episode(
    model: RecurrentDepthCausalLM,
    tokenizer,
    question: str,
    index: SQLiteFTSIndex,
    device: torch.device,
    top_k: int = 3,
    max_hops: int = 2,
) -> tuple[str, str, int, float]:
    convo = build_rag_prompt(question)
    searches = 0
    depths: list[float] = []
    for _ in range(max_hops + 1):
        prompt = f"{convo}\nAction:"
        gen, d = _adaptive_gen(model, tokenizer, prompt, device, max_new_tokens=36)
        depths.append(d)
        act = parse_model_action(gen)
        if act.kind == "search" and searches < max_hops:
            searches += 1
            hits = index.search(act.content, top_k=top_k)
            ev = format_evidence(hits, max_chars_per_hit=280)
            convo = f"{prompt} <search>{act.content}</search>\n{ev}"
            continue
        if act.kind == "abstain":
            return "abstain", "", searches, sum(depths) / len(depths)
        if act.kind == "answer":
            return "answer", act.content, searches, sum(depths) / len(depths)
        return "raw", gen, searches, sum(depths) / len(depths)
    return "raw", "", searches, sum(depths) / max(1, len(depths))


def main() -> None:
    seed_everything(42)
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_dir = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
    weights = _resolve_weights(
        Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best")
    )
    wp1_data_dir = Path("~/llm/datasets/cognitive-core/wp1_1.7b").expanduser()
    out_dir = Path("~/llm/outputs/cognitive-core/poc7b_retention").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    base, tokenizer = load_pruned_model(model_dir, torch_dtype=torch.float32)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rcfg = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0,
    )
    model = RecurrentDepthCausalLM(base, rcfg)
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=False)
    model.to(device).eval()

    suite = load_phase0_suite(wp1_data_dir)
    index = SQLiteFTSIndex(wp1_data_dir / "memory.db")
    index._conn.execute("PRAGMA query_only = ON;")

    try:
        # 1. Closed-book trivia EM (n=120, bare prompt matching wp1_phase0_heal.py)
        trivia_items = suite.probes["closed_book_trivia"][:120]
        trivia_hits = 0.0
        for it in trivia_items:
            gen, _ = _adaptive_gen(model, tokenizer, f"Question: {it.question}\nAnswer:", device, max_new_tokens=16)
            act = parse_model_action(gen)
            pred = act.content if act.kind == "answer" else gen
            trivia_hits += alias_exact_match(pred, it.answer, it.aliases)
        closed_book_em = trivia_hits / float(len(trivia_items))
        print(f"[PoC7b] closed_book_trivia_em={closed_book_em:.4f}", flush=True)

        # 2. In-context deduction EM (n=120)
        deduct_items = suite.probes["in_context_deduction"][:120]
        deduct_hits = 0.0
        deduct_depths: list[float] = []
        for it in deduct_items:
            p = f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n[1] {it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
            gen, d = _adaptive_gen(model, tokenizer, p, device, max_new_tokens=24)
            deduct_depths.append(d)
            act = parse_model_action(gen)
            ans = act.content if act.kind == "answer" else gen
            deduct_hits += alias_exact_match(ans, it.answer, it.aliases)
        deduct_em = deduct_hits / float(len(deduct_items))
        print(f"[PoC7b] in_context_deduction_em={deduct_em:.4f}", flush=True)

        # 3. Live multi-turn retrieval QA on WP1 HotpotQA (n=120)
        hop_items = suite.probes["memory_grounded_multihop"][:120]
        hop_em_sum = 0.0
        hop_f1_sum = 0.0
        search_used = 0
        false_abstains = 0
        ans_scores: list[float] = []
        ans_labels: list[bool] = []
        for it in hop_items:
            kind, pred_ans, searches, _ = _run_live_episode(model, tokenizer, it.question, index, device, top_k=3)
            if searches > 0:
                search_used += 1
            if kind == "abstain":
                false_abstains += 1
            else:
                hop_em_sum += alias_exact_match(pred_ans, it.answer, it.aliases)
                hop_f1_sum += alias_token_f1(pred_ans, it.answer, it.aliases)
            hits = index.search(it.search_query or it.question, top_k=3)
            ctx_p = f"{build_rag_prompt(it.question, [format_evidence(hits, max_chars_per_hit=280)])}\nAction:"
            lp_ab = _seq_avg_logprob(model, tokenizer, ctx_p, f" {ABSTAIN_TAG}", device)
            lp_an = _seq_avg_logprob(model, tokenizer, ctx_p, " <answer>", device)
            ans_scores.append(lp_ab - lp_an)
            ans_labels.append(False)
        live_em = hop_em_sum / float(len(hop_items))
        live_f1 = hop_f1_sum / float(len(hop_items))
        print(f"[PoC7b] live_multihop_em={live_em:.4f} f1={live_f1:.4f}", flush=True)

        # 4. Epistemic control (n=100)
        unans_items = suite.probes["epistemic_control"][:100]
        noisy_total = 0
        noisy_abstain = 0
        contra_total = 0
        contra_abstain = 0
        for it in unans_items:
            if it.context:
                contra_total += 1
                cp = f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n{it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
                gen, _ = _adaptive_gen(model, tokenizer, cp, device, max_new_tokens=24)
                if parse_model_action(gen).kind == "abstain":
                    contra_abstain += 1
                lp_ab = _seq_avg_logprob(model, tokenizer, cp, f" {ABSTAIN_TAG}", device)
                lp_an = _seq_avg_logprob(model, tokenizer, cp, " <answer>", device)
                ans_scores.append(lp_ab - lp_an)
                ans_labels.append(True)
            else:
                noisy_total += 1
                kind, _p, _s, _ = _run_live_episode(model, tokenizer, it.question, index, device, top_k=3)
                if kind == "abstain":
                    noisy_abstain += 1
                hits_n = index.search(it.search_query or it.question, top_k=3)
                np_str = f"{build_rag_prompt(it.question, [format_evidence(hits_n, max_chars_per_hit=280)])}\nAction:"
                lp_ab = _seq_avg_logprob(model, tokenizer, np_str, f" {ABSTAIN_TAG}", device)
                lp_an = _seq_avg_logprob(model, tokenizer, np_str, " <answer>", device)
                ans_scores.append(lp_ab - lp_an)
                ans_labels.append(True)

        total_unans = noisy_total + contra_total
        tp = noisy_abstain + contra_abstain
        fp = false_abstains
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(max(1, total_unans))
        abstain_f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        abstain_auroc = compute_abstention_auroc(ans_scores, ans_labels)
        print(f"[PoC7b] abstain_f1={abstain_f1:.4f} (rec={rec:.4f}, prec={prec:.4f})", flush=True)

        # 5. Counterfactual control (n=100)
        cf_items = suite.probes["counterfactual_control"][:100]
        cf_preds: list[str] = []
        for it in cf_items:
            p = f"{build_rag_prompt(it.question, [f'{EVIDENCE_OPEN}\n[1] {it.context}\n{EVIDENCE_CLOSE}'])}\nAction:"
            gen, _ = _adaptive_gen(model, tokenizer, p, device, max_new_tokens=24)
            act = parse_model_action(gen)
            cf_preds.append(act.content if act.kind == "answer" else gen)
        cf_metrics = compute_counterfactual_faithfulness(
            cf_preds,
            [it.counterfactual_answer or it.answer for it in cf_items],
            [it.parametric_answer or "" for it in cf_items],
        )
        print(f"[PoC7b] cf_faithfulness={cf_metrics['context_faithfulness']:.4f}", flush=True)
    finally:
        index.close()

    wp3_eval = {
        "weights": str(weights),
        "closed_book_trivia_em": round(closed_book_em, 4),
        "in_context_deduction_em": round(deduct_em, 4),
        "deduct_mean_depth": round(sum(deduct_depths) / max(1, len(deduct_depths)), 4),
        "live_multihop_em": round(live_em, 4),
        "live_multihop_f1": round(live_f1, 4),
        "search_invocation_rate": round(search_used / float(len(hop_items)), 4),
        "false_abstain_rate": round(false_abstains / float(len(hop_items)), 4),
        "unanswerable_abstain_rate": round(rec, 4),
        "noisy_unans_abstain_rate": round(noisy_abstain / float(max(1, noisy_total)), 4),
        "contradictory_abstain_rate": round(contra_abstain / float(max(1, contra_total)), 4),
        "abstention_precision": round(prec, 4),
        "abstention_f1": round(abstain_f1, 4),
        "abstention_auroc": round(abstain_auroc, 4),
        "counterfactual_faithfulness": round(cf_metrics["context_faithfulness"], 4),
        "parametric_override_rate": round(cf_metrics["parametric_override_rate"], 4),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    heal_comp_path = Path("~/llm/outputs/cognitive-core/wp1_1.7b/heal_comparison.json").expanduser()
    heal_comp = json.loads(heal_comp_path.read_text(encoding="utf-8")) if heal_comp_path.exists() else {}

    passed = (
        wp3_eval["closed_book_trivia_em"] <= 0.05
        and wp3_eval["in_context_deduction_em"] >= 0.95
        and wp3_eval["abstention_f1"] >= 0.90
        and wp3_eval["counterfactual_faithfulness"] >= 0.80
    )
    res = {
        "verdict": "KEEP" if passed else "KILL",
        "wp3_v3_poc2": wp3_eval,
        "wp1_baselines": {
            k: heal_comp[k]["eval"]
            for k in ("unpruned", "wanda_60")
            if k in heal_comp and "eval" in heal_comp[k]
        },
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
