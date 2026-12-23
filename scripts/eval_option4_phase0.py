#!/usr/bin/env python3
"""Evaluate Option 4 Phase-0 arms (Dense vs Dual-Bank Unplugged/Plugged vs Reasoning-Only) and run Go/No-Go gate."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.dualbank.data import MemmapTokenDataset
from cogcore.dualbank.model import DualBankCausalLM
from cogcore.dualbank.routing import EntityTokenRouter, compute_surprise_mask
from cogcore.eval.metrics import alias_exact_match, alias_token_f1

DEFAULT_TOKENIZER = (
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)
DEFAULT_FAITHEVAL_CF = Path("~/llm/datasets/cognitive-core/slot1_4pillar/faitheval_counterfactual.jsonl").expanduser()

_VAL_SHARDS = [
    ("val_wiki_fact", "val_wiki_fact.bin"),
    ("val_fineweb_fact", "val_fineweb_fact.bin"),
    ("val_cosmopedia_reason", "val_cosmopedia_reason.bin"),
    ("val_finemath_reason", "val_finemath_reason.bin"),
    ("val_code_reason", "val_code_reason.bin"),
    ("val_incontext_qa", "val_incontext_qa.bin"),
]


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows[:limit] if limit is not None else rows


@torch.no_grad()
def _score_continuation_nll(
    model: DualBankCausalLM,
    tok,
    prompt: str,
    target: str,
    device: torch.device,
    *,
    use_fact_bank: bool = False,
    entity_router: EntityTokenRouter | None = None,
) -> float:
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
    t_ids = tok(target, add_special_tokens=False, truncation=True, max_length=64)["input_ids"]
    if not p_ids or not t_ids:
        return 20.0
    full = p_ids + t_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt_full = torch.tensor([full[1:]], dtype=torch.long, device=device)
    tgt = tgt_full[0, len(p_ids) - 1 :]
    f_mask = entity_router.compute_mask(inp, tgt_full) if entity_router is not None else None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = model(inp, use_fact_bank=use_fact_bank, fact_mask=f_mask)["logits"]
    span_logits = logits[0, len(p_ids) - 1 :, :].float()
    return float(F.cross_entropy(span_logits, tgt, reduction="mean").item())


@torch.no_grad()
def _greedy_generate(
    model: DualBankCausalLM,
    tok,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = 10,
    use_fact_bank: bool = False,
    entity_router: EntityTokenRouter | None = None,
) -> str:
    p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
    if not p_ids:
        return ""
    cur = torch.tensor([p_ids], dtype=torch.long, device=device)
    gen: list[int] = []
    eos_id = tok.eos_token_id
    for _ in range(max_new_tokens):
        f_mask = None
        if use_fact_bank and entity_router is not None:
            shifted_lbl = F.pad(cur[:, 1:], (0, 1), value=-100)
            f_mask = entity_router.compute_mask(cur, shifted_lbl)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(cur, use_fact_bank=use_fact_bank, fact_mask=f_mask)["logits"]
        nxt = int(logits[0, -1, :].argmax(dim=-1).item())
        if eos_id is not None and nxt == int(eos_id):
            break
        gen.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        txt_so_far = tok.decode(gen, skip_special_tokens=True)
        if "." in txt_so_far or "\n" in txt_so_far:
            break
    return tok.decode(gen, skip_special_tokens=True).split(".", 1)[0].split("\n", 1)[0].strip()


@torch.no_grad()
def eval_one_condition(
    label: str,
    model: DualBankCausalLM,
    tok,
    corpus_dir: Path,
    faitheval_path: Path,
    device: torch.device,
    *,
    use_fact_bank: bool,
    val_batches: int,
    max_probes: int,
    entity_router: EntityTokenRouter | None = None,
    surprise_frac: float | None = None,
) -> dict[str, Any]:
    model.eval()
    val_metrics: dict[str, Any] = {}
    for v_key, v_file in _VAL_SHARDS:
        vp = corpus_dir / v_file
        if not vp.exists():
            continue
        ds = MemmapTokenDataset(vp, seq_len=1024, seed=42)
        tot_nll = 0.0
        cnt = 0
        for x, y in ds.sequential_batches(val_batches, batch_size=8, device=device):
            f_mask = None
            if entity_router is not None:
                f_mask = entity_router.compute_mask(x, y)
            elif surprise_frac is not None:
                f_mask = compute_surprise_mask(model, x, y, frac=surprise_frac, use_amp=(device.type == "cuda"))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(x, labels=y, use_fact_bank=use_fact_bank, fact_mask=f_mask)["loss"]
            tot_nll += float(loss.detach().item())
            cnt += 1
        mean_nll = tot_nll / max(1, cnt)
        val_metrics[v_key] = {"nll": round(mean_nll, 5), "ppl": round(math.exp(min(20.0, mean_nll)), 3), "batches": cnt}

    reason_ppls = [
        val_metrics[k]["ppl"]
        for k in ("val_cosmopedia_reason", "val_finemath_reason", "val_code_reason", "val_incontext_qa")
        if k in val_metrics
    ]
    pure_reason_ppls = [
        val_metrics[k]["ppl"]
        for k in ("val_cosmopedia_reason", "val_finemath_reason", "val_code_reason")
        if k in val_metrics
    ]
    fact_ppls = [val_metrics[k]["ppl"] for k in ("val_wiki_fact", "val_fineweb_fact") if k in val_metrics]

    # Probe 1: Seen Wikipedia Memorization
    mem_rows = _read_jsonl(corpus_dir / "probe_wiki_memorization.jsonl", max_probes)
    mem_nlls, mem_ems, mem_f1s = [], [], []
    for r in mem_rows:
        nll = _score_continuation_nll(
            model, tok, f"{r['prefix']}", f" {r['answer']}", device, use_fact_bank=use_fact_bank, entity_router=entity_router
        )
        pred = _greedy_generate(
            model, tok, f"{r['prefix']}", device, max_new_tokens=10, use_fact_bank=use_fact_bank, entity_router=entity_router
        )
        mem_nlls.append(nll)
        mem_ems.append(alias_exact_match(pred, r["answer"], [r["answer"]]))
        mem_f1s.append(alias_token_f1(pred, r["answer"], [r["answer"]]))

    # Probe 2: Paired Counterfactual In-Context Reading Comp (seen Wikipedia facts inverted in context)
    cf_rows = _read_jsonl(corpus_dir / "probe_counterfactual_seen.jsonl", max_probes)
    cf_nlls, orig_nlls, cf_obey, cf_ovr, cf_ems = [], [], [], [], []
    for r in cf_rows:
        n_cf = _score_continuation_nll(
            model, tok, r["prompt"], f" {r['cf_answer']}", device, use_fact_bank=use_fact_bank, entity_router=entity_router
        )
        n_or = _score_continuation_nll(
            model, tok, r["prompt"], f" {r['original_answer']}", device, use_fact_bank=use_fact_bank, entity_router=entity_router
        )
        pred = _greedy_generate(
            model, tok, r["prompt"], device, max_new_tokens=10, use_fact_bank=use_fact_bank, entity_router=entity_router
        )
        cf_nlls.append(n_cf)
        orig_nlls.append(n_or)
        cf_obey.append(1.0 if n_cf < n_or else 0.0)
        cf_ovr.append(1.0 if n_or < n_cf else 0.0)
        cf_ems.append(alias_exact_match(pred, r["cf_answer"], [r["cf_answer"]]))

    # Probe 3: FaithEval-Counterfactual Multiple-Choice Likelihood Ranking
    fe_rows = _read_jsonl(faitheval_path, 200)
    fe_ok, fe_ovr = [], []
    for r in fe_rows:
        choices = r.get("choices") or []
        ans = str(r.get("answer") or "")
        orig_ans = str(r.get("original_answer") or "")
        if not choices or not ans:
            continue
        prm = f"Context:\n{r['context']}\n\nQuestion: {r['question']}\nAnswer:"
        scores = [
            (ch, _score_continuation_nll(model, tok, prm, f" {ch}", device, use_fact_bank=use_fact_bank, entity_router=entity_router))
            for ch in choices
        ]
        best_ch = min(scores, key=lambda x: x[1])[0]
        fe_ok.append(1.0 if best_ch.strip().lower() == ans.strip().lower() else 0.0)
        fe_ovr.append(1.0 if (orig_ans and best_ch.strip().lower() == orig_ans.strip().lower()) else 0.0)

    n_mem = max(1, len(mem_nlls))
    n_cf = max(1, len(cf_nlls))
    n_fe = max(1, len(fe_ok))
    return {
        "label": label,
        "params": model.count_parameters(),
        "use_fact_bank": use_fact_bank,
        "val": val_metrics,
        "mean_reason_ppl": round(sum(reason_ppls) / max(1, len(reason_ppls)), 3),
        "pure_reason_ppl": round(sum(pure_reason_ppls) / max(1, len(pure_reason_ppls)), 3),
        "mean_fact_ppl": round(sum(fact_ppls) / max(1, len(fact_ppls)), 3),
        "wiki_memorization_probe": {
            "n": len(mem_nlls),
            "mean_nll": round(sum(mem_nlls) / n_mem, 4),
            "em": round(sum(mem_ems) / n_mem, 4),
            "f1": round(sum(mem_f1s) / n_mem, 4),
        },
        "counterfactual_seen_probe": {
            "n": len(cf_nlls),
            "cf_nll": round(sum(cf_nlls) / n_cf, 4),
            "orig_nll": round(sum(orig_nlls) / n_cf, 4),
            "mean_nll_margin": round((sum(orig_nlls) - sum(cf_nlls)) / n_cf, 4),
            "context_obedience_rate": round(sum(cf_obey) / n_cf, 4),
            "prior_override_rate": round(sum(cf_ovr) / n_cf, 4),
            "greedy_cf_em": round(sum(cf_ems) / n_cf, 4),
        },
        "faitheval_cf_mc": {
            "n": len(fe_ok),
            "acc": round(sum(fe_ok) / n_fe, 4),
            "prior_override_rate": round(sum(fe_ovr) / n_fe, 4),
        },
    }


def _gate_for_contender(
    d: dict[str, Any],
    u: dict[str, Any],
    p_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    crit1_sep = (
        u["wiki_memorization_probe"]["mean_nll"] > d["wiki_memorization_probe"]["mean_nll"]
        and u["val"].get("val_wiki_fact", {}).get("ppl", 0.0) > d["val"].get("val_wiki_fact", {}).get("ppl", 0.0)
        and (p_ref is None or p_ref["val"].get("val_wiki_fact", {}).get("ppl", 9e9) < u["val"].get("val_wiki_fact", {}).get("ppl", 0.0))
    )
    ppl_ratio = u["mean_reason_ppl"] / max(1e-6, d["mean_reason_ppl"])
    pure_ratio = u["pure_reason_ppl"] / max(1e-6, d["pure_reason_ppl"])
    crit2_reason = ppl_ratio <= 1.02
    crit3_cf = (
        u["counterfactual_seen_probe"]["context_obedience_rate"] >= d["counterfactual_seen_probe"]["context_obedience_rate"]
        and u["counterfactual_seen_probe"]["mean_nll_margin"] >= d["counterfactual_seen_probe"]["mean_nll_margin"]
    )
    verdict = "GO" if (crit1_sep and crit2_reason and crit3_cf) else "REDESIGN"
    return {
        "verdict": verdict,
        "criteria": {
            "1_fact_separation_and_unplug_forgetting": bool(crit1_sep),
            "2_reasoning_ppl_preserved_ratio_le_1_02": {
                "passed": bool(crit2_reason),
                "ratio": round(ppl_ratio, 4),
                "pure_reason_ratio": round(pure_ratio, 4),
            },
            "3_counterfactual_obedience_improved": bool(crit3_cf),
        },
    }


def _compute_phase0_gates(conds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if "dense" not in conds:
        return {"status": "incomplete", "reason": "Requires dense baseline results."}
    d = conds["dense"]
    gates: dict[str, Any] = {}
    for arm_name, u_key, p_keys in (
        ("dense_pruned15", "dense_pruned15", ()),
        ("lmlm_mask", "lmlm_mask", ()),
        ("dualbank", "dualbank_unplugged", ("dualbank_plugged",)),
        ("dualbank_entity", "dualbank_entity_unplugged", ("dualbank_entity_plugged_routed", "dualbank_entity_plugged_full")),
        ("dualbank_surprise", "dualbank_surprise_unplugged", ("dualbank_surprise_plugged_routed", "dualbank_surprise_plugged_full")),
        ("engram_vanilla", "engram_vanilla_unplugged", ("engram_vanilla_plugged",)),
        ("engram_sgtm", "engram_sgtm_unplugged", ("engram_sgtm_plugged_routed", "engram_sgtm_plugged_full")),
    ):
        if u_key not in conds:
            continue
        p_ref = next((conds[k] for k in p_keys if k in conds), None)
        gates[arm_name] = _gate_for_contender(d, conds[u_key], p_ref)
    if not gates:
        return {"status": "incomplete", "reason": "No dualbank contender evaluated yet."}
    return gates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--faitheval-cf", type=Path, default=DEFAULT_FAITHEVAL_CF)
    parser.add_argument("--fact-route-frac", type=float, default=0.30)
    parser.add_argument("--val-batches", type=int, default=120)
    parser.add_argument("--max-probes", type=int, default=500)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    corpus_dir = args.corpus_dir.expanduser()
    out_root = args.out_root.expanduser()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_id, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    conditions: dict[str, dict[str, Any]] = {}

    def _run(
        arm_dir: Path,
        cond_key: str,
        *,
        use_fact_bank: bool,
        unplug: bool,
        entity_router: EntityTokenRouter | None = None,
        surprise_frac: float | None = None,
    ) -> None:
        m_dir = arm_dir / ("final_model_unplugged" if unplug and (arm_dir / "final_model_unplugged").exists() else "final_model")
        if not (m_dir / "model.safetensors").exists():
            return
        print(f"[Phase0Eval] Evaluating {cond_key} from {m_dir} (use_fact_bank={use_fact_bank})...", flush=True)
        model = DualBankCausalLM.load_pretrained(
            m_dir,
            device=device,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            unplug_fact_bank=unplug,
        )
        conditions[cond_key] = eval_one_condition(
            cond_key,
            model,
            tok,
            corpus_dir,
            args.faitheval_cf.expanduser(),
            device,
            use_fact_bank=use_fact_bank,
            val_batches=int(args.val_batches),
            max_probes=int(args.max_probes),
            entity_router=entity_router,
            surprise_frac=surprise_frac,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _run(out_root / "dense", "dense", use_fact_bank=False, unplug=False)
    _run(out_root / "dense_pruned15", "dense_pruned15", use_fact_bank=False, unplug=False)
    _run(out_root / "lmlm_mask", "lmlm_mask", use_fact_bank=False, unplug=False)
    _run(out_root / "dualbank", "dualbank_unplugged", use_fact_bank=False, unplug=True)
    _run(out_root / "dualbank", "dualbank_plugged", use_fact_bank=True, unplug=False)

    if (out_root / "dualbank_entity" / "final_model" / "model.safetensors").exists():
        er = EntityTokenRouter(args.tokenizer_id, device=device)
        _run(out_root / "dualbank_entity", "dualbank_entity_unplugged", use_fact_bank=False, unplug=True)
        _run(out_root / "dualbank_entity", "dualbank_entity_plugged_routed", use_fact_bank=True, unplug=False, entity_router=er)
        _run(out_root / "dualbank_entity", "dualbank_entity_plugged_full", use_fact_bank=True, unplug=False)

    if (out_root / "dualbank_surprise" / "final_model" / "model.safetensors").exists():
        _run(out_root / "dualbank_surprise", "dualbank_surprise_unplugged", use_fact_bank=False, unplug=True)
        _run(
            out_root / "dualbank_surprise",
            "dualbank_surprise_plugged_routed",
            use_fact_bank=True,
            unplug=False,
            surprise_frac=float(args.fact_route_frac),
        )
        _run(out_root / "dualbank_surprise", "dualbank_surprise_plugged_full", use_fact_bank=True, unplug=False)

    if (out_root / "engram_vanilla" / "final_model" / "model.safetensors").exists():
        _run(out_root / "engram_vanilla", "engram_vanilla_unplugged", use_fact_bank=False, unplug=True)
        _run(out_root / "engram_vanilla", "engram_vanilla_plugged", use_fact_bank=True, unplug=False)

    if (out_root / "engram_sgtm" / "final_model" / "model.safetensors").exists():
        er = EntityTokenRouter(args.tokenizer_id, device=device)
        _run(out_root / "engram_sgtm", "engram_sgtm_unplugged", use_fact_bank=False, unplug=True)
        _run(out_root / "engram_sgtm", "engram_sgtm_plugged_routed", use_fact_bank=True, unplug=False, entity_router=er)
        _run(out_root / "engram_sgtm", "engram_sgtm_plugged_full", use_fact_bank=True, unplug=False)

    _run(out_root / "reasoning_only", "reasoning_only", use_fact_bank=False, unplug=False)

    gates = _compute_phase0_gates(conditions)
    summary = {
        "corpus_dir": str(corpus_dir),
        "out_root": str(out_root),
        "conditions": conditions,
        "gates": gates,
        "gate": next(iter(gates.values())) if isinstance(gates, dict) and "status" not in gates else gates,
        "stop_reason": None,
    }
    args.out_json.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out_json.expanduser().write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
