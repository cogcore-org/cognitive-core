#!/usr/bin/env python3
"""Release benchmarks for Cognitive Core: cross-family NF4 VRAM/throughput & zero-reload KB swap."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cogcore.envs.protocol_strict import format_safe_evidence
from cogcore.memory.hybrid_index import HybridKnowledgeIndex
from cogcore.pruning.compact import load_pruned_model

_BENCH_PROMPTS = [
    "Explain briefly why an external memory index reduces factual hallucination in smaller language models.",
    "Solve step-by-step: If a train travels at 72 km/h for 2.5 hours, how many kilometers does it cover?",
    "Write a Python function is_palindrome(s: str) -> bool that ignores case and non-alphanumerics.",
    "Summarize the trade-off between precision and recall in binary classification.",
]

_SYS_GROUNDED = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or unanswerable, reply exactly: Insufficient evidence to answer."
)


def _format_chat(tok, user_msg: str, system_msg: str | None = None) -> str:
    messages: list[dict[str, str]] = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({"role": "user", "content": user_msg})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{system_msg}\n\n{user_msg}\nAnswer:" if system_msg else f"{user_msg}\nAnswer:"


def _read_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
            if len(rows) >= limit:
                break
    return rows


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def run_cross_family_nf4(args, device: torch.device) -> dict[str, Any]:
    """Benchmark BF16 vs 4-bit NF4 VRAM & greedy decode throughput across Qwen3.5 and SmolLM3 families."""
    models_root = Path("~/llm/models/cognitive-core").expanduser()
    out_s2 = Path("~/llm/outputs/cognitive-core/slot2_qwen3.5_9b").expanduser()
    out_s9 = Path("~/llm/outputs/cognitive-core/slot9_p5").expanduser()
    out_s10 = Path("~/llm/outputs/cognitive-core/slot10_smollm3").expanduser()
    smollm_snap = Path(
        "~/llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM3-3B/snapshots/a07cc9a04f16550a088caea529712d1d335b0ac1"
    ).expanduser()

    targets: list[tuple[str, str, Path]] = [
        ("Qwen3.5", "Parent Qwen/Qwen3.5-9B", models_root / "qwen3.5_9b_text"),
        ("Qwen3.5", "Parent Qwen/Qwen3.5-4B", models_root / "qwen3.5_4b_text"),
        ("Qwen3.5", "CogCore-6.5B p3 Soup", out_s2 / "p3_mlp50_direct_s2_soup/final_model"),
        ("Qwen3.5", "CogCore-6.5B p5 Direct-S2", out_s9 / "p5_direct_s2/final_model"),
        ("SmolLM3", "Base SmolLM3-3B", smollm_snap),
        ("SmolLM3", "CogCore-1.86B S2", out_s10 / "cogcore_1.86b_s2/final_model"),
    ]

    if getattr(args, "extra_target", None):
        if getattr(args, "only_extra_targets", False):
            targets = []
        for spec in args.extra_target:
            parts = [p.strip() for p in str(spec).split("|", 2)]
            if len(parts) != 3:
                raise ValueError(f"--extra-target must be 'Family|Label|Path', got {spec!r}")
            targets.append((parts[0], parts[1], Path(parts[2]).expanduser()))

    entries: list[dict[str, Any]] = []
    for family, label, mpath in targets:
        if not mpath.exists():
            entries.append({"family": family, "model": label, "model_dir": str(mpath), "status": "missing"})
            continue

        # Record true logical parameter count once from config/report
        logical_params: int | None = None
        rep_p = mpath / "pruning_report.json"
        if rep_p.exists():
            logical_params = json.loads(rep_p.read_text(encoding="utf-8")).get("params_after")

        for qmode in ("bf16", "nf4"):
            entry: dict[str, Any] = {
                "family": family,
                "model": label,
                "dtype_mode": qmode,
                "model_dir": str(mpath),
            }
            model = None
            try:
                _clear_cuda(device)
                t_load0 = time.perf_counter()
                model, tok = load_pruned_model(
                    mpath,
                    torch_dtype=torch.bfloat16,
                    device_map=("cuda:0" if device.type == "cuda" else None),
                    load_in_4bit=(qmode == "nf4"),
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                model.eval()

                if qmode == "bf16" and logical_params is None:
                    logical_params = sum(p.numel() for p in model.parameters())
                entry["logical_params"] = int(logical_params) if logical_params is not None else sum(p.numel() for p in model.parameters())
                load_vram = round(torch.cuda.memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

                tot_tok, tot_s = 0, 0.0
                with torch.inference_mode():
                    for idx_p, prm in enumerate(_BENCH_PROMPTS):
                        enc = tok(_format_chat(tok, prm), return_tensors="pt").to(device)
                        t0 = time.perf_counter()
                        out = model.generate(
                            **enc,
                            max_new_tokens=64,
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        nt = int(out.shape[1] - enc["input_ids"].shape[1])
                        if idx_p > 0:
                            tot_tok += nt
                            tot_s += dt
                peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
                entry.update({
                    "status": "ok",
                    "load_ms": load_ms,
                    "load_vram_gb": load_vram,
                    "peak_vram_gb": peak_vram,
                    "tok_per_sec": round(tot_tok / max(1e-6, tot_s), 1),
                })
            except Exception as exc:
                entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                if model is not None:
                    del model
                _clear_cuda(device)
            entries.append(entry)

    return {"mode": "cross_family_nf4", "results": entries, "stop_reason": None}


def run_swap_bench(args, device: torch.device) -> dict[str, Any]:
    """Load ONE model once and hot-swap across 4 external domain SQLite KBs with 0.0 ms model reload."""
    if not args.model_id:
        raise ValueError("--model-id is required for --mode swap_bench")
    mpath = Path(args.model_id).expanduser()
    data_dir = Path(args.data_dir).expanduser()

    _clear_cuda(device)
    t_load0 = time.perf_counter()
    model, tok = load_pruned_model(
        mpath,
        torch_dtype=torch.bfloat16,
        device_map=("cuda:0" if device.type == "cuda" else None),
        load_in_4bit=bool(args.load_in_4bit),
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    model_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval()

    logical_params: int | None = None
    rep_p = mpath / "pruning_report.json"
    if rep_p.exists():
        logical_params = json.loads(rep_p.read_text(encoding="utf-8")).get("params_after")
    if logical_params is None:
        logical_params = sum(p.numel() for p in model.parameters())
    model_load_vram_gb = round(torch.cuda.memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    domains = [
        ("legal", "legal_contract_memory.db", "legal_qa.jsonl"),
        ("medical", "medical_pubmed_memory.db", "medical_pubmedqa.jsonl"),
        ("finance", "finance_10k_memory.db", "finance_bench.jsonl"),
        ("science", "general_knowledge_memory.db", "arc_challenge_test.jsonl"),
    ]

    q_lim = max(1, int(args.queries_per_domain))
    domain_results: list[dict[str, Any]] = []
    # Load retrieval dense encoder on CPU when running NF4 tight VRAM, or CUDA when headroom is large
    idx_dev = "cuda:0" if (device.type == "cuda" and model_load_vram_gb < 14.0) else "cpu"

    for dom_name, db_fn, jsonl_fn in domains:
        db_p = data_dir / db_fn
        q_p = data_dir / jsonl_fn
        if not db_p.exists() or not q_p.exists():
            domain_results.append({"domain": dom_name, "status": "missing"})
            continue

        rows = _read_jsonl(q_p, q_lim)
        t_sw0 = time.perf_counter()
        idx = HybridKnowledgeIndex(db_p, device=idx_dev, rerank_when_no_vectors=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        index_swap_ms = round((time.perf_counter() - t_sw0) * 1000.0, 2)

        ret_ms_list: list[float] = []
        gen_ms_list: list[float] = []
        gen_tok_list: list[int] = []
        non_empty_hits = 0
        samples: list[dict[str, Any]] = []

        try:
            with torch.inference_mode():
                for row in rows:
                    q_txt = str(row.get("question") or "")
                    t_r0 = time.perf_counter()
                    hits = idx.search(q_txt, top_k=3)
                    if hits:
                        non_empty_hits += 1
                    ret_ms = (time.perf_counter() - t_r0) * 1000.0
                    ret_ms_list.append(ret_ms)

                    ev = format_safe_evidence(hits, max_chars_per_hit=420) if hits else "[No evidence retrieved]"
                    if dom_name == "science" and row.get("choices_text"):
                        labels = row.get("choices_label") or ["A", "B", "C", "D"]
                        opts = "\n".join(f"({labels[i]}) {c}" for i, c in enumerate(row["choices_text"]))
                        u_msg = f"Context:\n{ev}\n\nQuestion: {q_txt}\n{opts}\nReply with ONLY the option letter."
                    else:
                        u_msg = f"Context:\n{ev}\n\nQuestion: {q_txt}"

                    prompt = _format_chat(tok, u_msg, system_msg=_SYS_GROUNDED)
                    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
                    t_g0 = time.perf_counter()
                    out = model.generate(
                        **enc,
                        max_new_tokens=int(args.max_new_tokens),
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    nt = int(out.shape[1] - enc["input_ids"].shape[1])
                    resp = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    gen_ms_list.append(gen_ms)
                    gen_tok_list.append(nt)
                    if len(samples) < 2:
                        samples.append({"question": q_txt[:140], "n_hits": len(hits), "pred": resp[:140]})
        finally:
            idx.close()

        tot_gen_s = sum(gen_ms_list) / 1000.0
        tot_toks = sum(gen_tok_list)
        domain_results.append({
            "domain": dom_name,
            "db_name": db_fn,
            "n_queries": len(rows),
            "model_reload_ms": 0.0,
            "index_swap_ms": index_swap_ms,
            "non_empty_hit_rate": round(non_empty_hits / max(1, len(rows)), 4),
            "retrieval_ms_mean": round(sum(ret_ms_list) / max(1, len(ret_ms_list)), 2),
            "generation_ms_mean": round(sum(gen_ms_list) / max(1, len(gen_ms_list)), 1),
            "mean_gen_tokens": round(tot_toks / max(1, len(gen_tok_list)), 1),
            "tok_per_sec": round(tot_toks / max(1e-6, tot_gen_s), 1),
            "samples": samples,
        })

    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    del model
    _clear_cuda(device)

    valid = [d for d in domain_results if d.get("n_queries")]
    return {
        "mode": "swap_bench",
        "label": args.label or mpath.name,
        "model_id": str(mpath),
        "load_in_4bit": bool(args.load_in_4bit),
        "logical_params": int(logical_params),
        "model_load_ms": model_load_ms,
        "model_load_vram_gb": model_load_vram_gb,
        "peak_vram_gb": peak_vram_gb,
        "mean_index_swap_ms": round(sum(d["index_swap_ms"] for d in valid) / max(1, len(valid)), 2),
        "model_reload_ms": 0.0,
        "domains": domain_results,
        "stop_reason": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["cross_family_nf4", "swap_bench"], required=True)
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--extra-target",
        action="append",
        default=[],
        help="Optional additional target in 'Family|Label|Path' format for cross_family_nf4.",
    )
    parser.add_argument(
        "--only-extra-targets",
        action="store_true",
        help="Benchmark only --extra-target entries instead of built-in defaults.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--queries-per-domain", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "cross_family_nf4":
        res = run_cross_family_nf4(args, device)
    else:
        res = run_swap_bench(args, device)

    out_p = args.out_json.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[ReleaseBench] Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
