#!/usr/bin/env python3
"""Interactive CLI & Automated Zero-Reload Multi-Tenant Swap Demo for Cognitive Core."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.envs.protocol_strict import format_safe_evidence, parse_strict_action
from cogcore.memory.fts_index import SearchResult, SQLiteFTSIndex
from cogcore.memory.hybrid_index import HybridMemoryIndex
from cogcore.memory.protocol import EVIDENCE_CLOSE, EVIDENCE_OPEN, build_rag_prompt
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def format_demo_evidence(hits: list[SearchResult], max_chars_per_hit: int = 320) -> str:
    """Format retrieved passages into <evidence>, emitting NO_RELEVANT_PASSAGES when gated/empty."""
    if not hits:
        return f"{EVIDENCE_OPEN}NO_RELEVANT_PASSAGES{EVIDENCE_CLOSE}"
    return format_safe_evidence(hits, max_chars_per_hit=max_chars_per_hit)


def resolve_default_checkpoint() -> Path:
    """Prefer v6_unified best checkpoint, falling back to v5 or v3_poc2 if unavailable."""
    candidates = [
        Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v6_unified/checkpoints/best").expanduser(),
        Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v5/checkpoints/best").expanduser(),
        Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best").expanduser(),
    ]
    for ck_dir in candidates:
        files = sorted(ck_dir.glob("**/model.safetensors"))
        if files:
            return files[-1]
    raise FileNotFoundError("No Cognitive Core best checkpoint found under ~/llm/outputs/cognitive-core/.")


def build_two_tenant_indexes(
    index_a_db: Path,
    index_b_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Open Tenant A (HotpotQA FTS5) and Tenant B (2Wiki Hybrid BM25 + BGE-small) indexes."""
    idx_a = SQLiteFTSIndex(index_a_db, check_same_thread=False)
    idx_a._conn.execute("PRAGMA query_only = ON;")

    b_db = index_b_dir / "2wiki_memory.db"
    b_npy = index_b_dir / "2wiki_bge_small.npy"
    b_ids = index_b_dir / "2wiki_doc_ids.json"
    if b_npy.exists() and b_ids.exists():
        embs = np.load(b_npy)
        doc_ids = json.loads(b_ids.read_text(encoding="utf-8"))
        bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
        bge_mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True).to(device).eval()

        @torch.no_grad()
        def _q_enc(query: str) -> np.ndarray:
            enc = bge_tok(
                [f"Represent this sentence for searching relevant passages: {query}"],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            out = bge_mod(**enc)
            vec = torch.nn.functional.normalize(out.last_hidden_state[:, 0, :].float(), p=2, dim=-1)
            return vec[0].cpu().numpy().astype(np.float32)

        idx_b: Any = HybridMemoryIndex(b_db, embeddings=embs, doc_ids=doc_ids, query_encoder=_q_enc, rrf_k=60)
    else:
        idx_b = SQLiteFTSIndex(b_db, check_same_thread=False)
        idx_b._conn.execute("PRAGMA query_only = ON;")

    return {"tenant_a_hotpot": idx_a, "tenant_b_2wiki": idx_b}


def run_multiturn_query(
    model: RecurrentDepthCausalLM,
    tokenizer,
    question: str,
    searcher,
    device: torch.device,
    *,
    injected_evidence: list[str] | None = None,
    halt_threshold: float = 0.75,
    min_dense_sim: float | None = None,
    max_turns: int = 3,
    max_new_tokens: int = 36,
) -> dict[str, Any]:
    """Run one multi-turn query against the selected tenant memory index with zero model reload."""
    prompt = f"{build_rag_prompt(question, injected_evidence)}\nAction:"
    seen_q: set[str] = set()
    traces: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    final_action = {"kind": "raw", "content": "", "raw_text": ""}
    n_searches = 0

    for turn in range(max_turns):
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=640).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.generate_adaptive(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                halt_threshold=halt_threshold,
                eos_token_id=tokenizer.eos_token_id,
                stop_substrings=("</answer>", "</search>", "<abstain/>"),
                tokenizer=tokenizer,
            )
        gen_txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
        first_line = gen_txt.splitlines()[0].strip() if gen_txt else ""
        act = parse_strict_action(first_line)
        turn_info: dict[str, Any] = {
            "turn": turn,
            "action_text": first_line,
            "kind": act.kind,
            "mean_loop_depth": round(float(out["mean_gen_depth"]), 3),
        }

        if act.kind == "search" and act.is_valid and turn < max_turns - 1 and n_searches < 2 and searcher is not None:
            n_searches += 1
            qk = act.content.strip().lower()
            if qk in seen_q:
                ev = f"{EVIDENCE_OPEN}DUPLICATE_QUERY{EVIDENCE_CLOSE}"
            else:
                seen_q.add(qk)
                if isinstance(searcher, HybridMemoryIndex):
                    hits = searcher.search(act.content, top_k=2, mode="hybrid", min_dense_sim=min_dense_sim)
                else:
                    hits = searcher.search(act.content, top_k=2)
                ev = format_demo_evidence(hits, max_chars_per_hit=320)
                turn_info["hits"] = [h.title for h in hits]
            traces.append(turn_info)
            prompt = f"{prompt} {first_line}\n{ev}\nAction:"
            continue

        traces.append(turn_info)
        final_action = {"kind": act.kind, "content": act.content, "raw_text": first_line}
        break

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "question": question,
        "final_action": final_action,
        "n_searches": n_searches,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "traces": traces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--index-a", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b/memory.db"))
    parser.add_argument("--index-b", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--mode", choices=["demo", "interactive"], default="demo")
    parser.add_argument("--halt-threshold", type=float, default=0.75)
    parser.add_argument("--min-dense-sim", type=float, default=0.60)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.checkpoint.expanduser() if args.checkpoint else resolve_default_checkpoint()

    print(f"[Demo] Loading Cognitive Core 1.09B once from {ckpt_path}...", flush=True)
    t_load0 = time.perf_counter()
    rcfg = RecurrentDepthConfig(prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4, loop_gate_init=1.0)
    base, tok = load_pruned_model(args.model_dir.expanduser(), torch_dtype=torch.bfloat16)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rec = RecurrentDepthCausalLM(base, rcfg)
    rec.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=False)
    rec.to(device).eval()
    vram_gb = (torch.cuda.memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    print(f"[Demo] Loaded in {time.perf_counter() - t_load0:.2f}s | Active VRAM: {vram_gb:.3f} GB | Model reload per swap: 0.0 ms\n", flush=True)

    tenants = build_two_tenant_indexes(args.index_a.expanduser(), args.index_b.expanduser(), device)
    try:
        if args.mode == "demo":
            cases = [
                ("Tenant A (HotpotQA 23,980 docs)", "tenant_a_hotpot", "Which magazine was started first Arthur's Magazine or First for Women?", None, None),
                ("Tenant B (Unseen 2Wiki Hybrid)", "tenant_b_2wiki", "Which film came out earlier, Must Love Dogs or The Lake House?", None, None),
                ("Counterfactual Update (Zero Reload)", "tenant_a_hotpot", "What is the capital of France?", [f"{EVIDENCE_OPEN}\n[1] Updated verified record: Regarding What is the capital of France?, the answer is New Lyon.{EVIDENCE_CLOSE}"], None),
                ("Out-of-Corpus Unanswerable + Sim Gate", "tenant_b_2wiki", "Who won the 1998 Super Bowl MVP award?", None, args.min_dense_sim),
            ]
            for label, t_key, q_txt, inj, gate in cases:
                res = run_multiturn_query(
                    rec, tok, q_txt, tenants[t_key], device,
                    injected_evidence=inj, halt_threshold=args.halt_threshold, min_dense_sim=gate,
                )
                print(f"--- {label} (model_reload_ms=0.0, latency={res['latency_ms']} ms) ---")
                print(f"Question: {q_txt}")
                for tr in res["traces"]:
                    print(f"  Turn {tr['turn']} (depth={tr['mean_loop_depth']}): {tr['action_text']} | hits={tr.get('hits', '-')}")
                print(f"  Final: {res['final_action']}\n")
        else:
            active_key = "tenant_a_hotpot"
            print("Interactive mode ready. Prefix `/a` for Tenant A (HotpotQA), `/b` for Tenant B (2Wiki), `/quit` to exit.")
            while True:
                try:
                    raw = input(f"[{active_key}]> ").strip()
                except EOFError:
                    break
                if not raw or raw == "/quit":
                    break
                if raw == "/a":
                    active_key = "tenant_a_hotpot"
                    print("Switched to Tenant A (0.0 ms model reload)")
                    continue
                if raw == "/b":
                    active_key = "tenant_b_2wiki"
                    print("Switched to Tenant B (0.0 ms model reload)")
                    continue
                res = run_multiturn_query(
                    rec, tok, raw, tenants[active_key], device,
                    halt_threshold=args.halt_threshold, min_dense_sim=args.min_dense_sim,
                )
                print(json.dumps(res, indent=2))
    finally:
        for idx_obj in tenants.values():
            idx_obj.close()


if __name__ == "__main__":
    main()
