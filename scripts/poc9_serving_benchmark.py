#!/usr/bin/env python3
"""Step 3: Multi-Tenant Serving, VRAM, Throughput & Zero-Reload Index-Swap Benchmark."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


@torch.no_grad()
def _bench_model(name: str, mod, tok, prompts: list[str], *, is_rec: bool, device: torch.device) -> dict[str, Any]:
    mod.to(device).eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    amp = device.type == "cuda"

    # Warmup 1 prompt
    enc0 = tok(prompts[0], return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        if is_rec:
            mod.generate_adaptive(enc0["input_ids"], attention_mask=enc0["attention_mask"], max_new_tokens=20, fixed_loops=1)
        else:
            mod.generate(**enc0, max_new_tokens=20, min_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)

    modes = [("T=1", 1), ("T=2", 2), ("T=4", 4), ("adaptive_0.75", None)] if is_rec else [("dense_T1", 1)]
    out_modes: dict[str, Any] = {}
    for m_name, fl in modes:
        lat_ms, toks_tot = [], 0
        if device.type == "cuda":
            torch.cuda.synchronize()
        for p in prompts:
            enc = tok(p, return_tensors="pt", truncation=True, max_length=256).to(device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                if is_rec:
                    g = mod.generate_adaptive(enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=24, halt_threshold=0.75, fixed_loops=fl, eos_token_id=tok.eos_token_id)
                    n_tok = len(g["generated_ids"])
                else:
                    g = mod.generate(**enc, max_new_tokens=24, min_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
                    n_tok = int(g.shape[1] - enc["input_ids"].shape[1])
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            toks_tot += max(1, n_tok)
        tot_s = sum(lat_ms) / 1000.0
        out_modes[m_name] = {
            "ms_per_example": round(sum(lat_ms) / len(lat_ms), 2),
            "tok_per_sec": round(toks_tot / max(1e-6, tot_s), 2),
        }

    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    params = sum(p.numel() for p in mod.parameters())
    return {"name": name, "params": params, "peak_vram_gb": peak_gb, "modes": out_modes}


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("~/llm/outputs/cognitive-core/poc9_serving").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = [
        f"Follow 3 hops starting from A and output <answer>node</answer>. Graph: A->B; B->C; C->D; E->A. #{i}\nAction:"
        for i in range(16)
    ]

    entries: list[dict[str, Any]] = []
    # Unpruned bf16 controls
    for name, hf_id in [
        ("unpruned_qwen3_0.6b", "Qwen/Qwen3-0.6B-Base"),
        ("unpruned_qwen3_1.7b", "Qwen/Qwen3-1.7B-Base"),
        ("unpruned_smollm2_1.7b", "HuggingFaceTB/SmolLM2-1.7B"),
        ("unpruned_qwen3_4b", "Qwen/Qwen3-4B-Base"),
    ]:
        tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mod = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16, local_files_only=True)
        entries.append(_bench_model(name, mod, tok, prompts, is_rec=False, device=device))
        del mod
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Cognitive Core bf16 serving benchmarks
    cog_specs = [
        ("cogcore_qwen3_0.6b_490m", Path("~/llm/outputs/cognitive-core/wp1_phase0/pruned_wanda_40"), Path("~/llm/outputs/cognitive-core/wp3_micro_0.6b/checkpoints/best"), RecurrentDepthConfig(6, 16, 6, 4, loop_gate_init=1.0)),
        ("cogcore_qwen3_1.7b_1.09b", Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60"), Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best"), RecurrentDepthConfig(6, 16, 6, 4, loop_gate_init=1.0)),
        ("cogcore_smollm2_1.7b_986m", Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/pruned_core"), Path("~/llm/outputs/cognitive-core/stage3_smollm2_1.7b_wanda60/wp3_checkpoints/best"), RecurrentDepthConfig(4, 16, 4, 4, loop_gate_init=1.0)),
        ("cogcore_qwen3_4b_2.41b", Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wanda60/pruned_core"), Path("~/llm/outputs/cognitive-core/stage3_qwen3_4b_wp3/checkpoints/best"), RecurrentDepthConfig(6, 24, 6, 4, loop_gate_init=1.0)),
    ]

    swap_bench: dict[str, Any] = {}
    for name, p_dir, ck_dir, rcfg in cog_specs:
        cands = sorted(ck_dir.expanduser().glob("**/model.safetensors"))
        if not cands:
            continue
        base, tok = load_pruned_model(p_dir.expanduser(), torch_dtype=torch.bfloat16)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        rec = RecurrentDepthCausalLM(base, rcfg)
        rec.load_state_dict(load_file(str(cands[-1]), device="cpu"), strict=False)
        entries.append(_bench_model(name, rec, tok, prompts, is_rec=True, device=device))

        if name == "cogcore_qwen3_1.7b_1.09b":
            # Multi-tenant zero-reload index swap benchmark across HotpotQA (23,980 docs) <-> 2Wiki (2,693 docs)
            idx_a = SQLiteFTSIndex(Path("~/llm/datasets/cognitive-core/wp1_1.7b/memory.db").expanduser(), check_same_thread=False)
            idx_b = SQLiteFTSIndex(Path("~/llm/datasets/cognitive-core/poc_bakeoff/2wiki_memory.db").expanduser(), check_same_thread=False)
            idx_a._conn.execute("PRAGMA query_only = ON;")
            idx_b._conn.execute("PRAGMA query_only = ON;")
            swap_lat_ms = []
            try:
                for step_i in range(20):
                    active_idx = idx_a if step_i % 2 == 0 else idx_b
                    q_txt = "Crown Holdings" if step_i % 2 == 0 else "Must Love Dogs"
                    t0 = time.perf_counter()
                    hits = active_idx.search(q_txt, top_k=2)
                    ev = "\n".join(f"[{k+1}] {h.title}: {h.text[:160]}" for k, h in enumerate(hits))
                    prompt = f"Use evidence only.\n<evidence>\n{ev}\n</evidence>\nQuestion: Summarize {q_txt}.\nAction:"
                    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        rec.generate_adaptive(enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=16, halt_threshold=0.75)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    swap_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            finally:
                idx_a.close()
                idx_b.close()
            swap_bench = {
                "tenants": ["wp1_1.7b/memory.db (23980 docs)", "poc_bakeoff/2wiki_memory.db (2693 docs)"],
                "n_alternating_queries": len(swap_lat_ms),
                "model_reload_ms": 0.0,
                "mean_end_to_end_ms": round(sum(swap_lat_ms) / len(swap_lat_ms), 2),
                "p95_end_to_end_ms": round(sorted(swap_lat_ms)[int(0.95 * len(swap_lat_ms)) - 1], 2),
            }

        del rec, base
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res = {"models": entries, "multi_tenant_swap": swap_bench}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
