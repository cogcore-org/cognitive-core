#!/usr/bin/env python3
"""Step 0.1: Cache Qwen3-0.6B-Base, build real PopQA/HotpotQA Phase 0 suite & SQLite FTS5 index."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import yaml

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from transformers import AutoModelForCausalLM, AutoTokenizer

from cogcore.common.repro import seed_everything
from cogcore.eval.phase0_data import build_real_phase0_suite, generate_synthetic_phase0_suite
from cogcore.memory.fts_index import SQLiteFTSIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    data_dir = Path(cfg["paths"]["data_dir"]).expanduser()
    db_path = Path(cfg["paths"]["fts_db_path"]).expanduser()
    idx_cfg = cfg.get("index", {})

    # Download & cache tokenizer + model weights locally.
    model_id = cfg["model_name_or_path"]
    AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id)
    del m

    if idx_cfg.get("source", "real") == "real":
        suite = build_real_phase0_suite(
            seed=seed,
            n_fact_calib=int(idx_cfg.get("n_fact_calib", 128)),
            n_reason_calib=int(idx_cfg.get("n_reason_calib", 128)),
            n_trivia_eval=int(idx_cfg.get("n_trivia_eval", 150)),
            n_deduct_eval=int(idx_cfg.get("n_deduct_eval", 150)),
            n_multihop_eval=int(idx_cfg.get("n_multihop_eval", 120)),
            n_unans_eval=int(idx_cfg.get("n_unans_eval", 80)),
            n_cf_eval=int(idx_cfg.get("n_cf_eval", 100)),
            n_hotpot_pool=int(idx_cfg.get("n_hotpot_pool", 720)),
            n_cf_heal=int(idx_cfg.get("n_cf_heal", 180)),
            n_unans_heal=int(idx_cfg.get("n_unans_heal", 180)),
            n_deduct_heal=int(idx_cfg.get("n_deduct_heal", 200)),
            n_contradict_heal=int(idx_cfg.get("n_contradict_heal", 80)),
        )
    else:
        suite = generate_synthetic_phase0_suite(seed=seed, n_entities=int(idx_cfg.get("n_entities", 120)))

    suite.save_jsonl(data_dir)

    if db_path.exists():
        db_path.unlink()
    with SQLiteFTSIndex(db_path) as index:
        inserted = index.add_passages(suite.passages)
        latencies_ms: list[float] = []
        for probe in suite.probes.get("memory_grounded_multihop", [])[:50]:
            t0 = time.perf_counter()
            index.search(probe.search_query or probe.question, top_k=int(idx_cfg.get("top_k", 3)))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    db_size_mb = db_path.stat().st_size / (1024.0 * 1024.0)
    summary = {
        "model_cached": model_id,
        "data_dir": str(data_dir),
        "fts_db_path": str(db_path),
        "fts_db_size_mb": round(db_size_mb, 3),
        "passages_indexed": inserted,
        "median_query_ms": round(statistics.median(latencies_ms), 3) if latencies_ms else 0.0,
        "calibration_counts": {
            "fact_calib": len(suite.fact_calibration_texts),
            "reason_calib": len(suite.reason_calibration_texts),
            "healing_sft": len(suite.healing_sft_texts),
        },
        "probe_counts": {k: len(v) for k, v in suite.probes.items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
