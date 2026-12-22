#!/usr/bin/env python3
"""Step 0.1: Build the disk-backed SQLite FTS5 micro-index and Phase 0 diagnostic probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from cogcore.common.repro import seed_everything
from cogcore.eval.phase0_data import generate_synthetic_phase0_suite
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
    n_entities = int(cfg.get("index", {}).get("n_entities", 120))

    suite = generate_synthetic_phase0_suite(seed=seed, n_entities=n_entities)
    suite.save_jsonl(data_dir)

    if db_path.exists():
        db_path.unlink()
    with SQLiteFTSIndex(db_path) as index:
        inserted = index.add_passages(suite.passages)
        sample_hits = index.search("Dr. Entity000", top_k=2)

    summary = {
        "data_dir": str(data_dir),
        "fts_db_path": str(db_path),
        "passages_indexed": inserted,
        "probe_counts": {k: len(v) for k, v in suite.probes.items()},
        "sample_hits": [h.doc_id for h in sample_hits],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
