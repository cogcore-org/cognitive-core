#!/usr/bin/env python3
"""Aggregate 3-seed WP3 Doc-Recall RLVR results (seed=42, 123, 777) into mean +/- std."""

from __future__ import annotations

import json
import math
from pathlib import Path


def _stats(vals: list[float]) -> dict[str, float]:
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))
    return {"mean": round(m, 4), "std": round(sd, 4), "values": [round(x, 4) for x in vals]}


def main() -> None:
    dirs = [
        (42, Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/wp3_summary.json").expanduser()),
        (123, Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_seed123/wp3_summary.json").expanduser()),
        (777, Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_seed777/wp3_summary.json").expanduser()),
    ]
    loaded = []
    for s, p in dirs:
        if p.exists():
            loaded.append((s, json.loads(p.read_text(encoding="utf-8"))))

    if not loaded:
        raise RuntimeError("No wp3_summary.json files found.")

    out = {"seeds": [s for s, _ in loaded], "n_seeds": len(loaded), "metrics": {}}
    metrics_keys = [
        ("overall_accuracy", lambda d: d["after"]["overall_accuracy"]),
        ("mean_reward", lambda d: d["after"]["mean_reward"]),
        ("mean_gen_depth", lambda d: d["after"]["mean_gen_depth"]),
        ("hotpot_live_em", lambda d: d["after"]["by_task"]["hotpot_live"]["accuracy"]),
        ("graph_walk_acc", lambda d: d["after"]["by_task"]["graph_walk"]["accuracy"]),
        ("fsm_walk_acc", lambda d: d["after"]["by_task"]["fsm_walk"]["accuracy"]),
        ("counterfactual_acc", lambda d: d["after"]["by_task"]["counterfactual"]["accuracy"]),
        ("unanswerable_acc", lambda d: d["after"]["by_task"]["unanswerable"]["accuracy"]),
        ("d3_acc", lambda d: d["after"]["procedural_by_difficulty"]["3"]["accuracy"]),
        ("d4_acc", lambda d: d["after"]["procedural_by_difficulty"]["4"]["accuracy"]),
        ("adaptive_tau035_acc", lambda d: [x for x in d["after"]["pareto_points"] if x["param"] == "tau=0.35"][0]["accuracy"]),
    ]
    for mk, fn in metrics_keys:
        vals = [float(fn(d)) for _s, d in loaded]
        out["metrics"][mk] = _stats(vals)

    dest = Path("~/llm/outputs/cognitive-core/poc8_multiseed_1.7b/results.json").expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
