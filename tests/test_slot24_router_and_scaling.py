from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from eval_slot24_3way_router_and_scaling import (
    ThreeWayCartridgeRouter,
    build_scaled_enterprise_world,
    is_reasoning_query,
)


def test_three_way_router_all_branches() -> None:
    embs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    def _enc(q: str) -> np.ndarray:
        if "vireon" in q.lower():
            return np.array([0.96, 0.05, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    r = ThreeWayCartridgeRouter(embs, _enc, mount_threshold=0.52)
    act1, s1, _ = r.route("Who is the CEO of Vireon Dynamics?", has_abstain_sys=True)
    act2, s2, _ = r.route("Solve step-by-step concisely and end with #### <number>.\nQuestion: Janet has 5 apples.", has_abstain_sys=False)
    act3, s3, _ = r.route("Does aspirin reduce cardiovascular events?", has_abstain_sys=True)

    assert act1 == "MOUNT_KV" and s1 > 0.9
    assert act2 == "BYPASS_REASONING" and s2 < 0.1
    assert act3 == "STRICT_ABSTAIN" and s3 < 0.1
    assert is_reasoning_query("What is 17 * 24?", has_abstain_sys=False) is True
    assert is_reasoning_query("What is the capital of France?", has_abstain_sys=True) is False


def test_scaled_enterprise_world_300_unique() -> None:
    w = build_scaled_enterprise_world(300)
    assert len(w["passages"]) == 300
    assert len(w["qa"]) == 300
    names = {it["company"] for it in w["qa"]}
    assert len(names) == 300
    assert all(it["answer"] and it["text"] and it["question"] for it in w["qa"])
