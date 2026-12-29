#!/usr/bin/env python3
"""Cookbook: Native .kvcart Disk-Paged Policy Hot-Swap (2025.1 -> 2026.2 -> Unplugged).

Demonstrates packing versioned Markdown policies into modular .kvcart shards, routing
queries via ThreeWayCASRouter under a fixed memory cap, abstaining on missing clauses,
bypassing reasoning for pure arithmetic, and hot-swapping 2025.1 -> 2026.2 atomically.

Runs out-of-the-box on CPU/CI with `--model demo://kv-offline`, or against a real local
HuggingFace checkpoint by passing `--model <hf-repo-or-local-path> --device cuda`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from cogcore.runtime.cartridge import ABSTAIN_TEXT
from cogcore.runtime.kv_runtime import KVRuntimeManager, pack_kv_cartridge, query_kv_cartridge

POLICY_DIR = Path(__file__).resolve().parents[1] / "use_cases" / "versioned_policy"


def run_kv_cartridge_hotswap_audit(
    *,
    model: str = "demo://kv-offline",
    device: str = "cpu",
    max_resident_mb: float = 96.0,
    kv_tokens: int = 128,
    steps: int = 160,
) -> dict[str, Any]:
    """Run an end-to-end .kvcart pack, mount, abstain, bypass, and hot-swap audit."""
    p25 = POLICY_DIR / "security_policy_2025.md"
    p26 = POLICY_DIR / "security_policy_2026_amended.md"

    with tempfile.TemporaryDirectory(prefix="cogcore_kv_cookbook_") as td:
        tmp = Path(td)
        kv25 = tmp / "security_policy_2025.kvcart"
        kv26 = tmp / "security_policy_2026_amended.kvcart"

        qa25 = [
            ("What is the breach notification window under the security policy?", "72 hours"),
            ("How often must production API keys be rotated?", "180 days"),
        ]
        qa26 = [
            ("What is the breach notification window under the security policy?", "24 hours"),
            ("How often must production API keys be rotated?", "90 days"),
        ]
        m25 = pack_kv_cartridge(
            [p25],
            kv25,
            model,
            name="Security Policy 2025.1",
            domain="security",
            kv_tokens=kv_tokens,
            steps=steps,
            device=device,
            qa_pairs=qa25,
        )
        m26 = pack_kv_cartridge(
            [p26],
            kv26,
            model,
            name="Security Policy 2026.2",
            domain="security",
            kv_tokens=kv_tokens,
            steps=steps,
            device=device,
            qa_pairs=qa26,
        )

        is_demo = model == "demo://kv-offline"
        mgr = KVRuntimeManager(max_resident_mb=max_resident_mb, device=device if not is_demo else "cpu")
        checks: list[dict[str, Any]] = []

        def _record(step: str, res: dict[str, Any], expect_route: str, expect_id: str | None = None, must_have: str = "", must_not_have: str = "") -> None:
            ans = str(res["answer"])
            route = str(res["route"])
            ok = route == expect_route
            if expect_id is not None:
                ok = ok and res["mounted_ids"] == [expect_id]
            else:
                ok = ok and res["mounted_ids"] == []
            if not is_demo or expect_route == "STRICT_ABSTAIN":
                if must_have:
                    ok = ok and must_have.lower() in ans.lower()
                if must_not_have:
                    ok = ok and must_not_have.lower() not in ans.lower()
            checks.append({"step": step, "route": route, "mounted_ids": res["mounted_ids"], "ok": ok, "answer": ans.strip()})

        # 1. Register & query 2025 policy
        mgr.register_kv(kv25)
        r25 = query_kv_cartridge(mgr, "What is the security breach notification window?", model, device=device, max_new_tokens=32)
        _record("2025 Policy Hit", r25, "MOUNT_KV_SHARDS", m25["cartridge_id"], "72 hours", "24 hours")

        r25_miss = query_kv_cartridge(mgr, "Who won the 2030 lunar bowling tournament?", model, device=device, max_new_tokens=32)
        _record("2025 Missing Clause", r25_miss, "STRICT_ABSTAIN", None, ABSTAIN_TEXT)

        r_math = query_kv_cartridge(mgr, "What is 17 * 24?", model, device=device, max_new_tokens=32)
        _record("Pure Math Bypass", r_math, "BYPASS_REASONING", None, "408")

        # 2. Hot-swap to 2026 amended policy -> evicts 2025 atomically
        sw = mgr.swap_kv(kv26, old_id=m25["cartridge_id"])
        st_after_swap = mgr.status()
        swap_ok = (
            sw["swap_count"] == 1
            and st_after_swap["catalog_ids"] == [m26["cartridge_id"]]
            and st_after_swap["budget"]["resident_ids"] == [m26["cartridge_id"]]
        )
        checks.append({
            "step": "Atomic 2025->2026 Swap",
            "route": "SWAP_KV",
            "mounted_ids": st_after_swap["budget"]["resident_ids"],
            "ok": swap_ok,
            "answer": f"evicted={m25['cartridge_id']} resident={m26['cartridge_id']}",
        })

        r26 = query_kv_cartridge(mgr, "What is the security breach notification window?", model, device=device, max_new_tokens=32)
        _record("2026 Policy Hit", r26, "MOUNT_KV_SHARDS", m26["cartridge_id"], "24 hours", "72 hours")

        r26_miss = query_kv_cartridge(mgr, "What is the CEO home street address in 2032?", model, device=device, max_new_tokens=32)
        _record("2026 Missing Clause", r26_miss, "STRICT_ABSTAIN", None, ABSTAIN_TEXT)

        # 3. Unplug all shards -> strict bookless abstention
        up = mgr.unplug_all()
        r_unplugged = query_kv_cartridge(mgr, "What is the security breach notification window?", model, device=device, max_new_tokens=32)
        _record("Unplugged Policy Query", r_unplugged, "STRICT_ABSTAIN", None, ABSTAIN_TEXT)
        checks.append({
            "step": "Unplug Clears RAM",
            "route": "UNPLUG_ALL",
            "mounted_ids": [],
            "ok": up["unplugged_count"] == 1 and mgr.status()["budget"]["resident_count"] == 0,
            "answer": f"unplugged={up['unplugged_count']} evicted={up['evicted_resident']}",
        })

    passed = sum(1 for c in checks if c["ok"])
    return {
        "model": model,
        "mode": "demo" if is_demo else "live",
        "passed": passed,
        "total": len(checks),
        "all_passed": passed == len(checks),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="demo://kv-offline", help="HF model path/ID or demo://kv-offline.")
    parser.add_argument("--device", default="cpu", help="Device for live models (cpu, cuda, auto).")
    parser.add_argument("--max-resident-mb", type=float, default=96.0)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--json", action="store_true", help="Emit full JSON report.")
    args = parser.parse_args()

    res = run_kv_cartridge_hotswap_audit(
        model=args.model,
        device=args.device,
        max_resident_mb=args.max_resident_mb,
        kv_tokens=args.tokens,
        steps=args.steps,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"\n=== .kvcart Policy Hot-Swap Audit ({res['mode']}: {res['passed']}/{res['total']} passed) ===")
        for c in res["checks"]:
            badge = "PASS" if c["ok"] else "FAIL"
            print(f"  [{badge}] {c['step']:<24} | {c['route']:<16} | {c['answer'][:72]}")
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
