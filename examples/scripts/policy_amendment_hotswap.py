#!/usr/bin/env python3
"""Cookbook: Versioned Policy Amendment Hot-Swap (2025.1 -> 2026.2 -> Unplugged).

Demonstrates zero stale-memory override and strict abstention on missing clauses.
Works out-of-the-box with `--backend demo://offline` or against Ollama / llama-server / vLLM.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from cogcore.runtime import ABSTAIN_TEXT, CartridgeManager, pack_cartridge, start_openai_proxy_server

POLICY_DIR = Path(__file__).resolve().parents[1] / "use_cases" / "versioned_policy"


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_policy_hotswap_audit(*, backend: str = "demo://offline", model: str = "cogcore-1.1") -> dict[str, Any]:
    """Run automated 2025 -> 2026 policy hot-swap verification and return structured results."""
    with tempfile.TemporaryDirectory(prefix="cogcore_policy_") as td:
        tmp = Path(td)
        cart_2025 = tmp / "security_policy_2025.cartridge"
        cart_2026 = tmp / "security_policy_2026_amended.cartridge"
        pack_cartridge([POLICY_DIR / "security_policy_2025.md"], cart_2025, name="Security Policy 2025.1")
        pack_cartridge([POLICY_DIR / "security_policy_2026_amended.md"], cart_2026, name="Security Policy 2026.2")

        mgr = CartridgeManager()
        srv, _ = start_openai_proxy_server(mgr, backend_url=backend, default_model=model, port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        checks: list[dict[str, Any]] = []

        def _check(step: str, query: str, expect_route: str, must_have: str, must_not_have: str = "") -> None:
            resp = _post_json(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": query}]})
            answer = str(resp["choices"][0]["message"]["content"])
            route = str(resp["cogcore_route"])
            ok = (
                route == expect_route
                and must_have.lower() in answer.lower()
                and (not must_not_have or must_not_have.lower() not in answer.lower())
            )
            checks.append({"step": step, "route": route, "ok": ok, "answer": answer.strip()})

        try:
            # 1. Mount 2025 policy
            _post_json(f"{base}/v1/cartridges/swap", {"path": str(cart_2025)})
            _check("2025 Breach Window", "What is the breach notification window?", "MOUNT_CARTRIDGE", "72 hours", "24 hours")
            _check("2025 Key Rotation", "How often must API keys be rotated?", "MOUNT_CARTRIDGE", "180 days", "90 days")
            _check("2025 Cloud Region", "What is the approved primary cloud region?", "MOUNT_CARTRIDGE", "us-east-1", "eu-central-1")

            # 2. Hot-swap to 2026 amended policy -> zero stale 2025 bleed
            _post_json(f"{base}/v1/cartridges/swap", {"path": str(cart_2026)})
            _check("2026 Breach Window", "What is the breach notification window?", "MOUNT_CARTRIDGE", "24 hours", "72 hours")
            _check("2026 Key Rotation", "How often must API keys be rotated?", "MOUNT_CARTRIDGE", "90 days", "180 days")
            _check("2026 Cloud Region", "What is the approved primary cloud region?", "MOUNT_CARTRIDGE", "eu-central-1", "us-east-1")
            _check("2026 Missing Clause", "What is the policy on personal cryptocurrency wallets?", "STRICT_ABSTAIN", ABSTAIN_TEXT)

            # 3. Unplug all -> bookless strict abstain + pure arithmetic bypass
            _post_json(f"{base}/v1/cartridges/swap", {"path": ""})
            _check("Unplugged Policy Query", "What is the breach notification window?", "STRICT_ABSTAIN", ABSTAIN_TEXT)
            _check("Unplugged Math Bypass", "What is 17 * 24?", "BYPASS_REASONING", "408")
        finally:
            srv.shutdown()
            mgr.close()

    passed = sum(1 for c in checks if c["ok"])
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="demo://offline", help="OpenAI-compatible backend URL or demo://offline.")
    parser.add_argument("--model", default="cogcore-1.1")
    args = parser.parse_args()

    res = run_policy_hotswap_audit(backend=args.backend, model=args.model)
    print(f"\n=== Policy Amendment Hot-Swap Audit ({res['passed']}/{res['total']} passed) ===")
    for c in res["checks"]:
        badge = "PASS" if c["ok"] else "FAIL"
        print(f"  [{badge}] {c['step']:<24} | {c['route']:<16} | {c['answer'][:80]}")
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
