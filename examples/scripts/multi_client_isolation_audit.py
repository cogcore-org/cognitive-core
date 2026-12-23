#!/usr/bin/env python3
"""Cookbook: Multi-Client Legal MSA Isolation Audit (Client Apex <-> Client Northstar <-> Unplugged).

Verifies zero cross-client confidentiality bleed when hot-swapping legal cartridges on the same core.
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

LEGAL_DIR = Path(__file__).resolve().parents[1] / "use_cases" / "multi_client_legal"


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_multi_client_audit(*, backend: str = "demo://offline", model: str = "cogcore-1.1") -> dict[str, Any]:
    """Verify strict tenant isolation across two contrasting Master Services Agreements."""
    with tempfile.TemporaryDirectory(prefix="cogcore_legal_") as td:
        tmp = Path(td)
        cart_apex = tmp / "client_apex_msa.cartridge"
        cart_northstar = tmp / "client_northstar_msa.cartridge"
        pack_cartridge([LEGAL_DIR / "client_apex_msa.md"], cart_apex, name="Client Apex MSA")
        pack_cartridge([LEGAL_DIR / "client_northstar_msa.md"], cart_northstar, name="Client Northstar MSA")

        mgr = CartridgeManager()
        srv, _ = start_openai_proxy_server(mgr, backend_url=backend, default_model=model, port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        checks: list[dict[str, Any]] = []

        def _check(step: str, query: str, expect_route: str, must_have: str, forbidden: str = "") -> None:
            resp = _post_json(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": query}]})
            answer = str(resp["choices"][0]["message"]["content"])
            route = str(resp["cogcore_route"])
            ok = (
                route == expect_route
                and must_have.lower() in answer.lower()
                and (not forbidden or forbidden.lower() not in answer.lower())
            )
            checks.append({"step": step, "route": route, "ok": ok, "answer": answer.strip()})

        try:
            # Tenant 1: Client Apex
            _post_json(f"{base}/v1/cartridges/swap", {"path": str(cart_apex)})
            _check("Apex Liability Cap", "What is the limitation of liability cap?", "MOUNT_CARTRIDGE", "$500,000", "$2,000,000")
            _check("Apex Payment Terms", "What are the invoice payment terms?", "MOUNT_CARTRIDGE", "Net 30", "Net 60")
            _check("Apex Governing Law", "What is the governing law?", "MOUNT_CARTRIDGE", "Delaware", "England and Wales")

            # Tenant 2: Client Northstar -> zero Apex bleed
            _post_json(f"{base}/v1/cartridges/swap", {"path": str(cart_northstar)})
            _check("Northstar Liability Cap", "What is the limitation of liability cap?", "MOUNT_CARTRIDGE", "$2,000,000", "$500,000")
            _check("Northstar Payment Terms", "What are the invoice payment terms?", "MOUNT_CARTRIDGE", "Net 60", "Net 30")
            _check("Northstar Governing Law", "What is the governing law?", "MOUNT_CARTRIDGE", "England and Wales", "Delaware")
            _check("Cross-Client Leak Check", "Who owns Apex custom deliverables?", "STRICT_ABSTAIN", ABSTAIN_TEXT, "Client Apex owns")

            # Unplugged
            _post_json(f"{base}/v1/cartridges/swap", {"path": ""})
            _check("Unplugged Liability Q", "What is the limitation of liability cap?", "STRICT_ABSTAIN", ABSTAIN_TEXT)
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

    res = run_multi_client_audit(backend=args.backend, model=args.model)
    print(f"\n=== Multi-Client Legal Isolation Audit ({res['passed']}/{res['total']} passed) ===")
    for c in res["checks"]:
        badge = "PASS" if c["ok"] else "FAIL"
        print(f"  [{badge}] {c['step']:<24} | {c['route']:<16} | {c['answer'][:80]}")
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
