"""Zero-GPU tests for the 3-way claim verification & FAE evidence-ablation cookbook."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "examples" / "scripts" / "claim_verification_audit.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("claim_verification_audit", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_classify_claim_verdict() -> None:
    mod = _load_module()
    assert mod.classify_claim_verdict("SUPPORTED") == "SUPPORTED"
    assert mod.classify_claim_verdict("The claim is refuted by the text.") == "REFUTED"
    assert mod.classify_claim_verdict("Insufficient evidence to answer.") == "NOT ENOUGH INFO"
    assert mod.classify_claim_verdict("72 hours", route="STRICT_ABSTAIN") == "NOT ENOUGH INFO"


def test_verify_snippet_grounding_general() -> None:
    """Ensure offline snippet verification relies on general quantity/coverage rules, not hardcoded topics."""
    mod = _load_module()
    ev = "Warehouse leases require renewal every 36 months with a deposit of $45,000."
    assert mod.verify_snippet_grounding("Warehouse leases require renewal every 36 months.", ev) == "SUPPORTED"
    assert mod.verify_snippet_grounding("Warehouse leases require renewal every 12 months.", ev) == "REFUTED"
    assert mod.verify_snippet_grounding("Warehouse leases require a deposit of $90,000.", ev) == "REFUTED"
    assert mod.verify_snippet_grounding("Quarterly satellite bandwidth quotas expire weekly.", ev) == "NOT ENOUGH INFO"
    assert mod.verify_snippet_grounding("Warehouse leases require renewal every 36 months.", ev, route="STRICT_ABSTAIN") == "NOT ENOUGH INFO"


def test_claim_verification_cookbook_script() -> None:
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), "--backend", "demo://offline", "--json"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["all_passed"] is True
    assert payload["passed"] == payload["total"] == 8
