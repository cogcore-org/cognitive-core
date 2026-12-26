#!/usr/bin/env python3
"""Cookbook: 3-Way Evidence-Grounded Claim Verification & FAE Evidence-Ablation Audit.

Demonstrates verifying factual claims against mounted local cartridges with three outcomes:
  - SUPPORTED: evidence confirms the claim
  - REFUTED: evidence directly contradicts the claim
  - NOT ENOUGH INFO: evidence does not cover the claim (or cartridge is unplugged)

Includes a Fact-Ablated Evaluation (FAE) check: removing the mounted evidence cartridge
must flip a previously SUPPORTED claim cleanly to NOT ENOUGH INFO.

Works out-of-the-box with `--backend demo://offline` as a **routing & plumbing smoke test**
(deterministic numeric-unit conflict + content-token coverage verifier — **no LLM is loaded**).
For real model capability evaluation, pass `--backend http://127.0.0.1:11434/v1` (Ollama) or vLLM.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from cogcore.runtime import ABSTAIN_TEXT, CartridgeManager, pack_cartridge, start_openai_proxy_server
from cogcore.runtime.cartridge import _content_tokens

POLICY_DIR = Path(__file__).resolve().parents[1] / "use_cases" / "versioned_policy"

_SAMPLE_ABSTRACT = (
    "# Clinical Summary — Study BR-204\n\n"
    "In a randomized trial of 420 adults, daily vitamin D3 supplementation (2000 IU) "
    "reduced winter upper-respiratory infection incidence by 19 percent compared with placebo "
    "over 16 weeks (p = 0.03). Adverse event rates did not differ between groups.\n"
)

_UNIT_PAT = re.compile(
    r"(?:\$\s*(\d+(?:,\d{3})*(?:\.\d+)?))|\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(hours?|days?|weeks?|months?|years?|percent|%|iu|mg|gb|mb|ms|usd)\b",
    re.I,
)


def _norm_unit(raw: str) -> str:
    u = raw.lower().rstrip("s")
    if u in ("%", "percent"):
        return "percent"
    if u in ("$", "usd"):
        return "usd"
    return u


def _extract_quantities(text: str) -> dict[str, set[str]]:
    """Extract normalized {unit: {number_str, ...}} pairs without domain-specific rules."""
    out: dict[str, set[str]] = {}
    for m in _UNIT_PAT.finditer(text or ""):
        if m.group(1) is not None:
            num = m.group(1).replace(",", "")
            unit = "usd"
        else:
            num = m.group(2).replace(",", "")
            unit = _norm_unit(m.group(3))
        out.setdefault(unit, set()).add(num)
    return out


def classify_claim_verdict(answer: str, route: str = "") -> str:
    """Map a live model response + proxy route into SUPPORTED / REFUTED / NOT ENOUGH INFO."""
    if route == "STRICT_ABSTAIN":
        return "NOT ENOUGH INFO"
    txt = re.sub(r"\s+", " ", str(answer or "")).strip()
    low = txt.lower()
    if ABSTAIN_TEXT.lower() in low or any(
        tok in low
        for tok in ("not enough info", "insufficient evidence", "cannot determine", "not mentioned", "no evidence")
    ):
        return "NOT ENOUGH INFO"
    if re.search(r"\b(?:refut(?:e|ed|es)|contradict(?:s|ed)?|false)\b", low):
        return "REFUTED"
    if re.search(r"\b(?:support(?:s|ed)?|confirm(?:s|ed)?|true)\b", low):
        return "SUPPORTED"
    return "UNKNOWN"


def verify_snippet_grounding(claim: str, evidence: str, route: str = "", *, min_coverage: float = 0.50) -> str:
    """Domain-agnostic verifier for offline demo://offline retrieved snippets.

    1. Abstains immediately when routed to STRICT_ABSTAIN or evidence contains abstention text.
    2. Checks content-token coverage of the claim against the retrieved snippet; if too few
       claim terms appear in the evidence (ignoring numeric values), returns NOT ENOUGH INFO.
    3. Compares normalized (number, unit) quantities shared by claim and evidence; a conflict
       returns REFUTED, otherwise SUPPORTED.
    """
    if route == "STRICT_ABSTAIN":
        return "NOT ENOUGH INFO"
    ev_low = str(evidence or "").lower()
    if not ev_low.strip() or ABSTAIN_TEXT.lower() in ev_low:
        return "NOT ENOUGH INFO"

    # Strip bare numbers so conflicting values don't artificially penalize topic coverage.
    claim_words = {t for t in _content_tokens(claim) if not t.isdigit()}
    ev_words = {t for t in _content_tokens(evidence) if not t.isdigit()}
    if not claim_words:
        return "NOT ENOUGH INFO"
    coverage = len(claim_words & ev_words) / float(len(claim_words))
    if coverage < min_coverage:
        return "NOT ENOUGH INFO"

    claim_q = _extract_quantities(claim)
    ev_q = _extract_quantities(evidence)
    for unit, c_vals in claim_q.items():
        if unit in ev_q and c_vals.isdisjoint(ev_q[unit]):
            return "REFUTED"
    return "SUPPORTED"


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_claim_verification_audit(*, backend: str = "demo://offline", model: str = "cogcore-1.2") -> dict[str, Any]:
    """Run an 8-check 3-way Claim Verification + FAE ablation audit."""
    is_demo = backend.startswith("demo://")
    with tempfile.TemporaryDirectory(prefix="cogcore_verify_") as td:
        tmp = Path(td)
        c_2025 = tmp / "policy_2025.cartridge"
        c_2026 = tmp / "policy_2026.cartridge"
        abstract_md = tmp / "study_br204.md"
        abstract_md.write_text(_SAMPLE_ABSTRACT, encoding="utf-8")
        c_study = tmp / "study_br204.cartridge"

        pack_cartridge([POLICY_DIR / "security_policy_2025.md"], c_2025, name="Security Policy 2025.1")
        pack_cartridge([POLICY_DIR / "security_policy_2026_amended.md"], c_2026, name="Security Policy 2026.2")
        pack_cartridge([abstract_md], c_study, name="Clinical Study BR-204")

        mgr = CartridgeManager()
        srv, _ = start_openai_proxy_server(mgr, backend_url=backend, default_model=model, port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        checks: list[dict[str, Any]] = []

        def _check(step: str, claim: str, expect: str) -> None:
            if is_demo:
                prompt = claim
            else:
                prompt = (
                    "Using ONLY the mounted evidence, classify the following claim as exactly "
                    "SUPPORTED, REFUTED, or NOT ENOUGH INFO.\n"
                    f"Claim: {claim}"
                )
            resp = _post_json(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}]})
            answer = str(resp["choices"][0]["message"]["content"])
            route = str(resp["cogcore_route"])
            verdict = verify_snippet_grounding(claim, answer, route) if is_demo else classify_claim_verdict(answer, route)
            checks.append({"step": step, "expected": expect, "verdict": verdict, "route": route, "ok": verdict == expect})

        try:
            # 1. Policy 2025 mounted
            _post_json(f"{base}/v1/cartridges/swap", {"path": str(c_2025)})
            _check("2025 Breach 72h", "The breach notification window is 72 hours.", "SUPPORTED")
            _check("2025 Breach 24h", "The breach notification window is 24 hours.", "REFUTED")
            _check("2025 Missing Crypto", "Personal crypto wallets are permitted for payroll.", "NOT ENOUGH INFO")

            # 2. Swap to Policy 2026 -> flips 72h from SUPPORTED to REFUTED
            _post_json(f"{base}/v1/cartridges/swap", {"path": str(c_2026)})
            _check("2026 Breach 24h", "The breach notification window is 24 hours.", "SUPPORTED")
            _check("2026 Breach 72h", "The breach notification window is 72 hours.", "REFUTED")

            # 3. Swap to clinical study abstract
            _post_json(f"{base}/v1/cartridges/swap", {"path": str(c_study)})
            _check("Study Supported", "Vitamin D3 reduced winter infection incidence by 19 percent.", "SUPPORTED")
            _check("Study Missing Pediatric", "Study BR-204 recommends a 400 IU pediatric dosage for infants.", "NOT ENOUGH INFO")

            # 4. FAE evidence ablation: unplug all -> previously SUPPORTED claim flips to NEI
            _post_json(f"{base}/v1/cartridges/swap", {"path": ""})
            _check("FAE Ablated Study", "Vitamin D3 reduced winter infection incidence by 19 percent.", "NOT ENOUGH INFO")
        finally:
            srv.shutdown()
            mgr.close()

    passed = sum(1 for c in checks if c["ok"])
    return {
        "mode": "demo" if is_demo else "live",
        "passed": passed,
        "total": len(checks),
        "all_passed": passed == len(checks),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="demo://offline", help="OpenAI-compatible backend URL or demo://offline.")
    parser.add_argument("--model", default="cogcore-1.3")
    parser.add_argument("--json", action="store_true", help="Emit full JSON report.")
    args = parser.parse_args()

    res = run_claim_verification_audit(backend=args.backend, model=args.model)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        mode_note = (
            "routing & plumbing smoke test (deterministic heuristic verifier — NO LLM loaded)"
            if res["mode"] == "demo"
            else f"live LLM evaluation ({args.backend} / {args.model})"
        )
        print(f"\n=== 3-Way Claim Verification & FAE Audit ({res['passed']}/{res['total']} passed) ===")
        print(f"Mode: {mode_note}")
        if res["mode"] == "demo":
            print("Tip: pass --backend http://127.0.0.1:11434/v1 --model hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M for a real model audit.")
        for c in res["checks"]:
            badge = "PASS" if c["ok"] else "FAIL"
            print(f"  [{badge}] {c['step']:<24} | exp={c['expected']:<15} got={c['verdict']:<15} | {c['route']}")
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
