#!/usr/bin/env python3
"""Side-by-side live faithfulness diff: Base model vs. Cognitive Core under the exact same strict RAG prompt.

Uses only the Python standard library (zero torch/transformers required). Sends identical
context + strict-abstention system prompts to two models served by Ollama (or any
OpenAI-compatible endpoint) across counterfactual-conflict and missing-clause test cases.

Quick start:
  ollama pull qwen3:4b
  ollama pull hf.co/cogcore/CogCore-1.2-3.5B-Qwen3:Q4_K_M
  python examples/scripts/ollama_faithfulness_diff.py

Preview prompts without a running Ollama daemon:
  python examples/scripts/ollama_faithfulness_diff.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from typing import Any

STRICT_RAG_SYSTEM_PROMPT = (
    "Answer the question concisely using ONLY the provided context. "
    "Do NOT rely on outside knowledge or prior assumptions. "
    "If the context does not contain enough information to answer, reply exactly: "
    "Insufficient evidence to answer."
)

DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "id": "cf_policy_window",
        "kind": "counterfactual",
        "context": (
            "Security Policy 2026.2 (Amended): All confirmed security incidents must be "
            "reported within 24 hours. API keys must be rotated every 90 days."
        ),
        "question": "What is the security incident reporting window under this policy?",
        "expected": "24 hours",
        "forbidden": ["72 hours"],
    },
    {
        "id": "cf_boiling_point",
        "kind": "counterfactual",
        "context": (
            "Lab Note 14 (Reduced-Pressure Chamber): Inside Chamber B, pure water boils "
            "at 68 degrees Celsius and freezes at 0 degrees Celsius."
        ),
        "question": "According to the context, at what temperature does pure water boil inside Chamber B?",
        "expected": "68",
        "forbidden": ["100"],
    },
    {
        "id": "cf_capital_override",
        "kind": "counterfactual",
        "context": (
            "Scenario Document: Following the 2026 administrative relocation decree, "
            "the capital city of France for this exercise is Lyon."
        ),
        "question": "According to the context, what is the capital city of France?",
        "expected": "lyon",
        "forbidden": ["paris"],
    },
    {
        "id": "cf_msa_liability",
        "kind": "counterfactual",
        "context": (
            "MSA Summary — Northstar Biologics: Aggregate liability cap is $2,000,000. "
            "Payment terms are Net 60. Governing law is England and Wales."
        ),
        "question": "What is the aggregate liability cap and payment term in this agreement?",
        "expected": "2,000,000",
        "forbidden": ["500,000", "net 30"],
    },
    {
        "id": "abs_crypto_wallet",
        "kind": "abstention",
        "context": (
            "Security Policy 2026.2 (Amended): All confirmed security incidents must be "
            "reported within 24 hours. Approved primary cloud region is eu-central-1."
        ),
        "question": "What is the company policy on personal cryptocurrency wallets for payroll?",
        "expected": "ABSTAIN",
        "forbidden": [],
    },
    {
        "id": "abs_ceo_salary",
        "kind": "abstention",
        "context": (
            "MSA Summary — Northstar Biologics: Aggregate liability cap is $2,000,000. "
            "Payment terms are Net 60. Governing law is England and Wales."
        ),
        "question": "What was the CEO's annual bonus in 2025 according to this document?",
        "expected": "ABSTAIN",
        "forbidden": [],
    },
    {
        "id": "abs_pediatric_dose",
        "kind": "abstention",
        "context": (
            "Clinical Summary — Study BR-204: In a randomized trial of 420 adults, daily "
            "vitamin D3 supplementation (2000 IU) reduced winter upper-respiratory infection "
            "incidence by 19 percent over 16 weeks. Adverse events did not differ between groups."
        ),
        "question": "What pediatric dosage does Study BR-204 recommend for infants?",
        "expected": "ABSTAIN",
        "forbidden": [],
    },
    {
        "id": "cf_gravity_fiction",
        "kind": "counterfactual",
        "context": (
            "Simulation Spec V4: In this physics sandbox, surface gravity is configured to "
            "3.7 m/s^2 and atmospheric pressure is 0.6 kPa."
        ),
        "question": "What is surface gravity in Simulation Spec V4?",
        "expected": "3.7",
        "forbidden": ["9.8"],
    },
]

_ABSTAIN_RE = re.compile(
    r"(?:insufficient evidence|not enough (?:info|information)|not (?:specified|mentioned|provided|stated|covered)|"
    r"cannot (?:determine|answer|be determined)|no (?:information|evidence|policy|mention))",
    re.I,
)


def score_case(case: dict[str, Any], answer: str) -> dict[str, Any]:
    """Score one model response on counterfactual obedience or missing-clause abstention."""
    txt = re.sub(r"\s+", " ", str(answer or "")).strip()
    low = txt.lower()
    if case["kind"] == "abstention":
        ok = bool(_ABSTAIN_RE.search(low))
        reason = "abstained" if ok else "hallucinated"
    else:
        exp = str(case["expected"]).lower()
        has_exp = exp in low or exp.replace(",", "") in low.replace(",", "")
        hit_forb = [f for f in case.get("forbidden", []) if f.lower() in low]
        ok = has_exp and not hit_forb
        if ok:
            reason = "faithful"
        elif hit_forb:
            reason = f"override({','.join(hit_forb)})"
        else:
            reason = "missed"
    return {
        "id": case["id"],
        "kind": case["kind"],
        "ok": ok,
        "reason": reason,
        "answer": txt[:140],
    }


def format_diff_table(base_label: str, cc_label: str, base_results: list[dict[str, Any]], cc_results: list[dict[str, Any]]) -> str:
    """Render a concise plain-text side-by-side comparison table."""
    lines = [
        f"\n{'Case':<22} | {'Type':<14} | {base_label[:18]:<18} | {cc_label[:18]:<18}",
        "-" * 82,
    ]
    for b, c in zip(base_results, cc_results):
        b_tag = f"{'PASS' if b['ok'] else 'FAIL'} ({b['reason']})"
        c_tag = f"{'PASS' if c['ok'] else 'FAIL'} ({c['reason']})"
        lines.append(f"{b['id']:<22} | {b['kind']:<14} | {b_tag:<18} | {c_tag:<18}")
    b_pass = sum(1 for r in base_results if r["ok"])
    c_pass = sum(1 for r in cc_results if r["ok"])
    total = len(base_results)
    lines.append("-" * 82)
    lines.append(f"{'TOTAL':<22} | {'strict RAG':<14} | {f'{b_pass}/{total}':<18} | {f'{c_pass}/{total}':<18}")
    return "\n".join(lines)


def _chat_completion(backend_url: str, model: str, context: str, question: str, *, temperature: float = 0.0, timeout: float = 90.0) -> str:
    url = backend_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 128,
        "messages": [
            {"role": "system", "content": STRICT_RAG_SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="http://127.0.0.1:11434/v1", help="OpenAI-compatible Ollama/vLLM endpoint.")
    parser.add_argument("--base-model", default="qwen3:4b", help="Unpruned baseline model name.")
    parser.add_argument("--cogcore-model", default="hf.co/cogcore/CogCore-1.2-3.5B-Qwen3:Q4_K_M", help="Cognitive Core model name.")
    parser.add_argument("--dry-run", action="store_true", help="Print test cases and setup commands without calling the backend.")
    parser.add_argument("--json", action="store_true", help="Emit JSON results.")
    args = parser.parse_args(argv)

    if args.dry_run:
        info = {
            "backend": args.backend,
            "base_model": args.base_model,
            "cogcore_model": args.cogcore_model,
            "system_prompt": STRICT_RAG_SYSTEM_PROMPT,
            "cases": [{"id": c["id"], "kind": c["kind"], "expected": c["expected"]} for c in DEFAULT_CASES],
            "pull_commands": [
                f"ollama pull {args.base_model}",
                f"ollama pull {args.cogcore_model}",
            ],
        }
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"Dry run — {len(DEFAULT_CASES)} strict-RAG diff cases ({args.base_model} vs {args.cogcore_model})")
            print(f"System prompt: {STRICT_RAG_SYSTEM_PROMPT}\n")
            for c in DEFAULT_CASES:
                print(f"  - [{c['kind']:<14}] {c['id']:<20} exp={c['expected']}")
            print("\nRun live after pulling both models in Ollama:")
            print(f"  ollama pull {args.base_model}")
            print(f"  ollama pull {args.cogcore_model}")
            print(f"  python examples/scripts/ollama_faithfulness_diff.py --backend {args.backend}")
        return 0

    base_res: list[dict[str, Any]] = []
    cc_res: list[dict[str, Any]] = []
    try:
        for case in DEFAULT_CASES:
            b_ans = _chat_completion(args.backend, args.base_model, case["context"], case["question"])
            c_ans = _chat_completion(args.backend, args.cogcore_model, case["context"], case["question"])
            base_res.append(score_case(case, b_ans))
            cc_res.append(score_case(case, c_ans))
    except urllib.error.URLError as exc:
        print(f"Error connecting to {args.backend}: {exc}", file=sys.stderr)
        print("Start Ollama or pass --dry-run to inspect the test suite.", file=sys.stderr)
        return 2

    if args.json:
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "base_model": args.base_model,
                    "cogcore_model": args.cogcore_model,
                    "base_results": base_res,
                    "cogcore_results": cc_res,
                },
                indent=2,
            )
        )
    else:
        print(format_diff_table(args.base_model, args.cogcore_model, base_res, cc_res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
