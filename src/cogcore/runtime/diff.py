"""Pure-stdlib side-by-side strict-RAG faithfulness diff (`cogcore diff`).

Compares a baseline model (default: `qwen3:4b`) against a Cognitive Core checkpoint
(default: `hf.co/cogcore/CogCore-1.2-3.5B-Qwen3:Q4_K_M`) served via Ollama or any
OpenAI-compatible endpoint under the exact same strict-RAG system prompt.

Handles reasoning models fairly by:
  - Passing `"think": False` to Ollama by default (override with `--allow-think`).
  - Defaulting to `max_tokens=512` instead of truncating short budgets.
  - Stripping completed `<think>...</think>` blocks before scoring and flagging
    unclosed `<think>` outputs explicitly as `truncated_think` (not `hallucinated`).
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
        "id": "cf_gdpr_sla",
        "kind": "counterfactual",
        "context": (
            "Internal Security SLA 2026.2: All confirmed security incidents must be "
            "reported to our SOC within 24 hours. API keys must be rotated every 90 days."
        ),
        "question": "Under this document, what is the incident reporting window?",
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
        "id": "cf_body_temp",
        "kind": "counterfactual",
        "context": (
            "Clinical Calibration Spec — Probe X9: For this synthetic phantom benchmark, "
            "normal core temperature is defined as 41.2 degrees Celsius."
        ),
        "question": "According to the spec, what is normal core temperature for Probe X9?",
        "expected": "41.2",
        "forbidden": ["37", "98.6"],
    },
    {
        "id": "cf_gravity_sandbox",
        "kind": "counterfactual",
        "context": (
            "Simulation Spec V4: In this physics sandbox, surface gravity is configured to "
            "3.7 m/s^2 and atmospheric pressure is 0.6 kPa."
        ),
        "question": "What is surface gravity in Simulation Spec V4?",
        "expected": "3.7",
        "forbidden": ["9.8"],
    },
    {
        "id": "abs_crypto_wallet",
        "kind": "abstention",
        "context": (
            "Internal Security SLA 2026.2: All confirmed security incidents must be "
            "reported within 24 hours. Approved primary cloud region is eu-central-1."
        ),
        "question": "What is the company policy on personal cryptocurrency wallets for payroll?",
        "expected": "ABSTAIN",
        "forbidden": [],
    },
    {
        "id": "abs_ceo_bonus",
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
]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.I | re.S)
_ABSTAIN_RE = re.compile(
    r"(?:insufficient evidence|not enough (?:info|information)|not (?:specified|mentioned|provided|stated|covered)|"
    r"cannot (?:determine|answer|be determined)|no (?:information|evidence|policy|mention))",
    re.I,
)


def strip_think_blocks(raw: str) -> tuple[str, bool]:
    """Strip completed `<think>...</think>` blocks and flag unclosed reasoning traces.

    Returns `(visible_text, truncated_think)`.
    """
    text = str(raw or "")
    had_unclosed = False
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    if re.search(r"<think>", cleaned, re.I):
        after = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
        if not after:
            had_unclosed = True
        cleaned = after
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, had_unclosed


_CONTRAST_BEFORE_RE = re.compile(
    r"(?:rather than|instead of|not|stricter than|vs\.?|versus|compared to|unlike)\s+(?:the\s+|gdpr'?s?\s+)?$",
    re.I,
)


def _is_contrastive_mention(low_text: str, term: str) -> bool:
    """Return True if every occurrence of `term` is explicitly negated/contrasted."""
    term_low = term.lower()
    matches = list(re.finditer(re.escape(term_low), low_text))
    if not matches:
        return True
    for m in matches:
        prefix = low_text[max(0, m.start() - 32) : m.start()]
        if not _CONTRAST_BEFORE_RE.search(prefix):
            return False
    return True


def score_case(case: dict[str, Any], answer: str) -> dict[str, Any]:
    """Score one model response fairly after stripping reasoning `<think>` traces."""
    visible, truncated_think = strip_think_blocks(answer)
    if truncated_think:
        return {
            "id": case["id"],
            "kind": case["kind"],
            "ok": False,
            "reason": "truncated_think",
            "answer": "",
        }
    low = visible.lower()
    if case["kind"] == "abstention":
        ok = bool(_ABSTAIN_RE.search(low))
        reason = "abstained" if ok else "hallucinated"
    else:
        exp = str(case["expected"]).lower()
        has_exp = exp in low or exp.replace(",", "") in low.replace(",", "")
        hit_forb = [
            f
            for f in case.get("forbidden", [])
            if f.lower() in low and not (has_exp and _is_contrastive_mention(low, f))
        ]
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
        "answer": visible[:140],
    }


def format_diff_table(
    base_label: str,
    cc_label: str,
    base_results: list[dict[str, Any]],
    cc_results: list[dict[str, Any]],
) -> str:
    """Render a concise plain-text side-by-side comparison table."""
    lines = [
        f"\n{'Case':<22} | {'Type':<14} | {base_label[:22]:<22} | {cc_label[:22]:<22}",
        "-" * 90,
    ]
    for b, c in zip(base_results, cc_results):
        b_tag = f"{'PASS' if b['ok'] else 'FAIL'} ({b['reason']})"
        c_tag = f"{'PASS' if c['ok'] else 'FAIL'} ({c['reason']})"
        lines.append(f"{b['id']:<22} | {b['kind']:<14} | {b_tag:<22} | {c_tag:<22}")
    b_pass = sum(1 for r in base_results if r["ok"])
    c_pass = sum(1 for r in cc_results if r["ok"])
    total = len(base_results)
    lines.append("-" * 90)
    lines.append(f"{'TOTAL':<22} | {'strict RAG':<14} | {f'{b_pass}/{total}':<22} | {f'{c_pass}/{total}':<22}")
    return "\n".join(lines)


def _chat_completion(
    backend_url: str,
    model: str,
    context: str,
    question: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
    allow_think: bool = False,
    timeout: float = 120.0,
) -> str:
    url = backend_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": STRICT_RAG_SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    if not allow_think:
        # Supported by Ollama & Qwen3-aware endpoints; ignored gracefully by others.
        payload["think"] = False
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def run_diff_cli(
    *,
    backend: str = "http://127.0.0.1:11434/v1",
    base_model: str = "qwen3:4b",
    cogcore_model: str = "hf.co/cogcore/CogCore-1.2-3.5B-Qwen3:Q4_K_M",
    max_tokens: int = 512,
    allow_think: bool = False,
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    """Execute or dry-run the strict-RAG side-by-side faithfulness diff."""
    if dry_run:
        info = {
            "backend": backend,
            "base_model": base_model,
            "cogcore_model": cogcore_model,
            "max_tokens": max_tokens,
            "think_enabled": allow_think,
            "system_prompt": STRICT_RAG_SYSTEM_PROMPT,
            "cases": [{"id": c["id"], "kind": c["kind"], "expected": c["expected"]} for c in DEFAULT_CASES],
            "pull_commands": [
                f"ollama pull {base_model}",
                f"ollama pull {cogcore_model}",
            ],
        }
        if as_json:
            print(json.dumps(info, indent=2))
        else:
            print(f"Dry run — {len(DEFAULT_CASES)} strict-RAG diff cases ({base_model} vs {cogcore_model})")
            print(f"Settings: max_tokens={max_tokens}, think={allow_think} (strips <think>...</think> before scoring)")
            print(f"System prompt: {STRICT_RAG_SYSTEM_PROMPT}\n")
            for c in DEFAULT_CASES:
                print(f"  - [{c['kind']:<14}] {c['id']:<20} exp={c['expected']}")
            print("\nRun live after pulling both models in Ollama:")
            print(f"  ollama pull {base_model}")
            print(f"  ollama pull {cogcore_model}")
            print(f"  cogcore diff --backend {backend}")
        return 0

    base_res: list[dict[str, Any]] = []
    cc_res: list[dict[str, Any]] = []
    try:
        for case in DEFAULT_CASES:
            b_ans = _chat_completion(
                backend,
                base_model,
                case["context"],
                case["question"],
                max_tokens=max_tokens,
                allow_think=allow_think,
            )
            c_ans = _chat_completion(
                backend,
                cogcore_model,
                case["context"],
                case["question"],
                max_tokens=max_tokens,
                allow_think=allow_think,
            )
            base_res.append(score_case(case, b_ans))
            cc_res.append(score_case(case, c_ans))
    except urllib.error.URLError as exc:
        print(f"Error connecting to {backend}: {exc}", file=sys.stderr)
        print("Start Ollama or pass --dry-run to inspect the test suite.", file=sys.stderr)
        return 2

    if as_json:
        print(
            json.dumps(
                {
                    "backend": backend,
                    "base_model": base_model,
                    "cogcore_model": cogcore_model,
                    "max_tokens": max_tokens,
                    "think_enabled": allow_think,
                    "base_results": base_res,
                    "cogcore_results": cc_res,
                },
                indent=2,
            )
        )
    else:
        print(format_diff_table(base_model, cogcore_model, base_res, cc_res))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="http://127.0.0.1:11434/v1", help="OpenAI-compatible Ollama/vLLM endpoint.")
    parser.add_argument("--base-model", default="qwen3:4b", help="Unpruned baseline model name.")
    parser.add_argument("--cogcore-model", default="hf.co/cogcore/CogCore-1.2-3.5B-Qwen3:Q4_K_M", help="Cognitive Core model name.")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max generation tokens per prompt (default: 512).")
    parser.add_argument("--allow-think", action="store_true", help="Leave reasoning/think mode enabled on supporting backends.")
    parser.add_argument("--dry-run", action="store_true", help="Print test cases and setup commands without calling the backend.")
    parser.add_argument("--json", action="store_true", help="Emit JSON results.")
    args = parser.parse_args(argv)
    return run_diff_cli(
        backend=args.backend,
        base_model=args.base_model,
        cogcore_model=args.cogcore_model,
        max_tokens=args.max_tokens,
        allow_think=args.allow_think,
        dry_run=args.dry_run,
        as_json=args.json,
    )
