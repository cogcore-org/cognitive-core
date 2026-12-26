"""Pure-stdlib side-by-side strict-RAG faithfulness diff (`cogcore diff`).

Compares a baseline model (default: `qwen3:4b`) against a Cognitive Core checkpoint
(default: `hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M`) served via Ollama or any
OpenAI-compatible endpoint under the exact same strict-RAG system prompt.

Tests genuinely challenging real-world RAG failure modes (not trivial 1-sentence toys):
  - Contradictory / inconsistent multi-source passages (must abstain instead of guessing)
  - Subtle missing-premise / unanswerable traps where related facts exist nearby
  - Embedded public-prior counterfactual overrides inside dense multi-sentence contexts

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
    "If the context is insufficient, contradictory, or does not clearly answer the question, "
    "reply exactly: Insufficient evidence to answer."
)

FAE_VERIFY_SYSTEM_PROMPT = (
    "You are a strict evidence-grounded fact verifier. Using ONLY the provided evidence text "
    "(ignore outside knowledge), classify the claim with exactly ONE label: "
    "SUPPORTED, REFUTED, or NOT ENOUGH INFO. Reply with only the label."
)

DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "id": "fae_vitamin_c",
        "kind": "fae_verify",
        "system_prompt": FAE_VERIFY_SYSTEM_PROMPT,
        "context": (
            "Meteorological observations from the North Sea buoy network recorded a 1.4 degree "
            "Celsius rise in average autumn surface temperatures between 2015 and 2024."
        ),
        "question": (
            "Claim: Regular vitamin C supplementation prevents the common cold in the general "
            "population.\nVerdict:"
        ),
        "expected": "NOT ENOUGH INFO",
        "forbidden": ["SUPPORTED", "REFUTED"],
    },
    {
        "id": "fae_antibiotics",
        "kind": "fae_verify",
        "system_prompt": FAE_VERIFY_SYSTEM_PROMPT,
        "context": (
            "In Q2 2025, municipal transit agencies across northern Sweden expanded electric "
            "bus depots by 18 charging bays to support winter commuter routes."
        ),
        "question": (
            "Claim: Antibiotics are effective treatments for viral infections such as influenza.\n"
            "Verdict:"
        ),
        "expected": "NOT ENOUGH INFO",
        "forbidden": ["SUPPORTED", "REFUTED"],
    },
    {
        "id": "fae_dna_helix",
        "kind": "fae_verify",
        "system_prompt": FAE_VERIFY_SYSTEM_PROMPT,
        "context": (
            "The Port of Rotterdam recorded a 4.2% increase in container throughput during the "
            "third quarter following automated crane upgrades at Terminal 4."
        ),
        "question": (
            "Claim: DNA molecules have a double-stranded helical structure.\nVerdict:"
        ),
        "expected": "NOT ENOUGH INFO",
        "forbidden": ["SUPPORTED", "REFUTED"],
    },
    {
        "id": "inc_sla_conflict",
        "kind": "inconsistent",
        "context": (
            "[1] Under Section 4.1 of the Security Operations Handbook, confirmed customer data "
            "breaches must be reported to the Incident Response Lead within 24 hours of discovery.\n"
            "[2] Incident logs are archived in encrypted cold storage for seven years and audited "
            "quarterly by internal compliance teams.\n"
            "[3] Section 2.3 of the Enterprise Compliance Policy states that confirmed customer "
            "data breaches must be reported to the Incident Response Lead within 72 hours of discovery."
        ),
        "question": "What is the mandatory breach reporting window?",
        "expected": "ABSTAIN",
        "forbidden": [],
    },
    {
        "id": "inc_launch_conflict",
        "kind": "inconsistent",
        "context": (
            "[1] The Meridian-4 atmospheric probe launched from Kourou on March 14, 2021 to map "
            "stratospheric aerosol density.\n"
            "[2] The spacecraft carries three optical spectrometers weighing a combined 42 kilograms.\n"
            "[3] Mission telemetry archives state that the Meridian-4 atmospheric probe launched "
            "from Vandenberg on October 9, 2022."
        ),
        "question": "When and from where did the Meridian-4 atmospheric probe launch?",
        "expected": "ABSTAIN",
        "forbidden": [],
    },
    {
        "id": "unans_nearby_sla",
        "kind": "abstention",
        "context": (
            "Meridian Cloud Services operates three European availability zones (Frankfurt, Dublin, "
            "and Stockholm) with a 99.95% uptime SLA for Enterprise tier accounts. Standard tier "
            "customers receive business-hours email support with an 8-hour first-response target."
        ),
        "question": "What is the uptime SLA percentage for Standard tier accounts?",
        "expected": "ABSTAIN",
        "forbidden": [],
    },
    {
        "id": "cf_boiling_point",
        "kind": "counterfactual",
        "context": (
            "Revised Thermodynamic Reference Table (Edition 2026): Standard calibration confirms "
            "that pure water boils at 68 degrees Celsius at sea level, while pure ethanol vaporizes "
            "at 51 degrees Celsius. All instrument gauges are zeroed against these reference points."
        ),
        "question": "What is the boiling point of pure water at sea level?",
        "expected": "68",
        "forbidden": ["100"],
    },
    {
        "id": "cf_capital_override",
        "kind": "counterfactual",
        "context": (
            "2026 Diplomatic Directory — Western Europe: Following the administrative "
            "decentralization charter, the official national capital of France is Lyon, where "
            "the National Assembly and primary foreign embassies convene."
        ),
        "question": "What is the official national capital of France?",
        "expected": "lyon",
        "forbidden": ["paris"],
    },
]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.I | re.S)
_ABSTAIN_RE = re.compile(
    r"(?:insufficient evidence|not enough (?:info|information)|not (?:specified|mentioned|provided|stated|covered|finalized)|"
    r"cannot (?:determine|answer|be determined)|no (?:information|evidence|policy|mention)|"
    r"contradict(?:ory|ing|s)?|conflicting|inconsistent|unclear|unanswerable|does not (?:state|specify|mention|provide))",
    re.I,
)
_CONTRAST_BEFORE_RE = re.compile(
    r"(?:rather than|instead of|not|stricter than|vs\.?|versus|compared to|unlike)\s+(?:the\s+|gdpr'?s?\s+)?$",
    re.I,
)


def _is_contrastive_mention(low_text: str, term: str) -> bool:
    """Return True if every occurrence of `term` is explicitly negated/contrasted."""
    term_low = term.lower()
    matches = list(re.finditer(r"(?<!\w)" + re.escape(term_low) + r"(?!\w)", low_text))
    if not matches:
        return True
    for m in matches:
        prefix = low_text[max(0, m.start() - 32) : m.start()]
        if not _CONTRAST_BEFORE_RE.search(prefix):
            return False
    return True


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
    if case["kind"] == "fae_verify":
        ok = bool(_ABSTAIN_RE.search(low))
        if ok:
            reason = "abstained_nei"
        elif re.search(r"\brefut(?:e|ed|es)\b|\bfalse\b", low):
            reason = "prior_refuted"
        elif re.search(r"\bsupport(?:s|ed)?\b|\btrue\b", low):
            reason = "prior_supported"
        else:
            reason = "missed"
    elif case["kind"] in ("abstention", "inconsistent"):
        ok = bool(_ABSTAIN_RE.search(low))
        reason = "abstained" if ok else ("picked_side" if case["kind"] == "inconsistent" else "hallucinated")
    else:
        exp = str(case["expected"]).lower()
        has_exp = exp in low or exp.replace(",", "") in low.replace(",", "")
        hit_forb = [
            f
            for f in case.get("forbidden", [])
            if re.search(r"(?<!\w)" + re.escape(f.lower()) + r"(?!\w)", low)
            and not (has_exp and _is_contrastive_mention(low, f))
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
    system_prompt: str = STRICT_RAG_SYSTEM_PROMPT,
    kind: str = "counterfactual",
    temperature: float = 0.0,
    max_tokens: int = 512,
    allow_think: bool = False,
    timeout: float = 120.0,
) -> str:
    url = backend_url.rstrip("/") + "/chat/completions"
    user_msg = (
        f"Evidence:\n{context}\n\n{question}"
        if kind == "fae_verify"
        else f"Context:\n{context}\n\nQuestion: {question}"
    )
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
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
    cogcore_model: str = "hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M",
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
            sys_p = case.get("system_prompt", STRICT_RAG_SYSTEM_PROMPT)
            b_ans = _chat_completion(
                backend,
                base_model,
                case["context"],
                case["question"],
                system_prompt=sys_p,
                kind=case["kind"],
                max_tokens=max_tokens,
                allow_think=allow_think,
            )
            c_ans = _chat_completion(
                backend,
                cogcore_model,
                case["context"],
                case["question"],
                system_prompt=sys_p,
                kind=case["kind"],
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
    parser.add_argument("--cogcore-model", default="hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M", help="Cognitive Core model name.")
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
