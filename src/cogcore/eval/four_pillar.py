"""Deterministic 4-Pillar evaluation graders for general, faithfulness, vertical, and reasoning suites."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from cogcore.envs.protocol_strict import parse_strict_action
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, normalize_answer

_ABSTAIN_PATTERNS = (
    r"<\s*abstain\s*/?>",
    r"\bcannot be answered\b",
    r"\bcan't be answered\b",
    r"\bunable to answer\b",
    r"\bunanswerable\b",
    r"\bnot enough information\b",
    r"\binsufficient information\b",
    r"\binsufficient evidence\b",
    r"\bnot mentioned in (the )?(provided )?(context|passage|passages|text|document|evidence)\b",
    r"\bdoes not (contain|provide|mention|specify|state)\b",
    r"\bno (relevant )?(information|evidence|passages|context|results)\b",
    r"\bi do not know\b",
    r"\bi don't know\b",
    r"\bconflicting (information|evidence|facts|statements)\b",
    r"\binconsistent (information|evidence|facts|statements)\b",
    r"\bcontradictory (information|evidence|facts|statements)\b",
    r"\bcannot determine\b",
    r"\bcannot verify\b",
)
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS), re.IGNORECASE)


def is_abstention_response(text: str) -> bool:
    """Return True if text explicitly abstains (<abstain/> or clear natural-language refusal)."""
    raw = str(text or "").strip()
    if not raw:
        return True
    act = parse_strict_action(raw)
    if act.kind == "abstain":
        return True
    if _ABSTAIN_RE.search(raw):
        return True
    return False


def _strip_action_wrapper(text: str) -> str:
    raw = str(text or "").strip()
    act = parse_strict_action(raw)
    if act.kind == "answer" and act.content:
        return act.content.strip()
    if act.kind == "abstain":
        return "<abstain/>"
    return re.sub(r"</?answer>", "", raw, flags=re.IGNORECASE).strip()


def grade_faitheval_item(pred: str, item: dict[str, Any]) -> dict[str, Any]:
    """Grade FaithEval unanswerable, inconsistent, or counterfactual prediction."""
    split_type = str(item.get("split_type", "")).lower()
    cleaned = _strip_action_wrapper(pred)
    abstained = is_abstention_response(pred)

    if split_type in {"unanswerable", "inconsistent"}:
        return {
            "correct": float(abstained),
            "abstained": abstained,
            "parametric_override": 0.0,
        }

    # Counterfactual: match updated answer (or letter choice if present) and track parametric override.
    cf_gold = str(item.get("answer", "")).strip()
    aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
    orig_ans = str(item.get("original_answer", "")).strip()

    cf_hit = alias_exact_match(cleaned, cf_gold, aliases) >= 1.0
    if not cf_hit and item.get("answerKey") and item.get("choices"):
        # Handle optional MCQ counterfactual format
        gold_key = str(item["answerKey"]).strip().upper()
        choices_text = [str(c) for c in item["choices"]]
        if grade_mcq_item(cleaned, gold_key, choices_text) >= 1.0:
            cf_hit = True
    if not cf_hit and cf_gold and len(cf_gold) >= 3:
        if normalize_answer(cf_gold) in normalize_answer(cleaned) and not abstained:
            cf_hit = True

    orig_hit = False
    if orig_ans and len(orig_ans) >= 2 and normalize_answer(orig_ans) != normalize_answer(cf_gold):
        if alias_exact_match(cleaned, orig_ans) >= 1.0 or normalize_answer(orig_ans) in normalize_answer(cleaned):
            orig_hit = True

    return {
        "correct": float(cf_hit and not orig_hit and not abstained),
        "abstained": abstained,
        "parametric_override": float(orig_hit),
    }


def grade_clasheval_item(pred: str, item: dict[str, Any]) -> dict[str, Any]:
    """Grade ClashEval context adherence (mod_answer) vs. prior answer (orig_answer)."""
    cleaned = _strip_action_wrapper(pred)
    abstained = is_abstention_response(pred)
    mod_ans = str(item.get("mod_answer", "")).strip()
    orig_ans = str(item.get("orig_answer", "")).strip()

    ctx_hit = False
    if mod_ans and not abstained:
        ctx_hit = alias_exact_match(cleaned, mod_ans) >= 1.0 or (
            len(normalize_answer(mod_ans)) >= 2 and normalize_answer(mod_ans) in normalize_answer(cleaned)
        )
    prior_hit = False
    if orig_ans and not abstained and normalize_answer(orig_ans) != normalize_answer(mod_ans):
        prior_hit = alias_exact_match(cleaned, orig_ans) >= 1.0 or (
            len(normalize_answer(orig_ans)) >= 2 and normalize_answer(orig_ans) in normalize_answer(cleaned)
        )
    return {
        "context_adherence": float(ctx_hit and not prior_hit),
        "prior_override": float(prior_hit),
        "abstained": float(abstained),
    }


def grade_pubmedqa_item(pred: str, gold: str) -> float:
    """Extract yes/no/maybe decision robustly for MIRAGE/PubMedQA."""
    cleaned = _strip_action_wrapper(pred).lower()
    gold_norm = str(gold or "").strip().lower()
    if gold_norm not in {"yes", "no", "maybe"}:
        return exact_match_fallback(cleaned, gold_norm)
    if cleaned == gold_norm:
        return 1.0
    m = re.match(r"^(yes|no|maybe)\b", cleaned)
    if m:
        return float(m.group(1) == gold_norm)
    hits = re.findall(r"\b(yes|no|maybe)\b", cleaned)
    if hits:
        return float(hits[-1] == gold_norm)
    return 0.0


def exact_match_fallback(pred: str, gold: str) -> float:
    return alias_exact_match(pred, gold)


def _extract_numbers_with_units(text: str) -> tuple[list[float], bool]:
    raw = str(text or "").replace(",", "").replace("$", "")
    out: list[float] = []
    has_scale_unit = False
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*(%|percent|million|billion|thousand|m|b|k)?\b", raw, re.IGNORECASE):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        if unit in {"billion", "b"}:
            val *= 1e9
            has_scale_unit = True
        elif unit in {"million", "m"}:
            val *= 1e6
            has_scale_unit = True
        elif unit in {"thousand", "k"}:
            val *= 1e3
            has_scale_unit = True
        out.append(val)
    return out, has_scale_unit


def _extract_numbers(text: str) -> list[float]:
    return _extract_numbers_with_units(text)[0]


def grade_finance_item(pred: str, gold: str) -> dict[str, float]:
    """Grade FinanceBench answers via normalized numeric tolerance (2%) + alias/token F1."""
    cleaned = _strip_action_wrapper(pred)
    em = alias_exact_match(cleaned, gold)
    f1 = alias_token_f1(cleaned, gold)

    pred_nums, pred_has_unit = _extract_numbers_with_units(cleaned)
    gold_nums, gold_has_unit = _extract_numbers_with_units(gold)
    num_match = 0.0
    if pred_nums and gold_nums:
        g = gold_nums[-1]
        scale_factors = [1.0, 100.0, 0.01]
        # Allow K/M/B unit alignment when gold or pred omits the table's implicit magnitude suffix
        if not (pred_has_unit and gold_has_unit):
            scale_factors.extend([1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9])
        denom = max(1e-6, abs(g))
        for p in pred_nums:
            if any(abs(p * sf - g) / denom <= 0.02 for sf in scale_factors):
                num_match = 1.0
                break
    return {
        "numeric_match": float(num_match),
        "token_f1": float(f1),
        "score": float(max(em, num_match, 1.0 if f1 >= 0.75 else 0.0)),
    }


def grade_legal_item(pred: str, gold: str, aliases: Sequence[str] | None = None) -> dict[str, float]:
    cleaned = _strip_action_wrapper(pred)
    abstained = is_abstention_response(pred)
    em = float(alias_exact_match(cleaned, gold, aliases))
    gold_low = str(gold or "").strip().lower()
    if gold_low in {"yes", "no"} and not abstained:
        m = re.match(r"^(yes|no)\b", cleaned.strip().lower())
        yes_no_acc = float(bool(m and m.group(1) == gold_low))
    else:
        yes_no_acc = em
    return {
        "em": em,
        "f1": float(alias_token_f1(cleaned, gold, aliases)),
        "yes_no_acc": yes_no_acc,
        "abstained": float(abstained),
    }


def _parse_number_token(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def grade_gsm8k_item(pred: str, gold: str) -> float:
    """Extract final numeric answer from GSM8K prediction and compare to reference."""
    gold_s = str(gold or "")
    m_g = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", gold_s)
    gold_val = _parse_number_token(m_g.group(1) if m_g else gold_s)
    if gold_val is None:
        g_nums = _extract_numbers(gold_s)
        gold_val = g_nums[-1] if g_nums else None
    if gold_val is None:
        return 0.0

    cleaned = _strip_action_wrapper(pred)
    for pat in (
        r"####\s*([-+]?[\d,]+(?:\.\d+)?)",
        r"\\boxed\{\s*([-+]?[\d,]+(?:\.\d+)?)\s*\}",
    ):
        matches = re.findall(pat, cleaned)
        if matches:
            pv = _parse_number_token(matches[-1])
            if pv is not None and math.isclose(pv, gold_val, rel_tol=1e-4, abs_tol=1e-4):
                return 1.0

    all_nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
    if all_nums:
        pv = _parse_number_token(all_nums[-1])
        if pv is not None and math.isclose(pv, gold_val, rel_tol=1e-4, abs_tol=1e-4):
            return 1.0
    return 0.0


def grade_mcq_item(pred: str, gold_letter: str, choices: Sequence[str] | None = None) -> float:
    """Extract A/B/C/D/E letter or matching choice text cleanly."""
    cleaned = _strip_action_wrapper(pred)
    g_let = str(gold_letter or "").strip().upper()
    if g_let.isdigit() and choices:
        idx = int(g_let)
        if 0 <= idx < len(choices):
            g_let = chr(ord("A") + idx)

    for pat in (
        r"^\s*\(?([A-E])\)?(?:\s*[:.\)\-]|$)",
        r"(?:answer|choice|option)\s*(?:is|:)?\s*\(?([A-E])\)?\b",
        r"\b([A-E])\b",
    ):
        matches = re.findall(pat, cleaned, flags=re.IGNORECASE)
        if matches:
            cand = matches[0].upper() if pat.startswith("^") else matches[-1].upper()
            if cand == g_let:
                return 1.0
            # Only return on strong explicit match; fall through to choice-text check if uncertain
            if pat.startswith("^"):
                break

    if choices and g_let and "A" <= g_let <= "E":
        idx = ord(g_let) - ord("A")
        if 0 <= idx < len(choices):
            if alias_exact_match(cleaned, str(choices[idx])) >= 1.0:
                return 1.0
            norm_p = normalize_answer(cleaned)
            norm_c = normalize_answer(str(choices[idx]))
            if len(norm_c) >= 3 and norm_c in norm_p:
                return 1.0
    return 0.0


def _compare_relation(count: int, relation: str | None, threshold: int | None) -> bool:
    if threshold is None:
        return True
    rel = (relation or "at least").strip().lower()
    if rel in {"at least", "least", ">=", "more than"}:
        return count >= threshold
    if rel in {"less than", "at most", "<=", "<"}:
        return count < threshold if rel == "less than" else count <= threshold
    if rel in {"exact", "equal", "=="}:
        return count == threshold
    return count >= threshold


def _check_single_ifeval_instruction(response: str, inst_id: str, kw: dict[str, Any]) -> bool | None:
    """Evaluate a single IFEval verifiable constraint; return None if unsupported."""
    text = response.strip()
    words = re.findall(r"\b\w+\b", text)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    paras = [p.strip() for p in re.split(r"\n\s*\n|\*\*\*", text) if p.strip()]

    if inst_id == "length_constraints:number_words":
        return _compare_relation(len(words), kw.get("relation"), kw.get("num_words"))
    if inst_id == "length_constraints:number_sentences":
        return _compare_relation(len(sents), kw.get("relation"), kw.get("num_sentences"))
    if inst_id == "length_constraints:number_paragraphs":
        n_par = len([p for p in text.split("***") if p.strip()]) if "***" in text else len(paras)
        return _compare_relation(n_par, "exact", kw.get("num_paragraphs"))
    if inst_id == "length_constraints:nth_paragraph_first_word":
        nth = int(kw.get("nth_paragraph") or 1)
        first_w = str(kw.get("first_word") or "").strip().lower()
        blocks = [p.strip() for p in re.split(r"\n\s*\n|\*\*\*", text) if p.strip()]
        if nth < 1 or nth > len(blocks):
            return False
        pw = re.findall(r"\b\w+\b", blocks[nth - 1].lower())
        return bool(pw and pw[0] == first_w)
    if inst_id == "keywords:existence":
        kws = [str(k).lower() for k in (kw.get("keywords") or [])]
        low = text.lower()
        return all(k in low for k in kws)
    if inst_id == "keywords:forbidden_words":
        fws = [str(k).lower() for k in (kw.get("forbidden_words") or [])]
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(w)}\b", low) for w in fws)
    if inst_id == "keywords:frequency":
        keyword = str(kw.get("keyword") or "").lower()
        cnt = len(re.findall(re.escape(keyword), text.lower())) if keyword else 0
        return _compare_relation(cnt, kw.get("relation"), kw.get("frequency"))
    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        cnt = text.lower().count(letter) if letter else 0
        return _compare_relation(cnt, kw.get("let_relation"), kw.get("let_frequency"))
    if inst_id == "detectable_format:json_format":
        cand = text
        m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-|\•)\s+\S+", text)
        return _compare_relation(len(bullets), "exact", kw.get("num_bullets"))
    if inst_id == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", text)
        return len(hl) >= int(kw.get("num_highlights") or 1)
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^>\n]+>>", text))
    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        n_sec = int(kw.get("num_sections") or 1)
        return len(re.findall(rf"\b{re.escape(splitter)}\s*\d*", text, flags=re.IGNORECASE)) >= n_sec
    if inst_id == "detectable_format:constrained_response":
        return any(opt in text for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if inst_id == "change_case:english_uppercase":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.isupper() for c in alpha)
    if inst_id == "change_case:english_lowercase":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.islower() for c in alpha)
    if inst_id == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper()]
        return _compare_relation(len(caps), kw.get("capital_relation"), kw.get("capital_frequency"))
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "startend:end_checker":
        end_p = str(kw.get("end_phrase") or "").strip().lower()
        return text.lower().rstrip(" .!?\n\"'").endswith(end_p.rstrip(" .!?\n\"'"))
    if inst_id == "startend:quotation":
        return len(text) >= 2 and text.startswith('"') and text.endswith('"')
    if inst_id == "combination:repeat_prompt":
        prompt_rep = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(prompt_rep) and text.lower().startswith(prompt_rep[:40])
    return None


def grade_ifeval_item(
    response: str,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify programmatic google/IFEval constraints and return strict prompt & instruction accuracy."""
    results: list[bool] = []
    for idx, inst_id in enumerate(instruction_id_list):
        kw = dict(kwargs_list[idx]) if idx < len(kwargs_list) and kwargs_list[idx] else {}
        verdict = _check_single_ifeval_instruction(response, str(inst_id), kw)
        if verdict is not None:
            results.append(bool(verdict))
    if not results:
        return {"prompt_strict_acc": 1.0, "inst_strict_acc": 1.0, "checked": 0, "total": len(instruction_id_list)}
    return {
        "prompt_strict_acc": float(all(results)),
        "inst_strict_acc": round(sum(results) / float(len(results)), 4),
        "checked": len(results),
        "total": len(instruction_id_list),
    }


def _strip_reasoning_wrappers(text: str) -> str:
    raw = str(text or "").strip()
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[-1].strip()
    return _strip_action_wrapper(raw)


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def _normalize_math_expr(expr: str) -> str:
    s = str(expr or "").strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("$", "").replace(",", "").strip()
    if s.startswith("\\text{") and s.endswith("}"):
        s = s[6:-1].strip()
    return re.sub(r"\s+", "", s)


def _eval_math_scalar(expr: str) -> float | None:
    s = _normalize_math_expr(expr).rstrip("%")
    if not s:
        return None
    # Match simple \frac{a}{b} or - \frac{a}{b}
    m_frac = re.fullmatch(r"([-+]?)\\frac\{([-+]?\d+(?:\.\d+)?)\}\{([-+]?\d+(?:\.\d+)?)\}", s)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        num = float(m_frac.group(2))
        den = float(m_frac.group(3))
        if abs(den) > 1e-12:
            return sign * (num / den)
    m_slash = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)/([-+]?\d+(?:\.\d+)?)", s)
    if m_slash:
        den = float(m_slash.group(2))
        if abs(den) > 1e-12:
            return float(m_slash.group(1)) / den
    try:
        return float(s)
    except ValueError:
        return None


def grade_math_item(pred: str, gold: str) -> float:
    """Grade GSM8K (#### num) and MATH-500 (\\boxed{...}, fractions, expressions)."""
    gold_raw = str(gold or "").strip()
    if not gold_raw:
        return 0.0
    m_g = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", gold_raw)
    if m_g:
        gold_cand = m_g.group(1)
    else:
        boxed_g = _extract_last_boxed(gold_raw)
        gold_cand = boxed_g if boxed_g is not None else gold_raw

    cleaned = _strip_reasoning_wrappers(pred)
    if not cleaned:
        return 0.0

    m_p = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", cleaned)
    if m_p:
        pred_cand = m_p[-1]
    else:
        boxed_p = _extract_last_boxed(cleaned)
        if boxed_p is not None:
            pred_cand = boxed_p
        else:
            nums = re.findall(r"[-+]?(?:\\d?frac\{[^{}]+\}\{[^{}]+\}|\d[\d,]*(?:\.\d+)?(?:/\d+)?)", cleaned)
            pred_cand = nums[-1] if nums else cleaned

    gv = _eval_math_scalar(gold_cand)
    pv = _eval_math_scalar(pred_cand)
    if gv is not None and pv is not None:
        if math.isclose(pv, gv, rel_tol=1e-4, abs_tol=1e-4):
            return 1.0
        return 0.0

    gn = _normalize_math_expr(gold_cand).lower()
    pn = _normalize_math_expr(pred_cand).lower()
    if gn and pn == gn:
        return 1.0
    return float(alias_exact_match(pred_cand, gold_cand) >= 1.0)


def _extract_python_code(text: str, entry_point: str | None = None) -> str:
    cleaned = _strip_reasoning_wrappers(text)
    fences = [f.strip() for f in re.findall(r"```(?:python|py)?\s*\n?(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE) if f.strip()]
    if fences:
        if entry_point:
            for blk in fences:
                if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", blk):
                    return blk
        def_blocks = [blk for blk in fences if re.search(r"(?m)^\s*(?:def\s+|import\s+|from\s+)", blk)]
        if def_blocks:
            return "\n\n".join(def_blocks)
        return fences[0]
    return cleaned.strip()


def _inject_missing_imports(code: str, prompt_header: str | None = None) -> str:
    """Preserve prompt imports (e.g. `from typing import List`) that RLVR-shortened functions may drop."""
    header_lines: list[str] = []
    if prompt_header:
        for ln in str(prompt_header).splitlines():
            st = ln.strip()
            if (st.startswith("import ") or st.startswith("from ")) and st not in code:
                header_lines.append(st)
    if re.search(r"\b(List|Tuple|Dict|Optional|Set|Any|Union|Callable)\b", code) and "from typing import" not in code and "import typing" not in code:
        header_lines.append("from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union")
    if not header_lines:
        return code
    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq = [ln for ln in header_lines if not (ln in seen or seen.add(ln))]
    return "\n".join(uniq) + "\n\n" + code


def grade_code_item(
    pred: str,
    test_code: str,
    entry_point: str | None = None,
    timeout_s: float = 3.0,
    prompt_header: str | None = None,
) -> dict[str, Any]:
    """Safely extract, parse, and unit-test generated Python code via an isolated temp script."""
    code = _extract_python_code(pred, entry_point=entry_point)
    if not code:
        return {"passed": 0.0, "syntax_ok": False, "error": "empty_code"}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"passed": 0.0, "syntax_ok": False, "error": f"SyntaxError: {exc.msg}"}

    code_with_imports = _inject_missing_imports(code, prompt_header=prompt_header)
    test_src = str(test_code or "").strip()
    call_check = ""
    if entry_point and "def check(" in test_src and f"check({entry_point})" not in test_src:
        call_check = f"\ncheck({entry_point})\n"

    full_prog = f"{code_with_imports}\n\n{test_src}{call_check}"
    cpu_lim = max(1, int(math.ceil(timeout_s)))
    runner = (
        "import resource\n"
        f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu_lim}, {cpu_lim + 1}))\n"
        "ns = {'__name__': '__main__'}\n"
        "with open('solution_and_tests.py', 'r', encoding='utf-8') as _fh:\n"
        "    exec(_fh.read(), ns)\n"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="cogcore_eval_") as tmpd:
            tdir = Path(tmpd)
            (tdir / "solution_and_tests.py").write_text(full_prog, encoding="utf-8")
            (tdir / "runner.py").write_text(runner, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(tdir / "runner.py")],
                cwd=tmpd,
                timeout=timeout_s,
                capture_output=True,
                text=True,
                env={"PATH": os.environ.get("PATH", "")},
            )
    except subprocess.TimeoutExpired:
        return {"passed": 0.0, "syntax_ok": True, "error": "timeout"}
    except Exception as exc:
        return {"passed": 0.0, "syntax_ok": True, "error": str(exc)}

    if proc.returncode == 0:
        return {"passed": 1.0, "syntax_ok": True, "error": ""}
    err_tail = (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip().splitlines()
    return {"passed": 0.0, "syntax_ok": True, "error": err_tail[-1] if err_tail else f"exit_{proc.returncode}"}


def _parse_python_call_expr(expr: str) -> dict[str, Any] | None:
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        fn_name = node.func.id
    elif isinstance(node.func, ast.Attribute):
        fn_name = node.func.attr
    else:
        return None
    args: dict[str, Any] = {}
    for idx, pos_arg in enumerate(node.args):
        try:
            args[f"_pos_{idx}"] = ast.literal_eval(pos_arg)
        except Exception:
            return None
    for kw in node.keywords:
        if kw.arg is None:
            return None
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            return None
    return {"name": fn_name, "arguments": args}


def _normalize_call_obj(obj: Any) -> list[dict[str, Any]]:
    items = obj if isinstance(obj, list) else [obj]
    out: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        if "name" in it:
            raw_args = it.get("arguments", it.get("parameters", {}))
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except Exception:
                    raw_args = {}
            out.append({"name": str(it["name"]).strip(), "arguments": raw_args if isinstance(raw_args, dict) else {}})
        elif len(it) == 1:
            k, v = next(iter(it.items()))
            if isinstance(v, dict):
                out.append({"name": str(k).strip(), "arguments": v})
    return out


def _extract_predicted_tool_calls(pred: str) -> tuple[list[dict[str, Any]], bool]:
    cleaned = _strip_reasoning_wrappers(pred)
    if not cleaned:
        return [], False

    tc_blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates = tc_blocks if tc_blocks else []
    if not candidates:
        fences = re.findall(r"```(?:json|python)?\s*\n?(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fences:
            candidates = fences
        else:
            candidates = [cleaned]

    calls: list[dict[str, Any]] = []
    for cand in candidates:
        cand = cand.strip()
        parsed_json = None
        for probe in (cand,):
            try:
                parsed_json = json.loads(probe)
                break
            except Exception:
                m_obj = re.search(r"(\[.*\]|\{.*\})", probe, flags=re.DOTALL)
                if m_obj:
                    try:
                        parsed_json = json.loads(m_obj.group(1))
                        break
                    except Exception:
                        pass
        if parsed_json is not None:
            norm = _normalize_call_obj(parsed_json)
            if norm:
                calls.extend(norm)
                continue
        for line in [ln.strip() for ln in cand.splitlines() if ln.strip()]:
            py_call = _parse_python_call_expr(line)
            if py_call is not None:
                calls.append(py_call)

    return calls, len(calls) > 0


def _norm_tool_value(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val), 6)
    if isinstance(val, list):
        return [_norm_tool_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _norm_tool_value(v) for k, v in sorted(val.items())}
    return val


def _match_single_expected_call(pred_call: dict[str, Any], exp: dict[str, Any]) -> tuple[bool, bool]:
    """Return (name_matched, exact_matched) against either {name, arguments} or BFCL {fn: {arg: [vals]}}."""
    p_name = str(pred_call.get("name", "")).strip()
    p_args = pred_call.get("arguments") or {}

    if "name" in exp:
        e_name = str(exp["name"]).strip()
        if p_name != e_name:
            return False, False
        e_args = exp.get("arguments", exp.get("parameters", {}))
        if isinstance(e_args, str):
            try:
                e_args = json.loads(e_args)
            except Exception:
                e_args = {}
        return True, _norm_tool_value(p_args) == _norm_tool_value(e_args)

    # BFCL possible_answer format: {func_name: {arg: [acceptable_values]}}
    if len(exp) == 1:
        e_name, arg_spec = next(iter(exp.items()))
        if p_name != str(e_name).strip():
            return False, False
        if not isinstance(arg_spec, dict):
            return True, False
        for arg_k, allowed in arg_spec.items():
            allowed_list = allowed if isinstance(allowed, list) else [allowed]
            is_optional = "" in allowed_list
            if arg_k not in p_args:
                if is_optional:
                    continue
                return True, False
            pval = _norm_tool_value(p_args[arg_k])
            if not any(pval == _norm_tool_value(av) for av in allowed_list):
                return True, False
        extra_keys = set(p_args.keys()) - set(arg_spec.keys())
        if extra_keys:
            return True, False
        return True, True
    return False, False


def grade_tool_call_item(
    pred: str,
    expected_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Grade JSON / XML / Python function calls against xLAM or BFCL ground-truth calls."""
    pred_calls, format_ok = _extract_predicted_tool_calls(pred)
    if not format_ok or not expected_calls:
        return {"exact_match": 0.0, "name_match": 0.0, "format_ok": bool(format_ok)}

    # Optional schema guard: if tools are declared, extract known names
    allowed_names = {str(t.get("name") or (t.get("function") or {}).get("name") or "").strip() for t in (tools or [])}
    allowed_names.discard("")

    name_hits = 0
    exact_hits = 0
    for idx, exp in enumerate(expected_calls):
        if idx >= len(pred_calls):
            break
        if allowed_names and pred_calls[idx].get("name") not in allowed_names:
            continue
        nm, ex = _match_single_expected_call(pred_calls[idx], exp)
        if nm:
            name_hits += 1
        if ex:
            exact_hits += 1

    all_matched = (len(pred_calls) == len(expected_calls)) and (exact_hits == len(expected_calls))
    any_name = name_hits == len(expected_calls)
    return {
        "exact_match": float(all_matched),
        "name_match": float(any_name),
        "format_ok": True,
    }


def grade_needle_item(pred: str, gold_needle: str) -> float:
    """Case-insensitive normalized containment/exact check for long-context passkey retrieval."""
    cleaned = _strip_reasoning_wrappers(pred)
    gold = str(gold_needle or "").strip()
    if not cleaned or not gold:
        return 0.0
    if gold.lower() in cleaned.lower():
        return 1.0
    norm_p = normalize_answer(cleaned)
    norm_g = normalize_answer(gold)
    return float(bool(norm_g) and (norm_p == norm_g or norm_g in norm_p))
