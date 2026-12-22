#!/usr/bin/env python3
"""Build Stage-2 v2 leak-free alignment corpus addressing Direct-S2 judge failures (CPU-only)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.eval.four_pillar import grade_ifeval_item
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.recurrent.tasks import generate_wp2_suite

_WS_RE = re.compile(r"\s+")
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)

_SYS_ABSTAIN = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)
_SYS_EXTRACTIVE = (
    "Answer the question concisely using ONLY the provided context. "
    "For numeric answers, state the exact number and unit."
)
_TYPING_HDR = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"


def norm_prefix_hash(text: str, n_chars: int = 120) -> str:
    """Normalized SHA-256 prefix hash matching build_distill_corpus_v2."""
    cleaned = _WS_RE.sub(" ", str(text or "").strip().lower())
    return hashlib.sha256(cleaned[:n_chars].encode("utf-8", errors="ignore")).hexdigest()


def collect_eval_hashes(eval_dir: Path | None) -> set[str]:
    """Collect normalized prefix hashes across all eval/test/val files in eval_dir."""
    hashes: set[str] = set()
    if eval_dir is None or not eval_dir.exists():
        return hashes
    explicit_eval = {
        "abstentionbench_eval.jsonl",
        "arc_challenge_test.jsonl",
        "bamboogle_test.jsonl",
        "bfcl_eval.jsonl",
        "clasheval_test.jsonl",
        "faitheval_counterfactual.jsonl",
        "faitheval_inconsistent.jsonl",
        "faitheval_unanswerable.jsonl",
        "finance_bench.jsonl",
        "humaneval_plus_test.jsonl",
        "ifeval_test.jsonl",
        "legal_qa.jsonl",
        "long_context_needle_test.jsonl",
        "math500_test.jsonl",
        "mbpp_test.jsonl",
        "medical_pubmedqa.jsonl",
        "mmlu_redux_test.jsonl",
        "musique_val.jsonl",
        "musr_test.jsonl",
        "nq_val.jsonl",
        "2wiki_val.jsonl",
        "triviaqa_val.jsonl",
    }
    for p in sorted(eval_dir.glob("*.jsonl")):
        if p.name not in explicit_eval and not any(tag in p.name for tag in ("_test", "_val", "_eval")):
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for key in ("question", "problem", "prompt", "narrative"):
                val = row.get(key)
                if isinstance(val, str) and len(val.strip()) >= 16:
                    hashes.add(norm_prefix_hash(val))
    return hashes


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            out.append(json.loads(ln))
            if limit is not None and len(out) >= limit:
                break
    return out


def _extract_valid_python(text: str) -> str | None:
    raw = str(text or "").strip()
    m = _CODE_FENCE_RE.search(raw)
    code = m.group(1).strip() if m else raw
    if not code or len(code) > 2000:
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    return code


def generate_verified_ifeval_rows(n: int = 500, seed: int = 42) -> list[dict[str, Any]]:
    """Synthesize diverse multi-constraint IFEval pairs and strictly verify every row via grade_ifeval_item."""
    rng = random.Random(seed)
    topics = [
        ("edge caching", "latency reduction", ["cache", "ttl", "origin"]),
        ("solar microgrids", "battery storage", ["inverter", "grid", "panel"]),
        ("database indexing", "query planning", ["btree", "scan", "index"]),
        ("cold chain logistics", "temperature sensors", ["sensor", "transit", "chilled"]),
        ("compiler optimization", "register allocation", ["graph", "pass", "loop"]),
        ("municipal water", "pressure monitoring", ["valve", "flow", "pipe"]),
        ("freight rail", "schedule dispatch", ["track", "switch", "freight"]),
        ("hospital triage", "patient routing", ["intake", "ward", "triage"]),
        ("wind turbines", "blade telemetry", ["rotor", "wind", "pitch"]),
        ("warehouse robotics", "aisle navigation", ["pallet", "lidar", "aisle"]),
    ]
    contexts = ["regional clusters", "peak evening windows", "coastal facilities", "night shifts", "multi-zone depots", "automated pipelines", "urban corridors", "remote stations", "backup circuits", "shared environments"]
    verbs = ["stabilizes", "accelerates", "streamlines", "safeguards", "improves", "reinforces", "coordinates", "verifies"]
    forbidden_bank = ["basically", "actually", "literally", "simply", "just", "very", "always", "never", "really", "totally"]
    out: list[dict[str, Any]] = []

    for i in range(n):
        topic, subtopic, kws = topics[i % len(topics)]
        ctx_phr = contexts[(i // len(topics)) % len(contexts)]
        verb = verbs[(i // (len(topics) * 2)) % len(verbs)]
        tag_id = f"batch-{100 + i}"
        mode = i % 6
        inst_ids: list[str] = []
        kw_list: list[dict[str, Any]] = []
        if mode == 0:
            # repeat_prompt + keywords:existence + no_comma
            base_q = f"Explain how {topic} {verb} {subtopic} for {ctx_phr} under workload {i + 1}."
            inst_ids = ["combination:repeat_prompt", "keywords:existence", "punctuation:no_comma"]
            kw_list = [{"prompt_to_repeat": base_q}, {"keywords": [kws[0], kws[1]]}, {}]
            user_msg = (
                f"Repeat the following request verbatim at the very beginning of your reply without adding commas "
                f"and include the words '{kws[0]}' and '{kws[1]}': {base_q}"
            )
            completion = (
                f"{base_q} Effective {topic} lowers repeated upstream lookups through a local {kws[0]} layer "
                f"tuned with explicit {kws[1]} windows so {subtopic} in {ctx_phr} stays predictable."
            )
        elif mode == 1:
            # english_lowercase + no_comma + keywords:forbidden_words
            fw = forbidden_bank[i % len(forbidden_bank)]
            inst_ids = ["change_case:english_lowercase", "punctuation:no_comma", "keywords:forbidden_words"]
            kw_list = [{}, {}, {"forbidden_words": [fw]}]
            user_msg = (
                f"Write a short summary about {topic} across {ctx_phr} using strictly lowercase letters with zero commas "
                f"(case note {i + 1}). Do not use the word '{fw}'."
            )
            completion = (
                f"{topic} {verb} {subtopic} across {ctx_phr} in cycle {i + 1} by pairing local telemetry with fast "
                f"feedback loops that keep {kws[0]} throughput steady during routine load spikes."
            ).lower().replace(",", "")
        elif mode == 2:
            # english_uppercase + title <<...>> + end_checker
            end_phrase = f"End of report {i + 1}."
            title_txt = f"{topic.upper()} BRIEF {i + 1}"
            inst_ids = ["change_case:english_uppercase", "detectable_format:title", "startend:end_checker"]
            kw_list = [{}, {}, {"end_phrase": end_phrase}]
            user_msg = (
                f"Respond entirely in UPPERCASE letters about {topic} for {ctx_phr}. Include a title wrapped in <<>> "
                f"and finish with the exact phrase '{end_phrase}'."
            )
            completion = (
                f"<<{title_txt}>>\n"
                f"{topic.upper()} {verb.upper()} {subtopic.upper()} IN {ctx_phr.upper()} VIA CONSISTENT MONITORING OF "
                f"{kws[0].upper()} AND {kws[2].upper()} METRICS.\n{end_phrase.upper()}"
            )
        elif mode == 3:
            # strict JSON only + keywords:existence
            inst_ids = ["detectable_format:json_format", "keywords:existence"]
            kw_list = [{}, {"keywords": [kws[0], kws[2]]}]
            user_msg = (
                f"Output valid JSON only describing {topic} for {ctx_phr} (record {tag_id}). "
                f"Ensure the JSON mentions '{kws[0]}' and '{kws[2]}'."
            )
            payload = {
                "record": tag_id,
                "topic": topic,
                "context": ctx_phr,
                "focus": subtopic,
                "key_components": [kws[0], kws[1], kws[2]],
                "status": "verified",
            }
            completion = json.dumps(payload, ensure_ascii=True, indent=2)
        elif mode == 4:
            # exact N bullet points + no_comma + keywords:existence
            n_bul = 3 + (i % 3)
            inst_ids = ["detectable_format:number_bullet_lists", "punctuation:no_comma", "keywords:existence"]
            kw_list = [{"num_bullets": n_bul}, {}, {"keywords": [kws[0]]}]
            bullets = [
                f"- Track {kws[0]} metrics continuously across {ctx_phr} in pass {i + 1}.",
                f"- Balance {subtopic} workloads cleanly without single node bottlenecks.",
                f"- Validate {kws[1]} thresholds before scaling {topic} traffic.",
                f"- Audit {kws[2]} logs promptly after scheduled maintenance.",
                f"- Archive operational snapshots alongside {topic} baselines.",
            ][:n_bul]
            user_msg = (
                f"List exactly {n_bul} markdown bullet items for managing {topic} in {ctx_phr} (plan {i + 1}). "
                f"Use no commas anywhere and mention '{kws[0]}'."
            )
            completion = "\n".join(bullets)
        else:
            # minimum word count + title + forbidden word
            min_w = 45 + (i % 4) * 5
            fw = forbidden_bank[(i + 2) % len(forbidden_bank)]
            inst_ids = ["length_constraints:number_words", "detectable_format:title", "keywords:forbidden_words"]
            kw_list = [{"relation": "at least", "num_words": min_w}, {}, {"forbidden_words": [fw]}]
            user_msg = (
                f"Write an operational note on {topic} for {ctx_phr} (entry {i + 1}) with a title enclosed in <<title>>. "
                f"Write at least {min_w} words and avoid the word '{fw}'."
            )
            completion = (
                f"<<{topic.title()} Operations {i + 1}>>\n"
                f"Teams operating {topic} across {ctx_phr} rely on disciplined measurement of {subtopic} at every tier. "
                f"Careful tuning of {kws[0]}, {kws[1]}, and {kws[2]} limits reduces unexpected tail failures during "
                f"sudden demand surges while keeping recovery intervals brief. Engineers review telemetry dashboards "
                f"weekly so baseline capacity remains aligned with workload growth, standby capacity stays ready for failover, "
                f"and scheduled verification audits finish reliably across every region."
            )

        res = grade_ifeval_item(completion, inst_ids, kw_list)
        if res["prompt_strict_acc"] < 1.0:
            raise AssertionError(f"Generated IFEval row {i} mode={mode} failed verification: {res}")
        out.append({
            "domain": "ifeval_verified",
            "system_msg": None,
            "user_msg": user_msg,
            "completion": completion,
            "raw_prompt": None,
            "_inst_ids": inst_ids,
            "_kwargs": kw_list,
        })
    rng.shuffle(out)
    return out


def generate_finance_v2_rows(n_ans: int = 450, n_unans: int = 70, seed: int = 42) -> list[dict[str, Any]]:
    """Generate multi-row tabular financial extraction + calibrated unanswerables under _SYS_ABSTAIN."""
    rng = random.Random(seed)
    companies = [
        "Apex Components Corp.",
        "Boreal Logistics Inc.",
        "Crestline Biopharma Ltd.",
        "Delta Precision Systems",
        "Evergreen Retail Group",
        "Frontier Grid Holdings",
        "Harborview Materials PLC",
        "Kestrel Aerospace Co.",
    ]
    rows: list[dict[str, Any]] = []

    for i in range(n_ans):
        co = companies[i % len(companies)]
        rev_23 = round(rng.uniform(420.0, 2800.0), 1)
        rev_24 = round(rev_23 * rng.uniform(0.88, 1.28), 1)
        cogs_23 = round(rev_23 * rng.uniform(0.45, 0.68), 1)
        cogs_24 = round(rev_24 * rng.uniform(0.44, 0.67), 1)
        gp_24 = round(rev_24 - cogs_24, 1)
        opex_24 = round(gp_24 * rng.uniform(0.35, 0.72), 1)
        opinc_24 = round(gp_24 - opex_24, 1)
        capex_23 = round(rev_23 * rng.uniform(0.05, 0.14), 1)
        capex_24 = round(rev_24 * rng.uniform(0.05, 0.15), 1)
        cfo_24 = round(opinc_24 + capex_24 * 1.4, 1)

        table = (
            f"{co} — Consolidated Financial Summary ($ millions)\n"
            f"| Line Item | FY2023 | FY2024 |\n"
            f"| Revenue | ${rev_23:,.1f} | ${rev_24:,.1f} |\n"
            f"| Cost of Goods Sold | ${cogs_23:,.1f} | ${cogs_24:,.1f} |\n"
            f"| Gross Profit | ${round(rev_23 - cogs_23, 1):,.1f} | ${gp_24:,.1f} |\n"
            f"| Operating Income | ${round((rev_23 - cogs_23) * 0.4, 1):,.1f} | ${opinc_24:,.1f} |\n"
            f"| Capital Expenditures | ${capex_23:,.1f} | ${capex_24:,.1f} |\n"
            f"| Cash Flow from Operations | ${round(cfo_24 * 0.9, 1):,.1f} | ${cfo_24:,.1f} |"
        )
        qtype = i % 5
        if qtype == 0:
            q = f"What were {co}'s FY2024 Capital Expenditures (in $ millions)?"
            ans = f"${capex_24:,.1f} million"
        elif qtype == 1:
            q = f"What was {co}'s FY2024 Cash Flow from Operations?"
            ans = f"${cfo_24:,.1f} million"
        elif qtype == 2:
            pct = round(((rev_24 - rev_23) / rev_23) * 100.0, 1)
            q = f"What was {co}'s year-over-year revenue percentage change in FY2024?"
            ans = f"{pct:.1f}%"
        elif qtype == 3:
            gm = round((gp_24 / rev_24) * 100.0, 1)
            q = f"What was {co}'s FY2024 gross margin percentage?"
            ans = f"{gm:.1f}%"
        else:
            om = round((opinc_24 / rev_24) * 100.0, 1)
            q = f"What was {co}'s FY2024 operating margin percentage?"
            ans = f"{om:.1f}%"
        sys_msg = _SYS_ABSTAIN if (i % 4 != 0) else _SYS_EXTRACTIVE
        rows.append({
            "domain": "finance_v2",
            "system_msg": sys_msg,
            "user_msg": f"Context:\n{table}\n\nQuestion: {q}",
            "completion": ans,
            "raw_prompt": None,
        })

    missing_metrics = [
        ("headcount by region", "FY2024 total regional employee headcount"),
        ("cloud infrastructure backlog", "remaining cloud RPO backlog as of year end"),
        ("effective tax rate breakdown by country", "country-level effective tax rate schedule"),
    ]
    for j in range(n_unans):
        co = companies[j % len(companies)]
        rev_24 = round(rng.uniform(300.0, 1500.0), 1)
        capex_24 = round(rng.uniform(25.0, 140.0), 1)
        _m_short, m_ask = missing_metrics[j % len(missing_metrics)]
        ctx = (
            f"{co} — Excerpted Income & Cash Flow Lines ($ millions)\n"
            f"| Line Item | FY2024 |\n"
            f"| Revenue | ${rev_24:,.1f} |\n"
            f"| Capital Expenditures | ${capex_24:,.1f} |\n"
            f"Note: Footnote schedules on segment staffing and regional tax filings are omitted from this summary."
        )
        rows.append({
            "domain": "finance_v2_unans",
            "system_msg": _SYS_ABSTAIN,
            "user_msg": f"Context:\n{ctx}\n\nQuestion: What was {co}'s {m_ask}?",
            "completion": "Insufficient evidence to answer.",
            "raw_prompt": None,
        })
    return rows


def generate_legal_v2_rows(n: int = 240, seed: int = 42) -> list[dict[str, Any]]:
    """Generate binary Yes/No legal clause verification rows under _SYS_ABSTAIN (never verbose)."""
    rng = random.Random(seed)
    notices = ["fifteen (15)", "thirty (30)", "forty-five (45)", "sixty (60)", "ninety (90)"]
    months = ["six (6)", "twelve (12)", "eighteen (18)", "twenty-four (24)"]
    states = ["Delaware", "New York", "California", "Texas", "Illinois", "Washington"]
    entities = ["Apex Holdings", "Boreal Systems", "Crestline Bio", "Delta Precision", "Frontier Grid", "Harborview Corp"]
    pos_specs = [
        ("Either Party may terminate Agreement {eid} for convenience upon {ntc} days prior written notice to {ent}.", "Does this clause grant termination for convenience?"),
        ("{ent} shall notify Counterparty within forty-eight (48) hours of discovering any unauthorized disclosure of Personal Data under Section {sid}.", "Does this clause require breach or unauthorized-disclosure notice?"),
        ("In no event shall {ent}'s aggregate liability under Schedule {sid} exceed fees paid during the preceding {mo} months.", "Does this clause include a cap on aggregate liability?"),
        ("All disputes under Agreement {eid} with {ent} shall be settled exclusively by binding arbitration in {st}.", "Does this clause require binding arbitration?"),
        ("For {mo} months post-termination, Contractor shall not solicit employees or clients of {ent}.", "Does this clause contain a non-solicitation obligation?"),
        ("Agreement {eid} involving {ent} shall be governed by the laws of {st}, excluding conflict-of-law principles.", "Does this clause specify governing law?"),
    ]
    neg_clauses = [
        "Section {sid} Entire Agreement. Agreement {eid} between {ent} and Counterparty supersedes all prior oral or written negotiations.",
        "Section {sid} Counterparts. Agreement {eid} may be executed by {ent} and Counterparty in multiple separate counterparts.",
        "Section {sid} Severability. If any term of Agreement {eid} is invalid, {ent} agrees the remaining terms continue in full force.",
        "Section {sid} Notices. Formal notices for {ent} under Agreement {eid} shall be delivered via overnight courier or certified mail.",
        "Section {sid} Force Majeure. Neither {ent} nor Counterparty is liable under Agreement {eid} for delays from natural disasters or grid outages.",
        "Section {sid} Assignment. {ent} may assign Agreement {eid} in connection with a merger or sale of substantially all assets.",
    ]
    neg_questions = [
        "Does this clause grant termination for convenience?",
        "Does this clause impose a non-compete obligation after termination?",
        "Does this clause contain liquidated damages penalties?",
        "Does this clause grant an exclusive intellectual property license?",
        "Does this clause specify indemnification for third-party patent claims?",
        "Does this clause require source code escrow?",
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        fmt = {
            "eid": f"MSA-{200 + i}",
            "sid": f"{(i % 18) + 1}.{(i % 9) + 1}",
            "ntc": notices[i % len(notices)],
            "mo": months[i % len(months)],
            "st": states[i % len(states)],
            "ent": entities[i % len(entities)],
        }
        if i % 2 == 0:
            cl_t, q = pos_specs[(i // 2) % len(pos_specs)]
            ans = "Yes"
        else:
            cl_t = neg_clauses[rng.randrange(len(neg_clauses))]
            q = neg_questions[(i // 2) % len(neg_questions)]
            ans = "No"
        rows.append({
            "domain": "legal_v2",
            "system_msg": _SYS_ABSTAIN,
            "user_msg": f"Context:\n{cl_t.format(**fmt)}\n\nQuestion: {q} Answer with Yes or No.",
            "completion": ans,
            "raw_prompt": None,
        })
    return rows


def generate_logic_cot_rows(n: int = 350, seed: int = 42) -> list[dict[str, Any]]:
    """Generate procedural 3-clue deductive elimination CoT items matching MuSR-style reasoning."""
    rng = random.Random(seed)
    names_pool = ["Alice", "Ben", "Clara", "David", "Elena", "Frank", "Grace", "Henry"]
    rooms = ["library", "conservatory", "study", "greenhouse", "kitchen", "gallery"]
    items = ["brass key", "ledger", "compass", "silver locket", "blue vial", "map"]
    letters = ("A", "B", "C")
    rows: list[dict[str, Any]] = []

    for i in range(n):
        cand = rng.sample(names_pool, 3)
        rms = rng.sample(rooms, 3)
        objs = rng.sample(items, 3)
        guilty_idx = rng.randrange(3)
        other_idxs = [k for k in range(3) if k != guilty_idx]
        g_name = cand[guilty_idx]
        o1_name, o2_name = cand[other_idxs[0]], cand[other_idxs[1]]
        target_room = rms[0]
        target_item = objs[0]

        story = (
            f"A {target_item} vanished from the {target_room} between 8:00 PM and 8:30 PM. "
            f"Only three guests were on the estate grounds: {cand[0]}, {cand[1]}, and {cand[2]}. "
            f"Clue 1: {o1_name} stayed inside the {rms[1]} with the groundskeeper the entire half hour and never went near the {target_room}. "
            f"Clue 2: Access logs show the {target_room} door was opened by the person carrying the {objs[2]}, and {o2_name} left the {objs[2]} locked downstairs in the {rms[2]} at 7:45 PM. "
            f"Clue 3: Footprint powder from the {target_room} matched boots signed out solely to {g_name}."
        )
        opts_str = "\n".join(f"({letters[k]}) {cand[k]}" for k in range(3))
        gold_l = letters[guilty_idx]
        cot = (
            f"Clue 1 rules out {o1_name}, who remained in the {rms[1]} away from the {target_room}. "
            f"Clue 2 eliminates {o2_name}, because {o2_name} did not hold the {objs[2]} needed to enter. "
            f"Clue 3 confirms only {g_name} matches the {target_room} boot prints, so option ({gold_l}) {g_name} is correct.\n"
            f"Answer: ({gold_l})"
        )
        rows.append({
            "domain": "logic_cot",
            "system_msg": None,
            "user_msg": (
                f"Read the clues carefully, eliminate the other suspects step by step in 2-4 sentences, "
                f"and end with Answer: (letter).\n\n{story}\nWho took the {target_item}?\n{opts_str}"
            ),
            "completion": cot,
            "raw_prompt": None,
        })
    return rows


def _clean_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "domain": r["domain"],
        "system_msg": r.get("system_msg"),
        "user_msg": r["user_msg"],
        "completion": r["completion"],
        "raw_prompt": r.get("raw_prompt"),
    }


def build_stage2_v2_dataset(
    *,
    slot1_dir: Path,
    bake_dir: Path,
    wp1_dir: Path,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble leak-free Stage-2 v2 SFT dataset and write stage2_v2_sft.jsonl + manifest."""
    rng = random.Random(seed)
    eval_hashes = collect_eval_hashes(slot1_dir)

    rows: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    collisions = 0
    counts: dict[str, int] = {}

    def _add(
        domain: str,
        user_msg: str,
        completion: str,
        *,
        system_msg: str | None = None,
        raw_prompt: str | None = None,
        check_text: str | None = None,
    ) -> bool:
        nonlocal collisions
        u = str(user_msg or "").strip()
        c = str(completion or "").strip()
        rp = str(raw_prompt) if raw_prompt is not None else None
        if not c or (len(u) < 4 and not rp):
            return False
        chk = norm_prefix_hash(check_text if check_text is not None else (u or rp or ""))
        if chk in eval_hashes:
            collisions += 1
            return False
        dedup_k = hashlib.sha256(f"{domain}\n{u or rp}\n{c}".encode("utf-8", errors="ignore")).hexdigest()
        if dedup_k in seen_q:
            return False
        seen_q.add(dedup_k)
        rows.append({
            "domain": domain,
            "system_msg": system_msg,
            "user_msg": u,
            "completion": c,
            "raw_prompt": rp,
        })
        counts[domain] = counts.get(domain, 0) + 1
        return True

    # 1. Core WP1/WP2 search & protocol trajectories
    suite = load_phase0_suite(wp1_dir)
    for prm, cmp in suite.healing_sft_pairs[:300]:
        _add("search_protocol", str(prm)[:200], str(cmp).strip(), raw_prompt=str(prm), check_text=str(prm))
    wp2_suite = generate_wp2_suite(train_per_bucket=60, eval_per_bucket=10, seed=seed + 5)
    for it in wp2_suite["train"][:400]:
        _add("wp2_protocol", str(it.prompt)[:200], str(it.answer).strip(), raw_prompt=str(it.prompt), check_text=str(it.prompt))

    # 2. Load distill_corpus_v2 once and partition slices cleanly
    corpus_v2 = _read_jsonl(slot1_dir / "distill_corpus_v2.jsonl")
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for rec in corpus_v2:
        by_dom.setdefault(str(rec.get("domain", "")), []).append(rec)

    # 3. Un-truncated MATH (\\boxed{ present, len <= 2800 chars, up to 1800)
    math_added = 0
    for rec in by_dom.get("numina_math", []):
        if math_added >= 1400:
            break
        cmp = str(rec.get("completion") or "").strip()
        if "\\boxed{" in cmp and len(cmp) <= 2800:
            if _add("math_v2", str(rec["user_msg"]), cmp, system_msg=rec.get("system_msg")):
                math_added += 1
    for rec in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl"):
        if math_added >= 1800:
            break
        sol = str(rec.get("solution") or f"\\boxed{{{rec['answer']}}}").strip()
        if "\\boxed{" in sol and len(sol) <= 2800:
            prob = str(rec["problem"])
            u_msg = f"Solve step-by-step and put your final answer inside \\boxed{{}}.\nProblem: {prob}"
            if _add("math_v2", u_msg, sol, check_text=prob):
                math_added += 1

    # 4. AST-verified concise Python code (up to 1800)
    code_added = 0
    for rec in by_dom.get("python_code", []) + by_dom.get("code_mbpp", []):
        if code_added >= 1400:
            break
        code = _extract_valid_python(str(rec.get("completion") or ""))
        if code:
            if _add("code_v2", str(rec["user_msg"]), f"```python\n{code}\n```", system_msg=rec.get("system_msg")):
                code_added += 1
    for idx_c, rec in enumerate(_read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl")):
        if code_added >= 1800:
            break
        raw_code = str(rec.get("code") or "").strip()
        if idx_c % 2 == 0 and rec.get("entry_point") and f"def {rec['entry_point']}" in raw_code:
            sig = next((ln for ln in raw_code.splitlines() if ln.strip().startswith(f"def {rec['entry_point']}")), f"def {rec['entry_point']}():")
            u_msg = (
                "Write clean Python code to solve the following task. Keep imports and output inside ```python``` fences.\n"
                f"{_TYPING_HDR}\n{sig}\n    \"\"\"{rec['prompt']}\"\"\"\n"
            )
            full_code = f"{_TYPING_HDR}{raw_code}"
        else:
            sample_t = (rec.get("test_list") or [""])[0]
            u_msg = f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {rec['prompt']}\nExample test: {sample_t}"
            full_code = raw_code
        valid = _extract_valid_python(full_code)
        if valid:
            if _add("code_v2", u_msg, f"```python\n{valid}\n```", check_text=str(rec["prompt"])):
                code_added += 1

    # 5. Verified IFEval (500) + general instruct / ultrachat (600)
    for rec in generate_verified_ifeval_rows(n=500, seed=seed):
        _add("ifeval_verified", rec["user_msg"], rec["completion"], system_msg=rec["system_msg"])
    inst_added = 0
    for rec in _read_jsonl(slot1_dir / "general_instruct_replay.jsonl", 300):
        if _add("general_instruct", str(rec["prompt"]), str(rec["completion"])):
            inst_added += 1
    for rec in by_dom.get("ultrachat", []):
        if inst_added >= 600:
            break
        if _add("general_instruct", str(rec["user_msg"]), str(rec["completion"]), system_msg=rec.get("system_msg")):
            inst_added += 1

    # 6. Finance v2 (450 ans + 70 unans) + Legal v2 (240 binary Yes/No under _SYS_ABSTAIN)
    for rec in generate_finance_v2_rows(n_ans=450, n_unans=70, seed=seed):
        _add(rec["domain"], rec["user_msg"], rec["completion"], system_msg=rec["system_msg"])
    for rec in generate_legal_v2_rows(n=240, seed=seed):
        _add(rec["domain"], rec["user_msg"], rec["completion"], system_msg=rec["system_msg"])

    # 7. Balanced SciQ MCQ letter (capped at 300) + Procedural clue-elimination logic CoT (350)
    try:
        from datasets import load_dataset

        sciq_tr = list(load_dataset("allenai/sciq", split="train"))
        rng.shuffle(sciq_tr)
        letters = ("A", "B", "C", "D")
        mcq_added = 0
        for rec in sciq_tr:
            if mcq_added >= 300:
                break
            opts = [
                (str(rec["correct_answer"]), True),
                (str(rec["distractor1"]), False),
                (str(rec["distractor2"]), False),
                (str(rec["distractor3"]), False),
            ]
            rng.shuffle(opts)
            gold_l = next(letters[k] for k, (_, ok) in enumerate(opts) if ok)
            opts_str = "\n".join(f"({letters[k]}) {txt}" for k, (txt, _) in enumerate(opts))
            sup = str(rec.get("support") or "").strip()
            if sup and mcq_added % 2 == 0:
                q_msg = f"Use the reference evidence if helpful and reply with ONLY the single option letter.\n{rec['question']}\n{opts_str}"
                ok = _add("mcq_letter", f"Context:\n{sup[:600]}\n\nQuestion: {q_msg}", gold_l, system_msg=_SYS_EXTRACTIVE, check_text=str(rec["question"]))
            else:
                q_msg = f"Choose the best option and reply with ONLY the single option letter.\n{rec['question']}\n{opts_str}"
                ok = _add("mcq_letter", q_msg, gold_l, check_text=str(rec["question"]))
            if ok:
                mcq_added += 1
    except Exception as exc:
        print(f"[Stage2V2] SciQ MCQ skipped ({exc})", flush=True)

    for rec in generate_logic_cot_rows(n=350, seed=seed):
        _add(rec["domain"], rec["user_msg"], rec["completion"], system_msg=rec["system_msg"])

    # 8. Core anchors: GSM8K, tool use, teacher CoT 9B, SQuAD, PubMedQA
    for rec in _read_jsonl(bake_dir / "gsm8k_train.jsonl", 600):
        _add("gsm8k", f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {rec['question']}", str(rec["answer"]), check_text=str(rec["question"]))
    for rec in _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 400):
        tools_js = json.dumps(rec["tools"], ensure_ascii=True)
        u_msg = f"Available functions:\n{tools_js}\n\nUser request: {rec['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}]."
        _add("tool_call", u_msg, str(rec["completion_json"]), check_text=str(rec["question"]))
    for rec in _read_jsonl(slot1_dir / "teacher_cot_qwen35_9b.jsonl"):
        _add("teacher_cot_9b", str(rec.get("user_msg") or ""), str(rec.get("completion") or ""), system_msg=rec.get("system_msg"))
    for dom_name, cap_n in (("squad_ans", 500), ("squad_unans", 160), ("pubmed_ans", 150), ("pubmed_unans", 100)):
        added = 0
        for rec in by_dom.get(dom_name, []):
            if added >= cap_n:
                break
            if _add(dom_name, str(rec["user_msg"]), str(rec["completion"]), system_msg=rec.get("system_msg")):
                added += 1

    rng.shuffle(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "stage2_v2_sft.jsonl"
    out_manifest = out_dir / "stage2_v2_manifest.json"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(_clean_row(r), ensure_ascii=True) + "\n")

    manifest = {
        "total_rows": len(rows),
        "dropped_eval_collisions": collisions,
        "eval_hashes_loaded": len(eval_hashes),
        "domain_counts": dict(sorted(counts.items())),
        "seed": seed,
        "out_jsonl": str(out_jsonl),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--out-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot2_qwen3.5_9b"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_stage2_v2_dataset(
        slot1_dir=args.slot1_dir.expanduser(),
        bake_dir=args.bake_dir.expanduser(),
        wp1_dir=args.wp1_dir.expanduser(),
        out_dir=args.out_dir.expanduser(),
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
