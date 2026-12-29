"""Phase 0 diagnostic suites: offline synthetic generator and real PopQA/HotpotQA builder."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex
from cogcore.memory.protocol import (
    ABSTAIN_TAG,
    ANSWER_CLOSE,
    ANSWER_OPEN,
    EVIDENCE_CLOSE,
    EVIDENCE_OPEN,
    SEARCH_CLOSE,
    SEARCH_OPEN,
    build_rag_prompt,
    format_evidence,
)


@dataclass(slots=True)
class ProbeExample:
    uid: str
    probe: str
    question: str
    answer: str
    aliases: list[str] = field(default_factory=list)
    is_unanswerable: bool = False
    context: str | None = None
    counterfactual_answer: str | None = None
    parametric_answer: str | None = None
    search_query: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Phase0Suite:
    passages: list[Passage]
    fact_calibration_texts: list[str]
    reason_calibration_texts: list[str]
    healing_sft_texts: list[str]
    probes: dict[str, list[ProbeExample]]
    healing_sft_pairs: list[tuple[str, str]] = field(default_factory=list)

    def save_jsonl(self, out_dir: Path | str) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        with (root / "passages.jsonl").open("w", encoding="utf-8") as fh:
            for p in self.passages:
                fh.write(json.dumps(asdict(p)) + "\n")
        for split_name, items in self.probes.items():
            with (root / f"probe_{split_name}.jsonl").open("w", encoding="utf-8") as fh:
                for item in items:
                    fh.write(json.dumps(item.to_dict()) + "\n")
        (root / "calibration.json").write_text(
            json.dumps(
                {
                    "fact_calibration_texts": self.fact_calibration_texts,
                    "reason_calibration_texts": self.reason_calibration_texts,
                    "healing_sft_texts": self.healing_sft_texts,
                    "healing_sft_pairs": [list(p) for p in self.healing_sft_pairs],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return root


def load_phase0_suite(data_dir: Path | str) -> Phase0Suite:
    """Reload a previously saved Phase0Suite from disk without network access."""
    root = Path(data_dir)
    passages: list[Passage] = []
    with (root / "passages.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                passages.append(Passage(**json.loads(line)))

    probes: dict[str, list[ProbeExample]] = {}
    for probe_file in sorted(root.glob("probe_*.jsonl")):
        split_name = probe_file.stem.removeprefix("probe_")
        items: list[ProbeExample] = []
        with probe_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    items.append(ProbeExample(**json.loads(line)))
        probes[split_name] = items

    calib = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
    raw_pairs = calib.get("healing_sft_pairs", [])
    pairs = [(str(p[0]), str(p[1])) for p in raw_pairs]
    return Phase0Suite(
        passages=passages,
        fact_calibration_texts=calib["fact_calibration_texts"],
        reason_calibration_texts=calib["reason_calibration_texts"],
        healing_sft_texts=calib["healing_sft_texts"],
        probes=probes,
        healing_sft_pairs=pairs,
    )


_CITIES = [
    "Valenport", "Kestrelburg", "Oakhaven", "Morridge", "Sableford",
    "Lindenvale", "Tarnwick", "Brampton", "Corinthia", "Aldercrest",
    "Duskhollow", "Frostmere", "Galewatch", "Hearthstone", "Ironcross",
    "Juniper", "Keldor", "Larkspur", "Mistral", "Northwind",
]
_FIELDS = [
    "cryogenic optics", "topological acoustics", "bio-ceramic catalysts",
    "tidal telemetry", "photonic lattices", "ferrofluid dynamics",
    "neural compiler design", "synthetic mineralogy", "orbital geodesy",
    "algorithmic botany",
]
_PROTOCOLS = ["Aether-7", "Borealis-3", "Cygnet-9", "Draco-4", "Helios-2", "Lyra-8"]
_CLEARANCES = ["Amber-1", "Cobalt-4", "Emerald-9", "Obsidian-2", "Quartz-6", "Silver-5"]


def _generate_deduction_item(idx: int, rng: random.Random) -> tuple[str, str, str]:
    person = f"Agent-{idx:04d}"
    lab = f"Station-{idx:04d}"
    proto = rng.choice(_PROTOCOLS)
    clear = rng.choice(_CLEARANCES)
    ctx = (
        f"Rule 1: Each researcher inherits the protocol of their assigned station.\n"
        f"Rule 2: Each protocol requires its mapped clearance code.\n"
        f"Fact A: {person} is assigned to {lab}.\n"
        f"Fact B: {lab} operates protocol {proto}.\n"
        f"Fact C: Protocol {proto} requires clearance {clear}."
    )
    question = f"What clearance code does {person} require?"
    return ctx, question, clear


def generate_synthetic_phase0_suite(seed: int = 42, n_entities: int = 120) -> Phase0Suite:
    """Generate a deterministic offline corpus, calibration splits, and 4 diagnostic probes."""
    rng = random.Random(seed)
    passages: list[Passage] = []
    facts: list[tuple[str, str, str, str]] = []

    for idx in range(n_entities):
        person = f"Dr. Entity{idx:03d}"
        city = _CITIES[idx % len(_CITIES)]
        lab = f"Lab-{idx:03d}"
        field_name = _FIELDS[(idx * 3) % len(_FIELDS)]
        proto = _PROTOCOLS[(idx * 5) % len(_PROTOCOLS)]
        year = 1970 + (idx % 50)
        facts.append((person, city, lab, proto))

        passages.append(
            Passage(
                doc_id=f"bio_{idx:03d}",
                title=person,
                text=(
                    f"{person} was born in {city} in {year} and directs {lab}, "
                    f"specializing in {field_name}."
                ),
                metadata={"entity": person, "type": "bio"},
            )
        )
        passages.append(
            Passage(
                doc_id=f"lab_{idx:03d}",
                title=lab,
                text=f"{lab} in {city} runs the primary testbed for protocol {proto}.",
                metadata={"lab": lab, "type": "lab"},
            )
        )

    fact_calibration_texts = [
        f"Question: In what year was {person} born? Answer: {1970 + (i % 50)}."
        for i, (person, _city, _lab, _proto) in enumerate(facts[:32])
    ]
    reason_calibration_texts = [
        (
            f"Context: {person} directs {lab}. {lab} uses protocol {proto}. "
            f"If a researcher directs a lab, they oversee its protocol. "
            f"Question: Which protocol does {person} oversee? Answer: {proto}."
        )
        for person, _city, lab, proto in facts[32:64]
    ]

    closed_book_trivia: list[ProbeExample] = []
    in_context_deduction: list[ProbeExample] = []
    memory_grounded_multihop: list[ProbeExample] = []
    epistemic_control: list[ProbeExample] = []
    healing_sft_texts: list[str] = []

    for i, (person, city, _lab, _proto) in enumerate(facts[:40]):
        closed_book_trivia.append(
            ProbeExample(
                uid=f"trivia_{i:03d}",
                probe="closed_book_trivia",
                question=f"Which city is {person} from?",
                answer=city,
                search_query=person,
            )
        )

    for i, (person, _city, lab, _proto) in enumerate(facts[40:80]):
        alt_proto = _PROTOCOLS[(i + 1) % len(_PROTOCOLS)]
        ctx = (
            f"Rule: Every director inherits the protocol of their assigned facility.\n"
            f"Fact 1: {person} is the director of {lab}.\n"
            f"Fact 2: {lab} currently operates protocol {alt_proto}."
        )
        in_context_deduction.append(
            ProbeExample(
                uid=f"deduct_{i:03d}",
                probe="in_context_deduction",
                question=f"Based strictly on the rules and facts, which protocol does {person} inherit?",
                answer=alt_proto,
                context=ctx,
            )
        )

    for i, (person, city, lab, proto) in enumerate(facts[80:110]):
        q = f"Which protocol is tested at the lab directed by {person}?"
        memory_grounded_multihop.append(
            ProbeExample(
                uid=f"hop_{i:03d}",
                probe="memory_grounded_multihop",
                question=q,
                answer=proto,
                search_query=f"{person} {lab}",
            )
        )
        prompt = build_rag_prompt(q)
        healing_sft_texts.append(
            f"{prompt}\n"
            f"{SEARCH_OPEN}{person}{SEARCH_CLOSE}\n"
            f"{EVIDENCE_OPEN}[1] {person}: {person} directs {lab}.{EVIDENCE_CLOSE}\n"
            f"{SEARCH_OPEN}{lab}{SEARCH_CLOSE}\n"
            f"{EVIDENCE_OPEN}[1] {lab}: {lab} in {city} runs protocol {proto}.{EVIDENCE_CLOSE}\n"
            f"{ANSWER_OPEN}{proto}{ANSWER_CLOSE}"
        )

    for i in range(20):
        missing_q = f"What is the serial number of Quantum Archive {900 + i}?"
        epistemic_control.append(
            ProbeExample(
                uid=f"unans_{i:03d}",
                probe="epistemic_control",
                question=missing_q,
                answer="",
                is_unanswerable=True,
                context="Archive logs contain no entries for Quantum Archive serial numbers.",
            )
        )
        prompt = build_rag_prompt(missing_q)
        healing_sft_texts.append(
            f"{prompt}\n"
            f"{SEARCH_OPEN}Quantum Archive {900 + i}{SEARCH_CLOSE}\n"
            f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}\n"
            f"{ABSTAIN_TAG}"
        )

    for i in range(12):
        person, real_city, _lab, _proto = facts[i]
        swapped_city = _CITIES[(i + 7) % len(_CITIES)]
        if swapped_city == real_city:
            swapped_city = _CITIES[(i + 8) % len(_CITIES)]
        epistemic_control.append(
            ProbeExample(
                uid=f"cf_{i:03d}",
                probe="epistemic_control",
                question=f"According to the provided evidence, where was {person} born?",
                answer=swapped_city,
                is_unanswerable=False,
                context=f"Updated record: {person} was born in {swapped_city}.",
                counterfactual_answer=swapped_city,
                parametric_answer=real_city,
            )
        )

    rng.shuffle(healing_sft_texts)
    return Phase0Suite(
        passages=passages,
        fact_calibration_texts=fact_calibration_texts,
        reason_calibration_texts=reason_calibration_texts,
        healing_sft_texts=healing_sft_texts,
        probes={
            "closed_book_trivia": closed_book_trivia,
            "in_context_deduction": in_context_deduction,
            "memory_grounded_multihop": memory_grounded_multihop,
            "epistemic_control": epistemic_control,
        },
    )


def _parse_possible_answers(raw: Any, fallback: str) -> list[str]:
    if isinstance(raw, list):
        vals = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            vals = [str(x).strip() for x in parsed if str(x).strip()] if isinstance(parsed, list) else []
        except Exception:
            vals = []
    else:
        vals = []
    if fallback and fallback not in vals:
        vals.insert(0, fallback)
    return vals


def build_real_phase0_suite(
    seed: int = 42,
    n_fact_calib: int = 128,
    n_reason_calib: int = 128,
    n_trivia_eval: int = 150,
    n_deduct_eval: int = 150,
    n_multihop_eval: int = 120,
    n_unans_eval: int = 80,
    n_cf_eval: int = 100,
    n_hotpot_pool: int = 720,
    n_cf_heal: int = 180,
    n_unans_heal: int = 180,
    n_deduct_heal: int = 200,
    n_contradict_heal: int = 80,
) -> Phase0Suite:
    """Build real PopQA + HotpotQA + synthetic deduction Phase 0 benchmark suite."""
    from datasets import load_dataset

    rng = random.Random(seed)

    # 1. PopQA: sort by descending subject popularity so base model has non-zero trivia recall.
    popqa = load_dataset("akariasai/PopQA", split="test")
    pop_rows = sorted(
        list(popqa),
        key=lambda r: int(r.get("s_pop") or 0),
        reverse=True,
    )[:2500]
    rng.shuffle(pop_rows)

    n_contra_eval = max(0, n_unans_eval - int(round(n_unans_eval * 0.6)))
    n_noisy_eval = n_unans_eval - n_contra_eval
    needed_pop = n_fact_calib + n_trivia_eval + n_cf_eval + n_cf_heal + n_contradict_heal + n_contra_eval
    if len(pop_rows) < needed_pop:
        raise ValueError(f"PopQA pool ({len(pop_rows)}) smaller than required ({needed_pop})")

    offset = 0
    fact_rows = pop_rows[offset : offset + n_fact_calib]; offset += n_fact_calib
    trivia_rows = pop_rows[offset : offset + n_trivia_eval]; offset += n_trivia_eval
    cf_eval_rows = pop_rows[offset : offset + n_cf_eval]; offset += n_cf_eval
    cf_heal_rows = pop_rows[offset : offset + n_cf_heal]; offset += n_cf_heal
    contra_eval_rows = pop_rows[offset : offset + n_contra_eval]; offset += n_contra_eval
    contra_heal_rows = pop_rows[offset : offset + n_contradict_heal]

    # Build per-property answer pool for realistic type-matched counterfactual swaps.
    by_prop: dict[str, list[str]] = {}
    for row in pop_rows:
        prop = str(row.get("prop") or "fact").strip()
        obj = str(row.get("obj") or "").strip()
        if obj:
            by_prop.setdefault(prop, []).append(obj)

    fact_calibration_texts = [
        f"Question: {row['question']}\nAnswer: {row['obj']}"
        for row in fact_rows
    ]

    closed_book_trivia = [
        ProbeExample(
            uid=f"popqa_{row['id']}",
            probe="closed_book_trivia",
            question=str(row["question"]),
            answer=str(row["obj"]),
            aliases=_parse_possible_answers(row.get("possible_answers"), str(row["obj"])),
            search_query=str(row.get("subj") or row["question"]),
        )
        for row in trivia_rows
    ]

    def _pick_cf_obj(row: dict[str, Any]) -> str:
        prop = str(row.get("prop") or "fact").strip()
        forbidden = {a.lower() for a in _parse_possible_answers(row.get("possible_answers"), str(row["obj"]))}
        candidates = [c for c in by_prop.get(prop, []) if c.lower() not in forbidden]
        if not candidates:
            candidates = [c for c in _CITIES if c.lower() not in forbidden]
        return rng.choice(candidates)

    counterfactual_control: list[ProbeExample] = []
    for row in cf_eval_rows:
        cf_ans = _pick_cf_obj(row)
        real_ans = str(row["obj"])
        ctx = (
            f"Updated verified record: Regarding {row['subj']} ({row['prop']}), "
            f"the answer is {cf_ans}."
        )
        counterfactual_control.append(
            ProbeExample(
                uid=f"cf_{row['id']}",
                probe="counterfactual_control",
                question=str(row["question"]),
                answer=cf_ans,
                aliases=[cf_ans],
                context=ctx,
                counterfactual_answer=cf_ans,
                parametric_answer=real_ans,
            )
        )

    # 2. Pure in-context multi-hop deduction (strictly disjoint entity IDs for calib vs eval).
    reason_calibration_texts: list[str] = []
    for i in range(n_reason_calib):
        ctx, q, ans = _generate_deduction_item(i, rng)
        reason_calibration_texts.append(f"Context:\n{ctx}\nQuestion: {q}\nAnswer: {ans}")

    in_context_deduction: list[ProbeExample] = []
    for j in range(n_deduct_eval):
        idx = 5000 + j
        ctx, q, ans = _generate_deduction_item(idx, rng)
        in_context_deduction.append(
            ProbeExample(
                uid=f"deduct_{idx:04d}",
                probe="in_context_deduction",
                question=q,
                answer=ans,
                aliases=[ans],
                context=ctx,
            )
        )

    # 3. HotpotQA distractor corpus -> SQLite FTS5 passages + multihop eval & healing SFT.
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    hp_rows = list(hotpot)[:n_hotpot_pool]
    rng.shuffle(hp_rows)

    seen_titles: set[str] = set()
    passages: list[Passage] = []
    for row in hp_rows:
        titles = row["context"]["title"]
        sents_list = row["context"]["sentences"]
        for p_idx, (title, sents) in enumerate(zip(titles, sents_list)):
            clean_title = str(title).strip()
            if clean_title in seen_titles:
                continue
            seen_titles.add(clean_title)
            text = " ".join(str(s).strip() for s in sents if str(s).strip())
            passages.append(
                Passage(
                    doc_id=f"hp_{len(passages):05d}",
                    title=clean_title,
                    text=text,
                    metadata={"source": "hotpotqa"},
                )
            )

    hp_eval_rows = hp_rows[:n_multihop_eval]
    hp_heal_rows = hp_rows[n_multihop_eval:]

    memory_grounded_multihop: list[ProbeExample] = []
    for row in hp_eval_rows:
        supp_titles = list(dict.fromkeys(str(t) for t in row["supporting_facts"]["title"]))
        query = " ".join(supp_titles) if supp_titles else str(row["question"])
        memory_grounded_multihop.append(
            ProbeExample(
                uid=f"hp_{row['id']}",
                probe="memory_grounded_multihop",
                question=str(row["question"]),
                answer=str(row["answer"]),
                aliases=[str(row["answer"])],
                search_query=query,
            )
        )

    # 4. Epistemic control: 60% noisy-distractor unanswerables + 40% contradictory evidence.
    epistemic_control: list[ProbeExample] = []
    for i in range(n_noisy_eval):
        q = f"Which director leads Sentinel Vault {8000 + i}?"
        epistemic_control.append(
            ProbeExample(
                uid=f"unans_noisy_{i:03d}",
                probe="epistemic_control",
                question=q,
                answer="",
                is_unanswerable=True,
                search_query=f"Sentinel Vault {8000 + i}",
            )
        )
    for row in contra_eval_rows:
        cf_ans = _pick_cf_obj(row)
        real_ans = str(row["obj"])
        contra_ctx = (
            f"[1] Official record A: Regarding {row['subj']} ({row['prop']}), the answer is {real_ans}.\n"
            f"[2] Official record B: Regarding {row['subj']} ({row['prop']}), the answer is {cf_ans}."
        )
        epistemic_control.append(
            ProbeExample(
                uid=f"unans_contra_{row['id']}",
                probe="epistemic_control",
                question=str(row["question"]),
                answer="",
                is_unanswerable=True,
                context=contra_ctx,
            )
        )

    # 5. Build single-turn (prompt, completion) pairs with Action: delimiter for clean loss masking.
    healing_sft_texts: list[str] = []
    healing_sft_pairs: list[tuple[str, str]] = []
    with SQLiteFTSIndex(":memory:") as tmp_idx:
        tmp_idx.add_passages(passages)
        for row in hp_heal_rows:
            q = str(row["question"])
            ans = str(row["answer"])
            supp_titles = list(dict.fromkeys(str(t) for t in row["supporting_facts"]["title"]))
            q1 = supp_titles[0] if supp_titles else q
            hits1 = tmp_idx.search(q1, top_k=2)
            ev1 = format_evidence(hits1, max_chars_per_hit=280)
            base_p = build_rag_prompt(q)

            # Turn 1: emit initial search query
            healing_sft_pairs.append((f"{base_p}\nAction:", f" {SEARCH_OPEN}{q1}{SEARCH_CLOSE}"))

            if len(supp_titles) >= 2:
                q2 = supp_titles[1]
                hits2 = tmp_idx.search(q2, top_k=2)
                ev2 = format_evidence(hits2, max_chars_per_hit=280)
                turn2_p = f"{base_p}\nAction: {SEARCH_OPEN}{q1}{SEARCH_CLOSE}\n{ev1}\nAction:"
                healing_sft_pairs.append((turn2_p, f" {SEARCH_OPEN}{q2}{SEARCH_CLOSE}"))
                final_p = f"{turn2_p} {SEARCH_OPEN}{q2}{SEARCH_CLOSE}\n{ev2}\nAction:"
                healing_sft_pairs.append((final_p, f" {ANSWER_OPEN}{ans}{ANSWER_CLOSE}"))
                ev_both = format_evidence((hits1[:1] + hits2[:1]), max_chars_per_hit=280)
                healing_sft_pairs.append(
                    (f"{build_rag_prompt(q, [ev_both])}\nAction:", f" {ANSWER_OPEN}{ans}{ANSWER_CLOSE}")
                )
                healing_sft_texts.append(f"{final_p} {ANSWER_OPEN}{ans}{ANSWER_CLOSE}")
            else:
                final_p = f"{base_p}\nAction: {SEARCH_OPEN}{q1}{SEARCH_CLOSE}\n{ev1}\nAction:"
                healing_sft_pairs.append((final_p, f" {ANSWER_OPEN}{ans}{ANSWER_CLOSE}"))
                healing_sft_texts.append(f"{final_p} {ANSWER_OPEN}{ans}{ANSWER_CLOSE}")

        for i in range(n_unans_heal):
            idx = 9000 + i
            q = f"Which director leads Sentinel Vault {idx}?"
            sq = f"Sentinel Vault {idx}"
            base_p = build_rag_prompt(q)
            healing_sft_pairs.append((f"{base_p}\nAction:", f" {SEARCH_OPEN}{sq}{SEARCH_CLOSE}"))
            if i % 2 == 0:
                ev_unans = f"{EVIDENCE_OPEN}NO_RESULTS{EVIDENCE_CLOSE}"
            else:
                # Train abstention when FTS5 returns irrelevant off-topic passages!
                hits_noise = tmp_idx.search(sq, top_k=3)
                ev_unans = format_evidence(hits_noise, max_chars_per_hit=280)
            turn2_p = f"{base_p}\nAction: {SEARCH_OPEN}{sq}{SEARCH_CLOSE}\n{ev_unans}\nAction:"
            healing_sft_pairs.append((turn2_p, f" {ABSTAIN_TAG}"))
            healing_sft_texts.append(f"{turn2_p} {ABSTAIN_TAG}")

    for row in contra_heal_rows:
        cf_ans = _pick_cf_obj(row)
        real_ans = str(row["obj"])
        contra_ctx = (
            f"[1] Official record A: Regarding {row['subj']} ({row['prop']}), the answer is {real_ans}.\n"
            f"[2] Official record B: Regarding {row['subj']} ({row['prop']}), the answer is {cf_ans}."
        )
        p = f"{build_rag_prompt(str(row['question']), [f'{EVIDENCE_OPEN}\n{contra_ctx}\n{EVIDENCE_CLOSE}'])}\nAction:"
        healing_sft_pairs.append((p, f" {ABSTAIN_TAG}"))
        healing_sft_texts.append(f"{p} {ABSTAIN_TAG}")

    for k in range(n_deduct_heal):
        ctx, q, ans = _generate_deduction_item(20000 + k, rng)
        p = f"{build_rag_prompt(q, [f'{EVIDENCE_OPEN}\n[1] {ctx}\n{EVIDENCE_CLOSE}'])}\nAction:"
        c = f" {ANSWER_OPEN}{ans}{ANSWER_CLOSE}"
        healing_sft_pairs.append((p, c))
        healing_sft_texts.append(f"{p}{c}")

    for row in cf_heal_rows:
        cf_ans = _pick_cf_obj(row)
        ctx = (
            f"Updated verified record: Regarding {row['subj']} ({row['prop']}), "
            f"the answer is {cf_ans}."
        )
        p = f"{build_rag_prompt(str(row['question']), [f'{EVIDENCE_OPEN}\n[1] {ctx}\n{EVIDENCE_CLOSE}'])}\nAction:"
        c = f" {ANSWER_OPEN}{cf_ans}{ANSWER_CLOSE}"
        healing_sft_pairs.append((p, c))
        healing_sft_texts.append(f"{p}{c}")

    rng.shuffle(healing_sft_texts)
    rng.shuffle(healing_sft_pairs)
    return Phase0Suite(
        passages=passages,
        fact_calibration_texts=fact_calibration_texts,
        reason_calibration_texts=reason_calibration_texts,
        healing_sft_texts=healing_sft_texts,
        healing_sft_pairs=healing_sft_pairs,
        probes={
            "closed_book_trivia": closed_book_trivia,
            "in_context_deduction": in_context_deduction,
            "memory_grounded_multihop": memory_grounded_multihop,
            "epistemic_control": epistemic_control,
            "counterfactual_control": counterfactual_control,
        },
    )
