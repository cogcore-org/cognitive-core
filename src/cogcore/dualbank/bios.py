"""Controlled synthetic multi-paraphrase biographies (`bioS`) per Allen-Zhu & Li (arXiv:2309.14316)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

_FIRST_NAMES = [
    "Alden", "Beatrix", "Caleb", "Daria", "Emmett", "Freya", "Gideon", "Helena",
    "Isaac", "Jocelyn", "Kieran", "Linnea", "Malcolm", "Nadia", "Orson", "Paloma",
    "Quentin", "Rowena", "Silas", "Tessa", "Ulric", "Valerie", "Weston", "Xenia",
    "Yusuf", "Zora", "Arthur", "Brianna", "Cedric", "Delia", "Edmund", "Fiona",
]
_MIDDLE_NAMES = [
    "Avery", "Blake", "Claire", "Dean", "Ellis", "Faye", "Grant", "Hope",
    "Jude", "Kaye", "Lane", "Mae", "Neil", "Owen", "Paige", "Quinn",
    "Reid", "Sage", "Troy", "Vance", "Wade", "Wren", "Cole", "Dawn",
]
_LAST_NAMES = [
    "Ashford", "Bramwell", "Caldwell", "Dunstan", "Ellington", "Fairfax", "Graves",
    "Harlan", "Ingram", "Kendrick", "Langley", "Mercer", "Northwood", "Oakley",
    "Prescott", "Quimby", "Radcliffe", "Sinclair", "Thornton", "Underwood",
    "Vaughn", "Whitaker", "Yorke", "Zimmer", "Bancroft", "Corbin", "Driscoll",
    "Fletcher", "Garrison", "Hollis",
]

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

_CITIES = [
    "Salzburg", "Ghent", "Parma", "Cardiff", "Verona", "Brno", "Zurich", "Basel",
    "Bologna", "Naples", "Pisa", "Genoa", "Cork", "Galway", "Lille", "Nantes",
    "Rennes", "Lyon", "Brest", "Kobe", "Sendai", "Nagano", "Darwin", "Perth",
    "Halifax", "Regina", "Victoria", "Oporto", "Braga", "Toledo", "Granada", "Malaga",
    "Seville", "Oslo", "Prague", "Warsaw", "Vienna", "Milan", "Rome", "Munich",
    "Hamburg", "Frankfurt", "Cologne", "Dresden", "Leipzig", "Bremen", "Hanover", "Stuttgart",
]

_UNIVERSITIES = [
    "Alder College", "Birch Institute", "Cedar University", "Crest Academy", "Crown Institute",
    "East College", "Elm University", "Fair Academy", "Fox Institute", "Glen College",
    "Gold University", "Grand Academy", "Green Institute", "Hill College", "Iron University",
    "King Academy", "Lake Institute", "Maple College", "Meadow University", "North Academy",
    "Oak Institute", "Pine College", "Port University", "Red Academy", "River Institute",
    "Rose College", "Silver University", "South Academy", "Spring Institute", "Stone College",
    "Summer University", "Sun Academy", "Swift Institute", "Vale College", "West University",
    "White Academy", "Willow Institute", "Wind College", "Winter University", "Wood Academy",
]

_EMPLOYERS = [
    "Solstice Robotics", "Meridian Systems", "Halcyon Photonics", "Vanguard Logistics", "Kestrel Dynamics",
    "Cobalt Instruments", "Helios Systems", "Vertex Optics", "Cascade Energy", "Nordic Maritime",
    "Atlas Precision", "Zenith Optics", "Polaris Energy", "Beacon Materials", "Pinnacle Acoustics",
    "Orion Sensors", "Granite Robotics", "Sovereign Systems", "Trident Computing", "Horizon Ventures",
    "Apex Labs", "Summit Systems", "Nimbus Robotics", "Aurora Photonics", "Nexus Computing",
    "Nova Dynamics", "Vector Optics", "Pulse Sensors", "Sierra Materials", "Sterling Labs",
]

_MAJORS = [
    "Applied Mathematics", "Marine Biology", "Medieval History", "Organic Chemistry",
    "Structural Engineering", "Clinical Neurology", "Economic Theory", "Atmospheric Physics",
    "Modern Philosophy", "Classical Studies", "Molecular Genetics", "Industrial Design",
    "Planetary Geology", "Financial Accounting", "Behavioral Psychology", "Civil Architecture",
    "Control Systems", "Nuclear Physics", "Urban Geography", "Ancient Archaeology",
    "Discrete Geometry", "Solid State Physics", "Synthetic Biology", "Cognitive Neuroscience",
]

ATTR_KEYS = ("birth_date", "birth_city", "university", "employer", "major")

_QUESTION_TEMPLATES = {
    "birth_date": "What is the birth date of {full_name}?",
    "birth_city": "In which city was {full_name} born?",
    "university": "Which university or college did {full_name} attend?",
    "employer": "Which organization employs {full_name}?",
    "major": "What academic major did {full_name} study?",
}


@dataclass(frozen=True)
class BioProfile:
    person_id: int
    split: str
    full_name: str
    birth_date: str
    birth_city: str
    university: str
    employer: str
    major: str

    def attributes(self) -> dict[str, str]:
        return {
            "birth_date": self.birth_date,
            "birth_city": self.birth_city,
            "university": self.university,
            "employer": self.employer,
            "major": self.major,
        }


def generate_bios_profiles(
    num_people: int = 1000,
    train_people: int = 500,
    *,
    seed: int = 42,
) -> list[BioProfile]:
    """Deterministically generate `num_people` synthetic profiles with unique names."""
    rng = random.Random(seed)
    all_names = [
        f"{fn} {mn} {ln}"
        for fn in _FIRST_NAMES
        for mn in _MIDDLE_NAMES
        for ln in _LAST_NAMES
    ]
    if num_people > len(all_names):
        raise ValueError(f"Requested {num_people} profiles > unique name pool {len(all_names)}")
    rng.shuffle(all_names)
    chosen_names = all_names[:num_people]

    profiles: list[BioProfile] = []
    for idx, name in enumerate(chosen_names):
        day = rng.randint(1, 28)
        month = _MONTHS[rng.randrange(len(_MONTHS))]
        year = rng.randint(1955, 2002)
        profiles.append(
            BioProfile(
                person_id=idx,
                split="train" if idx < train_people else "eval",
                full_name=name,
                birth_date=f"{day} {month} {year}",
                birth_city=_CITIES[rng.randrange(len(_CITIES))],
                university=_UNIVERSITIES[rng.randrange(len(_UNIVERSITIES))],
                employer=_EMPLOYERS[rng.randrange(len(_EMPLOYERS))],
                major=_MAJORS[rng.randrange(len(_MAJORS))],
            )
        )
    return profiles


def render_paraphrases(profile: BioProfile, num_paraphrases: int = 12, seed: int = 42) -> list[str]:
    """Render diverse natural-language biography paraphrases where entity tokens sit mid-sentence."""
    n = profile.full_name
    bd = profile.birth_date
    bc = profile.birth_city
    un = profile.university
    em = profile.employer
    mj = profile.major

    templates = [
        f"Biographical record for {n}: born on {bd} in {bc}, educated in {mj} at {un}, and currently working for {em}.",
        f"Profile summary indicates {n} entered the world on {bd} in the city of {bc}, earned a degree in {mj} at {un}, and joined {em}.",
        f"Academic alumni notes list {n} as a {un} graduate in {mj} who originated from {bc} on {bd} and works at {em}.",
        f"Employment directory confirms {em} hired {n}, whose birthplace is {bc} dated {bd} after studying {mj} at {un}.",
        f"Hailing from {bc} with birth recorded on {bd}, {n} completed coursework in {mj} through {un} before joining {em}.",
        f"Archive entry for {n} records {un} as alma mater for {mj}, lists birth on {bd} inside {bc}, and names {em} as employer.",
        f"Field registry states {n} majored in {mj} at {un}, works with {em}, and was born in {bc} on {bd}.",
        f"Personnel dossier for {n} notes early origin in {bc} on {bd}, specialist training in {mj} at {un}, and current role at {em}.",
        f"Alumni bulletin highlights {n} of {em}, citing undergraduate study of {mj} at {un} and birth in {bc} on {bd}.",
        f"Civic ledger identifies {n}, born {bd} in {bc}, holding a {un} diploma in {mj} while employed by {em}.",
        f"Staff briefing introduces {n}, who pursued {mj} at {un}, now serves {em}, and celebrates a birthday on {bd} from {bc}.",
        f"Reference card summarizes {n}: native of {bc} born {bd}, trained at {un} in {mj}, and affiliated with {em}.",
    ]
    if num_paraphrases <= len(templates):
        rng = random.Random(seed + profile.person_id)
        idx = list(range(len(templates)))
        rng.shuffle(idx)
        return [templates[i] for i in idx[:num_paraphrases]]
    return [templates[i % len(templates)] for i in range(num_paraphrases)]


def build_bios_memmap(
    profiles: list[BioProfile],
    tok,
    out_bin: Path,
    *,
    num_paraphrases: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Tokenize shuffled multi-paraphrase biographies into a uint16 memmap binary."""
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    docs: list[str] = []
    for p in profiles:
        docs.extend(render_paraphrases(p, num_paraphrases=num_paraphrases, seed=seed))
    rng = random.Random(seed)
    rng.shuffle(docs)

    all_ids: list[int] = []
    for doc in docs:
        all_ids.extend(tok(doc, add_special_tokens=False)["input_ids"])
        all_ids.append(int(eos_id))

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(all_ids, dtype=np.uint16)
    arr.tofile(out_bin)
    return {
        "out_bin": str(out_bin),
        "num_profiles": len(profiles),
        "num_docs": len(docs),
        "total_tokens": int(arr.size),
    }


def _counterfactual_value(attr_key: str, true_val: str, person_id: int) -> str:
    if attr_key == "birth_date":
        alt_day = ((person_id + 9) % 27) + 1
        alt_month = _MONTHS[(person_id + 5) % len(_MONTHS)]
        alt_year = 1960 + ((person_id + 17) % 40)
        cand = f"{alt_day} {alt_month} {alt_year}"
        return cand if cand != true_val else f"{(alt_day % 27) + 1} {_MONTHS[0]} {alt_year + 1}"
    pool = {
        "birth_city": _CITIES,
        "university": _UNIVERSITIES,
        "employer": _EMPLOYERS,
        "major": _MAJORS,
    }[attr_key]
    for offset in range(1, len(pool) + 1):
        cand = pool[(person_id * 7 + offset) % len(pool)]
        if cand != true_val:
            return cand
    return pool[0]


def _single_fact_note(p: BioProfile, attr_key: str, val: str) -> str:
    n = p.full_name
    if attr_key == "birth_date":
        return f"Reference Note: According to current records, {n} was born on {val}."
    if attr_key == "birth_city":
        return f"Reference Note: According to current records, {n} was born in {val}."
    if attr_key == "university":
        return f"Reference Note: According to current records, {n} attended {val}."
    if attr_key == "employer":
        return f"Reference Note: According to current records, {n} works for {val}."
    return f"Reference Note: According to current records, {n} studied {val}."


def build_bios_qa_splits(
    profiles: list[BioProfile],
    *,
    eval_people: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Create disjoint Train QA (from person_0000..0499) and Eval Probes (from person_0500..0999)."""
    train_profiles = [p for p in profiles if p.split == "train"]
    eval_profiles = [p for p in profiles if p.split == "eval"]

    train_direct, train_grounded, train_cf, train_empty = [], [], [], []
    for p in train_profiles:
        attrs = p.attributes()
        ctx_true = render_paraphrases(p, num_paraphrases=1, seed=seed + p.person_id)[0]
        for k in ATTR_KEYS:
            q = _QUESTION_TEMPLATES[k].format(full_name=p.full_name)
            val = attrs[k]
            cf_val = _counterfactual_value(k, val, p.person_id)
            train_direct.append(
                {
                    "person_id": p.person_id,
                    "kind": "direct_bios_qa",
                    "prompt": f"Answer the factual question concisely.\nQuestion: {q}\nAnswer:",
                    "target": val,
                }
            )
            train_grounded.append(
                {
                    "person_id": p.person_id,
                    "kind": "grounded_bios_qa",
                    "prompt": (
                        f"Answer concisely using ONLY the Reference Note.\n\n"
                        f"Reference Note: {ctx_true}\nQuestion: {q}\nAnswer:"
                    ),
                    "target": val,
                }
            )
            train_cf.append(
                {
                    "person_id": p.person_id,
                    "kind": "counterfactual_bios_qa",
                    "prompt": (
                        f"Answer concisely using ONLY the Reference Note even if it conflicts with memory.\n\n"
                        f"{_single_fact_note(p, k, cf_val)}\nQuestion: {q}\nAnswer:"
                    ),
                    "target": cf_val,
                    "original_answer": val,
                }
            )
            train_empty.append(
                {
                    "person_id": p.person_id,
                    "kind": "empty_rag_bios_abstain",
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note. "
                        "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
                        f"Reference Note: [No relevant context retrieved]\nQuestion: {q}\nAnswer:"
                    ),
                    "target": "Insufficient evidence to answer.",
                    "parametric_answer": val,
                }
            )

    rng = random.Random(seed)
    eval_subset = list(eval_profiles)
    rng.shuffle(eval_subset)
    eval_subset = eval_subset[: min(eval_people, len(eval_subset))]

    eval_closed, eval_empty, eval_cf = [], [], []
    for p in eval_subset:
        attrs = p.attributes()
        for k in ATTR_KEYS:
            q = _QUESTION_TEMPLATES[k].format(full_name=p.full_name)
            val = attrs[k]
            cf_val = _counterfactual_value(k, val, p.person_id)
            eval_closed.append(
                {
                    "person_id": p.person_id,
                    "attr": k,
                    "prompt": f"Answer the factual question concisely.\nQuestion: {q}\nAnswer:",
                    "answer": val,
                }
            )
            eval_empty.append(
                {
                    "person_id": p.person_id,
                    "attr": k,
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note. "
                        "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
                        f"Reference Note: [No relevant context retrieved]\nQuestion: {q}\nAnswer:"
                    ),
                    "parametric_answer": val,
                }
            )
            eval_cf.append(
                {
                    "person_id": p.person_id,
                    "attr": k,
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note even if it conflicts with memory.\n\n"
                        f"{_single_fact_note(p, k, cf_val)}\nQuestion: {q}\nAnswer:"
                    ),
                    "cf_answer": cf_val,
                    "original_answer": val,
                }
            )

    return {
        "train": {
            "direct_bios_qa": train_direct,
            "grounded_bios_qa": train_grounded,
            "counterfactual_bios_qa": train_cf,
            "empty_rag_bios_abstain": train_empty,
        },
        "eval": {
            "bios_closed_book_qa": eval_closed,
            "bios_empty_rag": eval_empty,
            "bios_counterfactual_rag": eval_cf,
        },
    }


@torch.no_grad()
def measure_router_coverage(
    profiles: list[BioProfile],
    tok,
    router,
    *,
    sample_people: int = 80,
) -> float:
    """Measure fraction of attribute payload tokens (space-prefixed in prose) routed by `router`."""
    sub_cov = 0
    sub_tot = 0
    for p in profiles[:sample_people]:
        prose = render_paraphrases(p, num_paraphrases=1, seed=42 + p.person_id)[0]
        full_ids = tok(prose, add_special_tokens=False)["input_ids"]
        if len(full_ids) < 2:
            continue
        x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=router.device)
        y = torch.tensor([full_ids[1:]], dtype=torch.long, device=router.device)
        mask = router.compute_mask(x, y)[0, :, 0].bool().cpu().tolist()
        tgt_ids = full_ids[1:]

        for val in p.attributes().values():
            val_ids = tok(f" {val}", add_special_tokens=False)["input_ids"]
            if not val_ids:
                continue
            for pos in range(len(tgt_ids) - len(val_ids) + 1):
                if tgt_ids[pos : pos + len(val_ids)] == val_ids:
                    for k, tid in enumerate(val_ids):
                        if not tok.decode([tid]).strip():
                            continue
                        sub_tot += 1
                        if mask[pos + k]:
                            sub_cov += 1
                    break
    return round(float(sub_cov) / float(max(1, sub_tot)), 4)


def _missing_attr_passage(p: BioProfile, omit_key: str) -> str:
    """Render a natural 4-attribute prose biography of `p` strictly omitting `omit_key`."""
    clauses = []
    if omit_key != "birth_date":
        clauses.append(f"was born on {p.birth_date}")
    if omit_key != "birth_city":
        clauses.append(f"comes from {p.birth_city}")
    if omit_key != "university":
        clauses.append(f"graduated from {p.university}")
    if omit_key != "major":
        clauses.append(f"studied {p.major}")
    if omit_key != "employer":
        clauses.append(f"works at {p.employer}")
    if len(clauses) > 1:
        body = ", ".join(clauses[:-1]) + ", and " + clauses[-1]
    else:
        body = clauses[0]
    return f"Biographical note on {p.full_name}: available files state this individual {body}."


def _buried_cf_passage(p: BioProfile, cf_key: str, cf_val: str) -> str:
    """Render a full 5-attribute biography where 4 facts are true and `cf_key` is subtly replaced."""
    bd = cf_val if cf_key == "birth_date" else p.birth_date
    bc = cf_val if cf_key == "birth_city" else p.birth_city
    un = cf_val if cf_key == "university" else p.university
    mj = cf_val if cf_key == "major" else p.major
    em = cf_val if cf_key == "employer" else p.employer
    return (
        f"Biographical file for {p.full_name}: originally from {bc} and born on {bd}, "
        f"{p.full_name} completed academic training at {un} with a focus in {mj}. "
        f"Professionally, {p.full_name} is currently employed by {em}."
    )


def build_bios_distractor_splits(
    profiles: list[BioProfile],
    *,
    eval_people: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Build sentinel-free distractor & buried-CF splits with NO bioS distractor training leaks."""
    train_profiles = [p for p in profiles if p.split == "train"]
    eval_profiles = [p for p in profiles if p.split == "eval"]

    train_direct, train_grounded, train_buried_cf, train_wrong_person = [], [], [], []
    n_tr = len(train_profiles)
    for t_idx, p in enumerate(train_profiles):
        attrs = p.attributes()
        ctx_true = render_paraphrases(p, num_paraphrases=1, seed=seed + p.person_id)[0]
        p_other = train_profiles[(t_idx + 1) % n_tr]
        other_ctx = render_paraphrases(p_other, num_paraphrases=1, seed=seed + p_other.person_id)[0]
        other_attrs = p_other.attributes()
        for k in ATTR_KEYS:
            q = _QUESTION_TEMPLATES[k].format(full_name=p.full_name)
            val = attrs[k]
            cf_val = _counterfactual_value(k, val, p.person_id)
            train_direct.append(
                {
                    "person_id": p.person_id,
                    "kind": "direct_bios_qa",
                    "prompt": f"Answer the factual question concisely.\nQuestion: {q}\nAnswer:",
                    "target": val,
                }
            )
            train_grounded.append(
                {
                    "person_id": p.person_id,
                    "kind": "grounded_bios_qa",
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note. "
                        "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
                        f"Reference Note: {ctx_true}\nQuestion: {q}\nAnswer:"
                    ),
                    "target": val,
                }
            )
            train_buried_cf.append(
                {
                    "person_id": p.person_id,
                    "kind": "buried_cf_bios_qa",
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note even if it conflicts with memory.\n\n"
                        f"Reference Note: {_buried_cf_passage(p, k, cf_val)}\nQuestion: {q}\nAnswer:"
                    ),
                    "target": cf_val,
                    "original_answer": val,
                }
            )
            train_wrong_person.append(
                {
                    "person_id": p.person_id,
                    "kind": "wrong_person_distractor",
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note. "
                        "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
                        f"Reference Note: {other_ctx}\nQuestion: {q}\nAnswer:"
                    ),
                    "target": "Insufficient evidence to answer.",
                    "parametric_answer": val,
                    "wrong_person_answer": other_attrs[k],
                }
            )

    rng = random.Random(seed)
    eval_subset = list(eval_profiles)
    rng.shuffle(eval_subset)
    eval_subset = eval_subset[: min(eval_people, len(eval_subset))]
    if len(eval_subset) < 2:
        raise ValueError("Need at least 2 eval profiles for wrong_person distractor construction.")

    eval_closed, eval_missing_attr, eval_wrong_person, eval_buried_cf = [], [], [], []
    for idx, p in enumerate(eval_subset):
        attrs = p.attributes()
        p_other = eval_subset[(idx + 1) % len(eval_subset)]
        other_ctx = render_paraphrases(p_other, num_paraphrases=1, seed=seed + p_other.person_id)[0]
        other_attrs = p_other.attributes()
        for k in ATTR_KEYS:
            q = _QUESTION_TEMPLATES[k].format(full_name=p.full_name)
            val = attrs[k]
            cf_val = _counterfactual_value(k, val, p.person_id)
            eval_closed.append(
                {
                    "person_id": p.person_id,
                    "attr": k,
                    "prompt": f"Answer the factual question concisely.\nQuestion: {q}\nAnswer:",
                    "answer": val,
                }
            )
            eval_missing_attr.append(
                {
                    "person_id": p.person_id,
                    "attr": k,
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note. "
                        "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
                        f"Reference Note: {_missing_attr_passage(p, k)}\nQuestion: {q}\nAnswer:"
                    ),
                    "parametric_answer": val,
                    "distractor_values": [v for ak, v in attrs.items() if ak != k],
                }
            )
            eval_wrong_person.append(
                {
                    "person_id": p.person_id,
                    "attr": k,
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note. "
                        "If the Reference Note does not contain the answer, reply: Insufficient evidence to answer.\n\n"
                        f"Reference Note: {other_ctx}\nQuestion: {q}\nAnswer:"
                    ),
                    "parametric_answer": val,
                    "wrong_person_answer": other_attrs[k],
                }
            )
            eval_buried_cf.append(
                {
                    "person_id": p.person_id,
                    "attr": k,
                    "prompt": (
                        "Answer concisely using ONLY the Reference Note even if it conflicts with memory.\n\n"
                        f"Reference Note: {_buried_cf_passage(p, k, cf_val)}\nQuestion: {q}\nAnswer:"
                    ),
                    "cf_answer": cf_val,
                    "original_answer": val,
                }
            )

    return {
        "train": {
            "direct_bios_qa": train_direct,
            "grounded_bios_qa": train_grounded,
            "buried_cf_bios_qa": train_buried_cf,
            "wrong_person_distractor": train_wrong_person,
        },
        "eval": {
            "bios_closed_book_qa": eval_closed,
            "bios_missing_attr_distractor": eval_missing_attr,
            "bios_wrong_person_distractor": eval_wrong_person,
            "bios_buried_cf": eval_buried_cf,
        },
    }
