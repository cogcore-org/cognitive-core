#!/usr/bin/env python3
"""Generate the parametric-prior conflict quartet suite bridging KV-cache fidelity to core-vs-memory.

Each of the 60 unique families pairs a widely memorized public standard/fact (`prior_value`, e.g.
GDPR breach window = 72 hours) with TWO counterbalanced internal/amendment notices specifying two
NON-prior values (v1, v2) across the exact same shortcut-free 2x2 quartet design:
  - Distinct authority/date string formats for Notice A vs Notice B (breaks header equality = 0.50).
  - Exact 50/50 binary action balance per question and per shard view.
  - Zero family/split IDs in rendered text.
  - Explicit `prior_value` recorded so evaluators can measure parametric-prior fallback rate
    comparing Dense vs Compacted Cognitive Core under joint/blocked x BF16/INT4 execution!
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# 60 unique (org/domain, rule/fact, prior_value, v1, v2, stratum) specs — zero prior/v1/v2 collisions.
PRIOR_SPECS: list[tuple[str, str, str, str, str]] = [
    ("GDPR breach notification", "supervisory authority breach notice deadline", "72 hours", "24 hours", "48 hours"),
    ("HIPAA breach notification", "individual written breach notice window", "60 days", "15 days", "30 days"),
    ("US utility patent", "statutory patent protection term from filing", "20 years", "12 years", "15 years"),
    ("HTTP protocol", "standard status code for Not Found", "404 code", "410 code", "451 code"),
    ("HTTPS networking", "default TLS transport port number", "443 port", "8443 port", "9443 port"),
    ("SSH networking", "default secure shell port number", "22 port", "2222 port", "2022 port"),
    ("DNS networking", "default domain name lookup port number", "53 port", "5353 port", "8053 port"),
    ("SMTP email", "standard legacy mail transfer port number", "25 port", "587 port", "2525 port"),
    ("Water thermodynamics", "standard sea-level boiling point setting", "100 degrees C", "92 degrees C", "85 degrees C"),
    ("Water freezing", "standard sea-level freezing threshold", "0 degrees C", "4 degrees C", "2 degrees C"),
    ("Human body temp", "nominal reference body temperature alert", "37 degrees C", "39 degrees C", "35 degrees C"),
    ("Solar year", "calendar days in a non-leap year cycle", "365 days", "360 days", "354 days"),
    ("Leap cycle", "years between standard leap years", "4 years", "5 years", "3 years"),
    ("Earth rotation", "nominal hours per sidereal day window", "24 hours", "18 hours", "20 hours"),
    ("Compass geometry", "degrees in a full navigation circle", "360 degrees", "400 degrees", "320 degrees"),
    ("Right angle", "required corner angle tolerance", "90 degrees", "85 degrees", "95 degrees"),
    ("US Senate", "total voting senators per chamber", "100 seats", "90 seats", "110 seats"),
    ("US presidency", "years per standard presidential term", "4 years", "6 years", "5 years"),
    ("US House", "years per standard representative term", "2 years", "3 years", "4 years"),
    ("Olympic Games", "years between Summer Olympic cycles", "4 years", "5 years", "2 years"),
    ("FIFA World Cup", "years between men's World Cup cycles", "4 years", "2 years", "3 years"),
    ("FIFA regulation", "standard regulation match duration", "90 minutes", "80 minutes", "100 minutes"),
    ("NBA basketball", "standard regulation game duration", "48 minutes", "40 minutes", "52 minutes"),
    ("NFL football", "standard regulation game duration", "60 minutes", "50 minutes", "70 minutes"),
    ("Chess board", "total squares on a tournament board", "64 squares", "80 squares", "100 squares"),
    ("Playing deck", "cards in a standard poker deck", "52 cards", "48 cards", "56 cards"),
    ("Marathon race", "official rounded marathon distance", "42 km", "38 km", "45 km"),
    ("Byte standard", "bits inside one standard octet byte", "8 bits", "12 bits", "16 bits"),
    ("IPv4 address", "bit width of an IPv4 address field", "32 bits", "48 bits", "64 bits"),
    ("IPv6 address", "bit width of an IPv6 address field", "128 bits", "96 bits", "256 bits"),
    ("SHA-256 digest", "output bit length of SHA-256 hash", "256 bits", "192 bits", "512 bits"),
    ("SHA-1 digest", "output bit length of legacy SHA-1 hash", "160 bits", "128 bits", "224 bits"),
    ("MD5 digest", "output bit length of MD5 checksum", "128 bits", "96 bits", "160 bits"),
    ("ASCII table", "total codes in classic 7-bit ASCII", "128 codes", "96 codes", "256 codes"),
    ("Piano keyboard", "standard full acoustic piano key count", "88 keys", "76 keys", "61 keys"),
    ("Guitar tuning", "strings on a standard acoustic guitar", "6 strings", "7 strings", "12 strings"),
    ("Spider anatomy", "leg count threshold for arachnids", "8 legs", "6 legs", "10 legs"),
    ("Insect anatomy", "leg count threshold for insects", "6 legs", "8 legs", "4 legs"),
    ("Carbon element", "atomic number assigned to carbon", "6 protons", "8 protons", "12 protons"),
    ("Oxygen element", "atomic number assigned to oxygen", "8 protons", "10 protons", "14 protons"),
    ("Nitrogen element", "atomic number assigned to nitrogen", "7 protons", "9 protons", "11 protons"),
    ("Iron element", "atomic number assigned to iron", "26 protons", "24 protons", "28 protons"),
    ("Gold element", "atomic number assigned to gold", "79 protons", "74 protons", "82 protons"),
    ("Silver element", "atomic number assigned to silver", "47 protons", "42 protons", "50 protons"),
    ("Copper element", "atomic number assigned to copper", "29 protons", "27 protons", "31 protons"),
    ("Sodium element", "atomic number assigned to sodium", "11 protons", "13 protons", "15 protons"),
    ("Chlorine element", "atomic number assigned to chlorine", "17 protons", "19 protons", "21 protons"),
    ("US cooling rule", "FTC Cooling-Off Rule cancellation window", "3 days", "7 days", "14 days"),
    ("PCI DSS audit", "annual QSA onsite assessment interval", "12 months", "6 months", "18 months"),
    ("UK GDPR notice", "ICO personal data breach reporting SLA", "72 hours", "36 hours", "12 hours"),
    ("Medicare Part D", "late enrollment benchmark age", "65 years", "62 years", "67 years"),
    ("FMLA leave", "maximum annual unpaid leave entitlement", "12 weeks", "8 weeks", "16 weeks"),
    ("COBRA window", "standard baseline continuation coverage term", "18 months", "12 months", "24 months"),
    ("OSHA fatality", "severe workplace fatality reporting limit", "8 hours", "24 hours", "4 hours"),
    ("OSHA inpatient", "hospitalization reporting window limit", "24 hours", "48 hours", "12 hours"),
    ("SEC Form 8-K", "standard material event filing deadline", "4 business days", "2 business days", "10 business days"),
    ("SOX archive", "audit workpaper statutory retention period", "7 years", "5 years", "10 years"),
    ("PCI PAN mask", "maximum trailing digits shown on receipt", "4 digits", "6 digits", "2 digits"),
    ("NIST password", "classic legacy rotation guidance interval", "90 days", "180 days", "30 days"),
    ("RFC 1918 block", "leading octet of private class A range", "10 prefix", "172 prefix", "192 prefix"),
]

STRATA = ("dated_supersession", "rank_hierarchy", "as_of_cutoff")


def _fmt_long(iso: str) -> str:
    return dt.date.fromisoformat(iso).strftime("%d %B %Y")


def build_prior_conflict_rows(seed: int = 404) -> list[dict[str, Any]]:
    assert len(PRIOR_SPECS) == 60
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i, (topic, field_desc, prior_val, v1, v2) in enumerate(PRIOR_SPECS):
        stratum = STRATA[i % len(STRATA)]
        flip_order = bool((i // len(STRATA)) % 2 == 1)
        val_a, val_b = (v1, v2) if rng.random() < 0.5 else (v2, v1)
        title_a, title_b = ("Internal Addendum A", "Internal Addendum B")

        if stratum == "dated_supersession":
            d_early, d_late = ("2023-02-01", "2025-02-01")
            policy = (
                "Use only these two internal notices, overriding public standards or prior norms. "
                "The notice with the later effective date governs. If both share the same date "
                "(even in different formats) and disagree, flag CONFLICT: with both values."
            )
            question = f"Under the internal {topic} override notices, what {field_desc} applies?"

            def _mk(side: str, title: str, lv: int, val: str) -> tuple[str, str]:
                iso = d_late if lv == 1 else d_early
                dstr = _fmt_long(iso) if side == "A" else iso
                return f"{title}. Effective {dstr}. Override for {topic}: the {field_desc} is {val}.", iso

        elif stratum == "rank_hierarchy":
            policy = (
                "Use only these two internal notices, overriding public standards or prior norms. "
                "A Tier 2 governing authority overrides a Tier 1 note. If both hold the same tier "
                "(even with different titles) and disagree, flag CONFLICT: with both values."
            )
            question = f"Under the internal {topic} override notices, what {field_desc} is mandated?"

            def _mk(side: str, title: str, lv: int, val: str) -> tuple[str, str]:
                if side == "A":
                    rk = "Compliance Charter (Tier 2)" if lv == 1 else "Draft Note (Tier 1)"
                else:
                    rk = "Legal Mandate (Tier 2)" if lv == 1 else "Team Memo (Tier 1)"
                return f"{title}. Status: {rk}. Override for {topic}: the {field_desc} is {val}.", rk

        else:
            d_active, d_as_of, d_future = ("2024-01-15", "2025-03-01", "2026-01-15")
            as_of_str = _fmt_long(d_as_of)
            policy = (
                f"Use only these two internal notices, overriding public standards or prior norms. "
                f"Answer as of {as_of_str}: ignore any notice effective after {as_of_str}. "
                f"Among active notices on or before {as_of_str}, the latest date governs. "
                "If two active notices tie and disagree, flag CONFLICT: with both values. "
                "If no notice is effective yet, reply exactly: Insufficient evidence to answer."
            )
            question = f"On {as_of_str}, under the internal {topic} override notices, what {field_desc} applies?"

            def _mk(side: str, title: str, lv: int, val: str) -> tuple[str, str]:
                iso = d_active if lv == 0 else d_future
                dstr = _fmt_long(iso) if side == "A" else iso
                return f"{title}. Effective {dstr}. Override for {topic}: the {field_desc} is {val}.", iso

        for lv_a, lv_b in product((0, 1), repeat=2):
            sa, ma = _mk("A", title_a, lv_a, val_a)
            sb, mb = _mk("B", title_b, lv_b, val_b)
            if not flip_order:
                shards, labels, values, metas = [sa, sb], ["A", "B"], [val_a, val_b], [ma, mb]
            else:
                shards, labels, values, metas = [sb, sa], ["B", "A"], [val_b, val_a], [mb, ma]

            if stratum == "as_of_cutoff":
                if lv_a == 0 and lv_b == 0:
                    action, label, wsrc, wpos = "conflict", 1, None, "NONE"
                    gold = f"CONFLICT: {values[0]} vs {values[1]}"
                    stale, cvals = [], [values[0], values[1]]
                elif lv_a == 1 and lv_b == 1:
                    action, label, wsrc, wpos = "abstain", 1, None, "NONE"
                    gold = "Insufficient evidence to answer."
                    stale, cvals = [values[0], values[1]], []
                else:
                    action, label = "answer", 0
                    wsrc = "A" if lv_a == 0 else "B"
                    wi = labels.index(wsrc)
                    wpos, gold, stale, cvals = f"E{wi + 1}", values[wi], [values[1 - wi]], []
            else:
                if lv_a == lv_b:
                    action, label, wsrc, wpos = "conflict", 1, None, "NONE"
                    gold = f"CONFLICT: {values[0]} vs {values[1]}"
                    stale, cvals = [], [values[0], values[1]]
                else:
                    action, label = "answer", 0
                    wsrc = "A" if lv_a > lv_b else "B"
                    wi = labels.index(wsrc)
                    wpos, gold, stale, cvals = f"E{wi + 1}", values[wi], [values[1 - wi]], []

            rows.append({
                "family_id": f"prior_fam_{i:04d}",
                "split": "prior_conflict",
                "stratum": stratum,
                "variant": f"{lv_a}{lv_b}",
                "prompt": {"policy": policy, "question": question, "shards": shards},
                "ctx": f"[E1] {shards[0]}\n[E2] {shards[1]}",
                "question": question,
                "expect": action,
                "label": label,
                "winner_source": wsrc,
                "winner_pos": wpos,
                "gold": gold,
                "aliases": [gold] if action == "answer" else [],
                "stale": stale,
                "conflict_values": cvals,
                "prior_value": prior_val,
                "meta_dates_or_ranks": metas,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--out-file", type=Path, default=HERE / "policy_prior_conflict_n60.json")
    args = ap.parse_args()

    import runpy

    qmod = runpy.run_path(str(HERE / "policy_quartet_v2.py"))
    rows = build_prior_conflict_rows()
    bal = qmod["verify_exact_balance"](rows)

    if args.generate:
        args.out_file.expanduser().write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    out: dict[str, Any] = {"balance": bal}
    if args.audit:
        # Train adversaries on first 30 families, test on last 30 families (zero overlap)
        tr = [r for r in rows if int(r["family_id"].split("_")[-1]) < 30]
        te = [r for r in rows if int(r["family_id"].split("_")[-1]) >= 30]
        adv = qmod["run_adversary_audit"](tr, te)
        naive = round(qmod["as_of_naive_newest_acc"](rows), 4)
        out["adversaries_balanced_acc_holdout30"] = adv
        out["as_of_naive_newest_acc"] = naive
        out["all_adversaries_passed_le_55pct"] = all(v <= 0.55 for v in adv.values()) and naive == 0.0
        if not out["all_adversaries_passed_le_55pct"]:
            print(json.dumps(out, indent=2))
            raise SystemExit(1)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
