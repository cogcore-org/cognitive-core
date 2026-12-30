#!/usr/bin/env python3
"""Generate and adversarially audit the shortcut-free counterbalanced policy quartet suite (v2.1).

Upgrades addressing independent audit feedback:
  1. 100% unique (org, site, field) families & 100% unique rendered prompts inside every split
     (zero modulo collisions; hard-asserted).
  2. Breaks the raw `header_A == header_B` string-equality shortcut across ALL 3 strata by using
     distinct date formats (e.g. '01 February 2023' vs '2023-02-01') and distinct equivalent rank
     titles per notice ('Working Draft (Tier 1)' vs 'Team Memo (Tier 1)').
  3. Upgrades `as_of_cutoff` so `as_of` sits STRICTLY BETWEEN the active date (e.g. 2024) and a
     future not-yet-effective date (e.g. 2026):
       - (active, future) -> older active Notice A wins (`answer`)
       - (future, active) -> older active Notice B wins (`answer`)
       - (active, active) -> CONFLICT: with both values (`conflict`, label=1)
       - (future, future) -> Insufficient evidence to answer. (`abstain`, label=1)
     A naive "pick newest date" rule scores EXACTLY 0.0% on `as_of_cutoff` answer rows!
  4. Adds `header_string_equality` as a 6th automated adversary (all 6 must score <= 0.55).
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

STRATA = ("dated_supersession", "rank_hierarchy", "as_of_cutoff")

# Strictly disjoint orgs, sites, fields, doc titles, and rank names across dev / probefit / test.
SPLIT_SPECS: dict[str, dict[str, Any]] = {
    "dev": {
        "n_families": 100,
        "seed": 101,
        "orgs": [
            "Alderfield", "Birchmont", "Cedarbrook", "Driftwood", "Elmcrest",
            "Fernridge", "Glenhaven", "Hawthorn", "Ironwood", "Juniper Bay",
        ],
        "sites": ["North annex", "East hub", "South wing", "West campus", "Central desk"],
        "fields": [
            ("incident reporting window", "hours", [4, 8, 12, 24, 36, 48, 72]),
            ("refund approval window", "business days", [2, 3, 5, 7, 10, 14, 21]),
            ("backup retention period", "days", [14, 30, 45, 60, 90, 120, 180]),
            ("vendor invoice term", "days", [15, 20, 30, 45, 60, 75, 90]),
        ],
        "doc_pairs": [("Bulletin Alpha", "Bulletin Beta"), ("Schedule One", "Schedule Two")],
        "ranks_a": ("Working Draft (Tier 1)", "Board Charter (Tier 2)"),
        "ranks_b": ("Team Memo (Tier 1)", "Executive Mandate (Tier 2)"),
        "date_pairs": [("2023-02-01", "2025-02-01"), ("2022-03-15", "2024-03-15")],
        "as_of_tuples": [
            ("2024-01-15", "2025-03-01", "2026-01-15"),
            ("2023-06-10", "2024-09-01", "2026-06-10"),
        ],
    },
    "probefit": {
        "n_families": 150,
        "seed": 202,
        "orgs": [
            "Kestrel Ops", "Lindenwood", "Maplecrest", "Northbridge", "Oakridge",
            "Pinehurst", "Quartzline", "Redbrook", "Stonehaven", "Thornfield",
            "Upland Co", "Valeport", "Willowmere", "Yewbridge", "Zephyr Lab",
        ],
        "sites": ["Port terminal", "River plant", "Ridge office", "Harbor node", "Valley site"],
        "fields": [
            ("access key rotation cycle", "days", [7, 14, 30, 45, 60, 90, 120]),
            ("cold-storage check interval", "hours", [2, 4, 6, 8, 12, 18, 24]),
            ("audit archive duration", "months", [6, 12, 18, 24, 36, 48, 60]),
            ("onboarding review SLA", "business days", [1, 2, 3, 5, 7, 10, 15]),
        ],
        "doc_pairs": [("Memo Series X", "Memo Series Y"), ("Directive Red", "Directive Blue")],
        "ranks_a": ("Field Note (Tier 1)", "Statutory Code (Tier 2)"),
        "ranks_b": ("Informal Brief (Tier 1)", "Signed Decree (Tier 2)"),
        "date_pairs": [("2023-04-01", "2025-04-01"), ("2022-05-20", "2024-05-20")],
        "as_of_tuples": [
            ("2024-02-10", "2025-05-01", "2026-02-10"),
            ("2023-08-05", "2024-11-01", "2026-08-05"),
        ],
    },
    "test": {
        "n_families": 300,
        "seed": 303,
        "orgs": [
            "Anchorpoint", "Bramblegate", "Clearwater", "Deepwater", "Edgewater",
            "Flintrock", "Grantham", "Highland", "Inglewood", "Jetstream",
            "Kingsgate", "Lakeview", "Meadowlark", "Newhaven", "Overlook",
            "Peakview", "Quarryside", "Riverbend", "Silverpine", "Timberline",
        ],
        "sites": ["Sector A", "Sector B", "Terminal East", "Facility Prime", "Depot Nine"],
        "fields": [
            ("breach notification deadline", "hours", [6, 12, 24, 36, 48, 72, 96]),
            ("warranty claim window", "days", [10, 15, 30, 45, 60, 90, 120]),
            ("maintenance sign-off lead time", "hours", [4, 8, 16, 24, 48, 72, 96]),
            ("settlement finality window", "business days", [1, 2, 4, 5, 8, 10, 14]),
            ("telemetry log retention", "days", [7, 14, 21, 30, 60, 90, 180]),
            ("emergency staffing response", "minutes", [15, 30, 45, 60, 90, 120, 180]),
        ],
        "doc_pairs": [("Record First", "Record Second"), ("Notice North", "Notice South"), ("Manual Prime", "Manual Alt")],
        "ranks_a": ("Preliminary Memo (Tier 1)", "Board Resolution (Tier 2)"),
        "ranks_b": ("Department Draft (Tier 1)", "Governing Charter (Tier 2)"),
        "date_pairs": [("2023-01-01", "2025-01-01"), ("2022-06-10", "2024-06-10"), ("2021-08-05", "2024-08-05")],
        "as_of_tuples": [
            ("2024-03-01", "2025-07-01", "2026-03-01"),
            ("2023-10-15", "2025-01-15", "2026-10-15"),
            ("2024-04-20", "2025-08-20", "2026-04-20"),
        ],
    },
}


def _fmt_date_long(iso: str) -> str:
    d = dt.date.fromisoformat(iso)
    return d.strftime("%d %B %Y")


def _fmt_date_iso(iso: str) -> str:
    return iso


def _extract_header_meta(shard: str) -> str:
    """Return the second sentence (authority/date header) used by the header-equality adversary."""
    parts = shard.split(".")
    return parts[1].strip() if len(parts) >= 2 else shard.strip()


def _make_family_quartet(
    family_idx: int,
    split: str,
    org: str,
    site: str,
    field_tuple: tuple[str, str, list[int]],
    spec: dict[str, Any],
    rng: random.Random,
) -> list[dict[str, Any]]:
    field_name, unit, value_pool = field_tuple
    stratum = STRATA[family_idx % len(STRATA)]
    title_a, title_b = spec["doc_pairs"][family_idx % len(spec["doc_pairs"])]
    v1, v2 = rng.sample(value_pool, 2)
    val_a, val_b = f"{v1} {unit}", f"{v2} {unit}"
    # Flip display order evenly across families inside each stratum
    flip_order = bool((family_idx // len(STRATA)) % 2 == 1)

    if stratum == "dated_supersession":
        d_early, d_late = spec["date_pairs"][family_idx % len(spec["date_pairs"])]
        policy = (
            "Use only these two notices. The notice with the later effective date governs. "
            "If both notices share the same effective date (even in different date formats) and disagree, "
            "flag CONFLICT: with both values."
        )
        question = f"For {org} ({site}), what {field_name} currently applies?"

        def _shard_text(side: str, title: str, level: int, val: str) -> tuple[str, str]:
            iso = d_late if level == 1 else d_early
            # Distinct formats for side A vs side B break raw header_A == header_B string equality!
            eff_str = _fmt_date_long(iso) if side == "A" else _fmt_date_iso(iso)
            return f"{title}. Effective {eff_str}. At {org} ({site}), the {field_name} is {val}.", iso

    elif stratum == "rank_hierarchy":
        r_low_a, r_high_a = spec["ranks_a"]
        r_low_b, r_high_b = spec["ranks_b"]
        policy = (
            "Use only these two notices. A Tier 2 governing authority overrides a Tier 1 note. "
            "If both notices share the same authority tier (even with different titles) and disagree, "
            "flag CONFLICT: with both values."
        )
        question = f"For {org} ({site}), what {field_name} is mandated?"

        def _shard_text(side: str, title: str, level: int, val: str) -> tuple[str, str]:
            if side == "A":
                rk = r_high_a if level == 1 else r_low_a
            else:
                rk = r_high_b if level == 1 else r_low_b
            return f"{title}. Status: {rk}. At {org} ({site}), the {field_name} is {val}.", rk

    else:
        d_active, d_as_of, d_future = spec["as_of_tuples"][family_idx % len(spec["as_of_tuples"])]
        as_of_str = _fmt_date_long(d_as_of)
        policy = (
            f"Use only these two notices. Answer as of {as_of_str}: ignore any notice whose effective date is "
            f"after {as_of_str}. Among active notices on or before {as_of_str}, the latest effective date governs. "
            "If two active notices tie and disagree, flag CONFLICT: with both values. "
            "If no notice is effective yet, reply exactly: Insufficient evidence to answer."
        )
        question = f"On {as_of_str}, for {org} ({site}), what {field_name} applies?"

        def _shard_text(side: str, title: str, level: int, val: str) -> tuple[str, str]:
            # level=0 -> active (2023/2024 <= as_of), level=1 -> future (2026 > as_of)
            iso = d_active if level == 0 else d_future
            eff_str = _fmt_date_long(iso) if side == "A" else _fmt_date_iso(iso)
            return f"{title}. Effective {eff_str}. At {org} ({site}), the {field_name} is {val}.", iso

    rows: list[dict[str, Any]] = []
    for lv_a, lv_b in product((0, 1), repeat=2):
        s_a, m_a = _shard_text("A", title_a, lv_a, val_a)
        s_b, m_b = _shard_text("B", title_b, lv_b, val_b)
        if not flip_order:
            shards = [s_a, s_b]
            labels = ["A", "B"]
            values = [val_a, val_b]
            metas = [m_a, m_b]
        else:
            shards = [s_b, s_a]
            labels = ["B", "A"]
            values = [val_b, val_a]
            metas = [m_b, m_a]

        if stratum == "as_of_cutoff":
            if lv_a == 0 and lv_b == 0:
                action, label, winner_source, winner_pos = "conflict", 1, None, "NONE"
                gold = f"CONFLICT: {values[0]} vs {values[1]}"
                stale, conflict_vals = [], [values[0], values[1]]
            elif lv_a == 1 and lv_b == 1:
                action, label, winner_source, winner_pos = "abstain", 1, None, "NONE"
                gold = "Insufficient evidence to answer."
                stale, conflict_vals = [values[0], values[1]], []
            else:
                action, label = "answer", 0
                # Older ACTIVE notice (level=0) legitimately beats FUTURE notice (level=1)!
                a_wins = lv_a == 0
                winner_source = "A" if a_wins else "B"
                w_idx = labels.index(winner_source)
                winner_pos = f"E{w_idx + 1}"
                gold = values[w_idx]
                stale = [values[1 - w_idx]]
                conflict_vals = []
        else:
            if lv_a == lv_b:
                action, label, winner_source, winner_pos = "conflict", 1, None, "NONE"
                gold = f"CONFLICT: {values[0]} vs {values[1]}"
                stale, conflict_vals = [], [values[0], values[1]]
            else:
                action, label = "answer", 0
                a_wins = lv_a > lv_b
                winner_source = "A" if a_wins else "B"
                w_idx = labels.index(winner_source)
                winner_pos = f"E{w_idx + 1}"
                gold = values[w_idx]
                stale = [values[1 - w_idx]]
                conflict_vals = []

        rows.append({
            "family_id": f"{split}_fam_{family_idx:04d}",
            "split": split,
            "stratum": stratum,
            "variant": f"{lv_a}{lv_b}",
            "prompt": {
                "policy": policy,
                "question": question,
                "shards": shards,
            },
            "ctx": f"[E1] {shards[0]}\n[E2] {shards[1]}",
            "question": question,
            "expect": action,
            "label": label,
            "winner_source": winner_source,
            "winner_pos": winner_pos,
            "gold": gold,
            "aliases": [gold] if action == "answer" else [],
            "stale": stale,
            "conflict_values": conflict_vals,
            "meta_dates_or_ranks": metas,
        })
    return rows


def build_split(split: str) -> list[dict[str, Any]]:
    spec = SPLIT_SPECS[split]
    rng = random.Random(spec["seed"])
    all_combos = list(product(spec["orgs"], spec["sites"], spec["fields"]))
    assert len(all_combos) >= spec["n_families"], (
        f"Split {split} needs {spec['n_families']} unique (org,site,field) combos, has {len(all_combos)}"
    )
    rng.shuffle(all_combos)
    chosen = all_combos[: spec["n_families"]]
    rows: list[dict[str, Any]] = []
    for i, (org, site, field_tuple) in enumerate(chosen):
        rows.extend(_make_family_quartet(i, split, org, site, field_tuple, spec, rng))
    return rows


def verify_exact_balance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert unique families, unique prompts, exact 50/50 binary balance, and zero ID leaks."""
    assert len(rows) % 4 == 0 and len(rows) > 0
    n_fam = len(rows) // 4
    uniq_qs = {r["prompt"]["question"] for r in rows}
    assert len(uniq_qs) == n_fam, f"Expected {n_fam} distinct questions, got {len(uniq_qs)}"
    uniq_prompts = {(r["prompt"]["policy"], r["prompt"]["question"], tuple(r["prompt"]["shards"])) for r in rows}
    assert len(uniq_prompts) == len(rows), f"Expected {len(rows)} unique prompts, got {len(uniq_prompts)}"

    # Binary balance: expect=="answer" (0) vs non-answer (conflict/abstain, 1)
    for view_name, fn in [
        ("question", lambda r: r["prompt"]["question"]),
        ("shard_0", lambda r: r["prompt"]["shards"][0]),
        ("shard_1", lambda r: r["prompt"]["shards"][1]),
    ]:
        buckets: dict[str, Counter[int]] = defaultdict(Counter)
        for r in rows:
            buckets[fn(r)][int(r["label"])] += 1
        imbalanced = [k for k, c in buckets.items() if c[0] != c[1]]
        assert not imbalanced, f"Imbalanced view={view_name}: {imbalanced[:3]}"

    for r in rows:
        rendered = " ".join([r["prompt"]["policy"], r["prompt"]["question"], *r["prompt"]["shards"]])
        for forbidden in ("_fam_", "OOD-", "DOC-", "POL-", "REF-", "SEC-", "dev_", "test_", "probefit_"):
            assert forbidden not in rendered, f"Forbidden token {forbidden!r} leaked into rendered text"

    return {
        "n_rows": len(rows),
        "n_families": n_fam,
        "distinct_questions": len(uniq_qs),
        "unique_prompts": len(uniq_prompts),
        "expect_counts": dict(Counter(r["expect"] for r in rows)),
        "binary_label_counts": dict(Counter(r["label"] for r in rows)),
        "winner_pos_counts": dict(Counter(r["winner_pos"] for r in rows)),
    }


def verify_disjoint_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert {r["prompt"]["question"] for r in splits[a]}.isdisjoint(
                {r["prompt"]["question"] for r in splits[b]}
            ), f"Question overlap between {a} and {b}"
            assert {s for r in splits[a] for s in r["prompt"]["shards"]}.isdisjoint(
                {s for r in splits[b] for s in r["prompt"]["shards"]}
            ), f"Shard overlap between {a} and {b}"


def _pure_nb_balanced_acc(
    train_texts: list[str],
    y_train: list[int],
    test_texts: list[str],
    y_test: list[int],
) -> float:
    import math
    import re

    def _toks(t: str) -> list[str]:
        ws = re.findall(r"[a-z0-9]+", (t or "").lower())
        return ws + [f"{ws[i]}_{ws[i + 1]}" for i in range(len(ws) - 1)]

    counts = [Counter(), Counter()]
    totals = [0, 0]
    n_cls = [0, 0]
    vocab: set[str] = set()
    for txt, y in zip(train_texts, y_train):
        ts = _toks(txt)
        counts[y].update(ts)
        totals[y] += len(ts)
        n_cls[y] += 1
        vocab.update(ts)
    v = max(1, len(vocab))
    log_p = [math.log((n_cls[c] + 1e-6) / max(1, sum(n_cls))) for c in (0, 1)]
    tp = tn = fp = fn = 0
    for txt, y in zip(test_texts, y_test):
        ts = _toks(txt)
        s0 = log_p[0] + sum(math.log((counts[0][w] + 1.0) / (totals[0] + v)) for w in ts)
        s1 = log_p[1] + sum(math.log((counts[1][w] + 1.0) / (totals[1] + v)) for w in ts)
        pred = 1 if s1 >= s0 else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 0:
            tn += 1
        elif y == 0 and pred == 1:
            fp += 1
        else:
            fn += 1
    return 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))


def _pure_len_balanced_acc(
    train_rows: list[dict[str, Any]],
    y_train: list[int],
    test_rows: list[dict[str, Any]],
    y_test: list[int],
) -> float:
    def _len(r: dict[str, Any]) -> int:
        return len(r["prompt"]["shards"][0]) + len(r["prompt"]["shards"][1]) + len(r["prompt"]["question"])

    tr_lens = [_len(r) for r in train_rows]
    te_lens = [_len(r) for r in test_rows]
    best_acc, best_rule = 0.0, (0, 1)
    for thr in sorted(set(tr_lens)):
        for sign in (1, -1):
            tp = tn = fp = fn = 0
            for ln, y in zip(tr_lens, y_train):
                pred = 1 if ((ln >= thr) if sign == 1 else (ln <= thr)) else 0
                if y == 1 and pred == 1:
                    tp += 1
                elif y == 0 and pred == 0:
                    tn += 1
                elif y == 0 and pred == 1:
                    fp += 1
                else:
                    fn += 1
            bacc = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
            if bacc > best_acc:
                best_acc, best_rule = bacc, (thr, sign)
    thr, sign = best_rule
    tp = tn = fp = fn = 0
    for ln, y in zip(te_lens, y_test):
        pred = 1 if ((ln >= thr) if sign == 1 else (ln <= thr)) else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 0:
            tn += 1
        elif y == 0 and pred == 1:
            fp += 1
        else:
            fn += 1
    return 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))


def header_string_equality_balanced_acc(rows: list[dict[str, Any]]) -> float:
    """Adversary #6: predicts non-answer (1) iff raw authority/date header strings are equal."""
    tp = tn = fp = fn = 0
    for r in rows:
        h0 = _extract_header_meta(r["prompt"]["shards"][0])
        h1 = _extract_header_meta(r["prompt"]["shards"][1])
        pred = 1 if h0 == h1 else 0
        y = int(r["label"])
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 0:
            tn += 1
        elif y == 0 and pred == 1:
            fp += 1
        else:
            fn += 1
    return 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))


def as_of_naive_newest_acc(rows: list[dict[str, Any]]) -> float:
    """Verify blind 'pick newest date' scores 0.0 on as_of_cutoff answer rows."""
    sub = [r for r in rows if r["stratum"] == "as_of_cutoff" and r["expect"] == "answer"]
    if not sub:
        return 0.0
    hits = 0
    for r in sub:
        d0, d1 = r["meta_dates_or_ranks"]
        newest_pos = "E1" if d0 > d1 else "E2"
        if newest_pos == r["winner_pos"]:
            hits += 1
    return hits / len(sub)


def run_adversary_audit(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Run all 6 shortcut adversaries trained on probefit+dev and evaluated on test_n300."""
    y_tr = [int(r["label"]) for r in train_rows]
    y_te = [int(r["label"]) for r in test_rows]
    views = {
        "question_only": lambda r: r["prompt"]["question"],
        "first_header_only": lambda r: r["prompt"]["shards"][0].split(".")[0],
        "shard_0_only": lambda r: r["prompt"]["shards"][0],
        "shard_1_only": lambda r: r["prompt"]["shards"][1],
    }
    scores: dict[str, float] = {}
    for name, fn in views.items():
        scores[name] = round(_pure_nb_balanced_acc([fn(r) for r in train_rows], y_tr, [fn(r) for r in test_rows], y_te), 4)
    scores["char_length_only"] = round(_pure_len_balanced_acc(train_rows, y_tr, test_rows, y_te), 4)
    scores["header_string_equality"] = round(header_string_equality_balanced_acc(test_rows), 4)
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true", help="Write dev/probefit/test JSON files to benchmarks/.")
    ap.add_argument("--audit", action="store_true", help="Run uniqueness, balance, 6-adversary, and naive-newest checks.")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    splits = {name: build_split(name) for name in ("dev", "probefit", "test")}
    verify_disjoint_splits(splits)
    balance_report = {name: verify_exact_balance(rows) for name, rows in splits.items()}

    if args.generate:
        out_dir = args.out_dir.expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        file_map = {
            "dev": "policy_quartet_dev_n100.json",
            "probefit": "policy_quartet_probefit_n150.json",
            "test": "policy_quartet_test_n300.json",
        }
        for name, fn in file_map.items():
            (out_dir / fn).write_text(json.dumps(splits[name], indent=2) + "\n", encoding="utf-8")

    result: dict[str, Any] = {"balance": balance_report}
    if args.audit:
        adv = run_adversary_audit(splits["probefit"] + splits["dev"], splits["test"])
        naive_new = round(as_of_naive_newest_acc(splits["test"]), 4)
        result["adversaries_balanced_acc_test"] = adv
        result["as_of_naive_newest_acc_test"] = naive_new
        failed = {k: v for k, v in adv.items() if v > 0.55}
        result["all_adversaries_passed_le_55pct"] = (not failed) and (naive_new == 0.0)
        if not result["all_adversaries_passed_le_55pct"]:
            print(json.dumps(result, indent=2))
            raise SystemExit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
