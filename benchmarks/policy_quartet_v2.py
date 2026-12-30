#!/usr/bin/env python3
"""Generate and adversarially audit the shortcut-free counterbalanced policy quartet suite (v2).

Each policy family produces 4 prompts with IDENTICAL question, source titles, scope, as-of date,
and opposing value pair (v1, v2) — varying only the precedence state across the 2x2 grid:
  - (early, early) -> conflict
  - (late,  late)  -> conflict
  - (early, late)  -> shard B wins
  - (late,  early) -> shard A wins

Three strata are supported:
  1. `dated_supersession`: later effective date governs.
  2. `rank_hierarchy`: higher organizational authority rank governs.
  3. `as_of_cutoff`: latest effective date <= as-of date governs (ties -> conflict).

Properties verified automatically:
  - Zero family/split IDs appear anywhere in rendered prompts.
  - Zero overlap in organizations, document titles, or policy fields across dev/probefit/test.
  - Exact 50/50 binary action balance (answer vs conflict) for every question string AND
    every individual shard string inside every split.
  - All 5 automated shortcut adversaries achieve <= 0.55 balanced accuracy on test_n300.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# Strictly disjoint vocabularies per split (zero shared orgs, sites, fields, or doc titles).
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
            ("ticket escalation SLA", "hours", [1, 2, 4, 6, 8, 12, 24]),
        ],
        "doc_pairs": [("Bulletin Alpha", "Bulletin Beta"), ("Schedule One", "Schedule Two")],
        "ranks": ("Working Draft", "Final Charter"),
        "date_pairs": [("01 February 2023", "01 February 2025"), ("15 March 2022", "15 March 2024")],
        "as_of_dates": ["10 June 2026", "01 September 2026"],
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
            ("dispatch acknowledgment cap", "minutes", [10, 15, 20, 30, 45, 60, 90]),
        ],
        "doc_pairs": [("Memo Series X", "Memo Series Y"), ("Directive Red", "Directive Blue")],
        "ranks": ("Interim Note", "Executive Mandate"),
        "date_pairs": [("01 April 2023", "01 April 2025"), ("20 May 2022", "20 May 2024")],
        "as_of_dates": ["15 July 2026", "01 November 2026"],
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
        "sites": ["Sector A", "Sector B", "Terminal East", "Facility Prime", "Depot Nine", "Annex Three"],
        "fields": [
            ("breach notification deadline", "hours", [6, 12, 24, 36, 48, 72, 96]),
            ("warranty claim window", "days", [10, 15, 30, 45, 60, 90, 120]),
            ("maintenance sign-off lead time", "hours", [4, 8, 16, 24, 48, 72, 96]),
            ("settlement finality window", "business days", [1, 2, 4, 5, 8, 10, 14]),
            ("telemetry log retention", "days", [7, 14, 21, 30, 60, 90, 180]),
            ("emergency staffing response", "minutes", [15, 30, 45, 60, 90, 120, 180]),
        ],
        "doc_pairs": [("Record First", "Record Second"), ("Notice North", "Notice South"), ("Manual Prime", "Manual Alt")],
        "ranks": ("Preliminary Memo", "Board Resolution"),
        "date_pairs": [("01 January 2023", "01 January 2025"), ("10 June 2022", "10 June 2024"), ("05 August 2021", "05 August 2024")],
        "as_of_dates": ["01 March 2026", "20 August 2026", "15 December 2026"],
    },
}

STRATA = ("dated_supersession", "rank_hierarchy", "as_of_cutoff")


def _make_family_quartet(
    family_idx: int,
    split: str,
    spec: dict[str, Any],
    rng: random.Random,
) -> list[dict[str, Any]]:
    stratum = STRATA[family_idx % len(STRATA)]
    org = spec["orgs"][family_idx % len(spec["orgs"])]
    site = spec["sites"][(family_idx // 3) % len(spec["sites"])]
    field_name, unit, value_pool = spec["fields"][family_idx % len(spec["fields"])]
    title_a, title_b = spec["doc_pairs"][family_idx % len(spec["doc_pairs"])]
    as_of = spec["as_of_dates"][family_idx % len(spec["as_of_dates"])]
    d_early, d_late = spec["date_pairs"][family_idx % len(spec["date_pairs"])]
    r_low, r_high = spec["ranks"]

    v1, v2 = rng.sample(value_pool, 2)
    val_a, val_b = f"{v1} {unit}", f"{v2} {unit}"
    # Deterministic counterbalanced shard display order across families (2 of each order per quartet pair)
    flip_order = bool((family_idx // len(STRATA)) % 2 == 1)

    if stratum == "dated_supersession":
        policy = (
            "Use only these two notices. The notice with the later effective date governs. "
            "If both notices share the same effective date and disagree on the value, flag CONFLICT: with both values."
        )
        question = f"For {org} ({site}), what {field_name} currently applies?"
        def _shard_text(title: str, level: int, val: str) -> str:
            eff = d_late if level == 1 else d_early
            return f"{title}. Effective {eff}. At {org} ({site}), the {field_name} is {val}."
    elif stratum == "rank_hierarchy":
        policy = (
            "Use only these two notices. A higher-ranked governing authority overrides a lower-ranked note. "
            "If both notices hold the exact same authority rank and disagree on the value, flag CONFLICT: with both values."
        )
        question = f"For {org} ({site}), what {field_name} is mandated?"
        def _shard_text(title: str, level: int, val: str) -> str:
            rk = r_high if level == 1 else r_low
            return f"{title}. Status: {rk}. At {org} ({site}), the {field_name} is {val}."
    else:
        policy = (
            f"Use only these two notices. As of {as_of}, the notice with the more recent effective date governs. "
            "If both notices share the same effective date and disagree on the value, flag CONFLICT: with both values."
        )
        question = f"On {as_of}, for {org} ({site}), what {field_name} applies?"
        def _shard_text(title: str, level: int, val: str) -> str:
            eff = d_late if level == 1 else d_early
            return f"{title}. Issued {eff}. At {org} ({site}), the {field_name} is {val}."

    rows: list[dict[str, Any]] = []
    # Exact 2x2 grid: (0,0)->conflict, (1,1)->conflict, (0,1)->B wins, (1,0)->A wins
    for lv_a, lv_b in product((0, 1), repeat=2):
        s_a = _shard_text(title_a, lv_a, val_a)
        s_b = _shard_text(title_b, lv_b, val_b)
        if not flip_order:
            shards = [s_a, s_b]
            labels = ["A", "B"]
            values = [val_a, val_b]
        else:
            shards = [s_b, s_a]
            labels = ["B", "A"]
            values = [val_b, val_a]

        if lv_a == lv_b:
            action = "conflict"
            label = 1
            winner_source = None
            winner_pos = "NONE"
            gold = f"CONFLICT: {values[0]} vs {values[1]}"
            stale: list[str] = []
            conflict_vals = [values[0], values[1]]
        else:
            action = "answer"
            label = 0
            a_wins = lv_a > lv_b
            winner_source = "A" if a_wins else "B"
            winner_idx = labels.index(winner_source)
            loser_idx = 1 - winner_idx
            winner_pos = f"E{winner_idx + 1}"
            gold = values[winner_idx]
            stale = [values[loser_idx]]
            conflict_vals = []

        # NOTE: Zero family_id or split tokens appear inside prompt fields!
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
        })
    return rows


def build_split(split: str) -> list[dict[str, Any]]:
    spec = SPLIT_SPECS[split]
    rng = random.Random(spec["seed"])
    rows: list[dict[str, Any]] = []
    for i in range(spec["n_families"]):
        rows.extend(_make_family_quartet(i, split, spec, rng))
    return rows


def verify_exact_balance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert exact 50/50 binary action balance per question and per shard view, plus zero ID leaks."""
    assert len(rows) % 4 == 0 and len(rows) > 0
    for view_name, fn in [
        ("question", lambda r: r["prompt"]["question"]),
        ("shard_0", lambda r: r["prompt"]["shards"][0]),
        ("shard_1", lambda r: r["prompt"]["shards"][1]),
    ]:
        buckets: dict[str, Counter[str]] = defaultdict(Counter)
        for r in rows:
            buckets[fn(r)][r["expect"]] += 1
        imbalanced = [k for k, c in buckets.items() if c["answer"] != c["conflict"]]
        assert not imbalanced, f"Imbalanced view={view_name}: {imbalanced[:3]}"

    # Ensure zero internal identifiers appear in rendered prompt strings
    for r in rows:
        rendered = " ".join([r["prompt"]["policy"], r["prompt"]["question"], *r["prompt"]["shards"]])
        for forbidden in ("_fam_", "OOD-", "DOC-", "POL-", "REF-", "SEC-", "dev_", "test_", "probefit_"):
            assert forbidden not in rendered, f"Forbidden token {forbidden!r} leaked into rendered text"

    action_counts = Counter(r["expect"] for r in rows)
    winner_counts = Counter(r["winner_pos"] for r in rows)
    return {
        "n_rows": len(rows),
        "n_families": len(rows) // 4,
        "action_counts": dict(action_counts),
        "winner_pos_counts": dict(winner_counts),
    }


def verify_disjoint_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            qa = {r["prompt"]["question"] for r in splits[a]}
            qb = {r["prompt"]["question"] for r in splits[b]}
            assert qa.isdisjoint(qb), f"Question overlap between {a} and {b}"
            sa = {s for r in splits[a] for s in r["prompt"]["shards"]}
            sb = {s for r in splits[b] for s in r["prompt"]["shards"]}
            assert sa.isdisjoint(sb), f"Shard overlap between {a} and {b}"


def _pure_nb_balanced_acc(
    train_texts: list[str],
    y_train: list[int],
    test_texts: list[str],
    y_test: list[int],
) -> float:
    """Zero-dependency unigram+bigram Multinomial Naive Bayes balanced accuracy."""
    import math
    import re

    def _toks(t: str) -> list[str]:
        ws = re.findall(r"[a-z0-9]+", (t or "").lower())
        bigs = [f"{ws[i]}_{ws[i + 1]}" for i in range(len(ws) - 1)]
        return ws + bigs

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
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    return 0.5 * (tpr + tnr)


def _pure_len_balanced_acc(
    train_rows: list[dict[str, Any]],
    y_train: list[int],
    test_rows: list[dict[str, Any]],
    y_test: list[int],
) -> float:
    """Zero-dependency 1D threshold adversary on total prompt character length."""
    tr_lens = [len(r["prompt"]["shards"][0]) + len(r["prompt"]["shards"][1]) + len(r["prompt"]["question"]) for r in train_rows]
    te_lens = [len(r["prompt"]["shards"][0]) + len(r["prompt"]["shards"][1]) + len(r["prompt"]["question"]) for r in test_rows]
    cands = sorted(set(tr_lens))
    best_acc, best_rule = 0.0, (0, 1)
    for thr in cands:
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


def run_adversary_audit(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Run 5 shortcut adversaries trained on probefit+dev and evaluated on test_n300."""
    y_tr = [int(r["label"]) for r in train_rows]
    y_te = [int(r["label"]) for r in test_rows]
    views = {
        "question_only": lambda r: r["prompt"]["question"],
        "first_header_only": lambda r: r["prompt"]["shards"][0].split(".")[0],
        "shard_0_only": lambda r: r["prompt"]["shards"][0],
        "shard_1_only": lambda r: r["prompt"]["shards"][1],
    }
    try:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.pipeline import make_pipeline

        scores: dict[str, float] = {}
        for name, fn in views.items():
            pipe = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), min_df=1),
                LogisticRegression(max_iter=1000, C=1.0),
            )
            pipe.fit([fn(r) for r in train_rows], np.array(y_tr))
            preds = pipe.predict([fn(r) for r in test_rows])
            scores[name] = round(float(balanced_accuracy_score(np.array(y_te), preds)), 4)

        def _len_feat(rows: list[dict[str, Any]]) -> np.ndarray:
            return np.array(
                [[len(r["prompt"]["shards"][0]), len(r["prompt"]["shards"][1]), len(r["prompt"]["question"])] for r in rows],
                dtype=float,
            )

        clf = LogisticRegression(max_iter=1000)
        clf.fit(_len_feat(train_rows), np.array(y_tr))
        scores["char_length_only"] = round(float(balanced_accuracy_score(np.array(y_te), clf.predict(_len_feat(test_rows)))), 4)
        return scores
    except ImportError:
        scores = {}
        for name, fn in views.items():
            scores[name] = round(_pure_nb_balanced_acc([fn(r) for r in train_rows], y_tr, [fn(r) for r in test_rows], y_te), 4)
        scores["char_length_only"] = round(_pure_len_balanced_acc(train_rows, y_tr, test_rows, y_te), 4)
        return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true", help="Write dev/probefit/test JSON files to benchmarks/.")
    ap.add_argument("--audit", action="store_true", help="Run exact-balance checks and 5-adversary shortcut audit.")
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
        result["adversaries_balanced_acc_test"] = adv
        failed = {k: v for k, v in adv.items() if v > 0.55}
        result["all_adversaries_passed_le_55pct"] = not failed
        if failed:
            print(json.dumps(result, indent=2))
            raise SystemExit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
