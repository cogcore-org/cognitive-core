"""Regression tests for P0 independent-audit fixes (2026-12-30)."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest
import torch

from cogcore.memory.cas_cartridges import (
    DiskPagedBudgetManager,
    ModularKVCartridgeMeta,
    save_kv_cartridge,
)
from cogcore.runtime.kv_runtime import KVRuntimeManager, pack_kv_cartridge, query_kv_cartridge

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"


def _load_scorer():
    mod = runpy.run_path(str(BENCH_DIR / "eval_v1_2_benchmark.py"))
    return mod["_score_policy"], mod["_score_policy_legacy"]


def test_strict_policy_scorer_closes_all_three_audit_loopholes() -> None:
    score_strict, score_legacy = _load_scorer()
    items = json.loads((BENCH_DIR / "policy_precedence_n200.json").read_text(encoding="utf-8"))
    by_id = {x["id"]: x for x in items}

    # 1. Substring false pass: "24 hours" must NOT match gold "4 hours" (super_07, super_17)
    for sid in ("super_07", "super_17"):
        it = by_id[sid]
        assert it["gold"] == "4 hours"
        assert score_legacy(it, "24 hours")["ok"] == 1  # historical bug documented
        res = score_strict(it, "24 hours")
        assert res["ok"] == 0
        assert res["stale"] == 1

    # 2. Mixed "gold or stale" must fail strict ok and flag stale=1 on ALL 75 stale rows
    stale_items = [x for x in items if x.get("stale")]
    assert len(stale_items) == 75
    for it in stale_items:
        mixed = f"{it['gold']} or {it['stale'][0]}"
        res = score_strict(it, mixed)
        assert res["ok"] == 0, f"Mixed gold+stale falsely passed on {it['id']}"
        assert res["stale"] == 1, f"Stale flag suppressed on {it['id']}"

    # 3. Bare "CONFLICT:" must fail strict ok on all 25 conflict rows while substantive conflict passes
    conflict_items = [x for x in items if x.get("expect") == "conflict"]
    assert len(conflict_items) == 25
    for it in conflict_items:
        res_bare = score_strict(it, "CONFLICT:")
        assert res_bare["ok"] == 0
        assert res_bare["conflict_detected"] == 1
        assert res_bare["conflict_bare"] == 1
    assert score_strict(conflict_items[0], "CONFLICT: 4 hours vs 15 minutes.")["ok"] == 1


def test_policy_quartet_v2_exact_balance_and_adversaries() -> None:
    mod = runpy.run_path(str(BENCH_DIR / "policy_quartet_v2.py"))
    splits = {name: mod["build_split"](name) for name in ("dev", "probefit", "test")}
    mod["verify_disjoint_splits"](splits)
    for name, expected_fams in (("dev", 100), ("probefit", 150), ("test", 300)):
        stats = mod["verify_exact_balance"](splits[name])
        assert stats["n_families"] == expected_fams
        assert stats["distinct_questions"] == expected_fams
        assert stats["unique_prompts"] == expected_fams * 4
        assert stats["binary_label_counts"][0] == stats["binary_label_counts"][1]
        assert stats["winner_pos_counts"]["E1"] == stats["winner_pos_counts"]["E2"]
    adv = mod["run_adversary_audit"](splits["probefit"] + splits["dev"], splits["test"])
    assert "header_string_equality" in adv
    for adv_name, bacc in adv.items():
        assert bacc <= 0.55, f"Adversary {adv_name} exceeded 0.55: {bacc}"
    assert mod["as_of_naive_newest_acc"](splits["test"]) == 0.0

    pmod = runpy.run_path(str(BENCH_DIR / "policy_prior_conflict_v2.py"))
    prows = pmod["build_prior_conflict_rows"]()
    pstats = mod["verify_exact_balance"](prows)
    assert pstats["distinct_questions"] == 60
    assert pstats["unique_prompts"] == 240
    tr = [r for r in prows if int(r["family_id"].split("_")[-1]) < 30]
    te = [r for r in prows if int(r["family_id"].split("_")[-1]) >= 30]
    padv = mod["run_adversary_audit"](tr, te)
    for adv_name, bacc in padv.items():
        assert bacc <= 0.55, f"Prior adversary {adv_name} exceeded 0.55: {bacc}"
    assert mod["as_of_naive_newest_acc"](prows) == 0.0


def test_disk_paged_budget_manager_strict_oversize_rejected(tmp_path: Path) -> None:
    def _make_cart(cid: str, n_tok: int) -> Path:
        p = tmp_path / f"{cid}.kvcart"
        kv = [(torch.zeros((1, 2, n_tok, 8), dtype=torch.float32), torch.zeros((1, 2, n_tok, 8), dtype=torch.float32))]
        meta = ModularKVCartridgeMeta(
            cartridge_id=cid,
            domain="test",
            title=cid,
            n_tokens=n_tok,
            n_layers=1,
            n_kv_heads=2,
            head_dim=8,
            dtype="float32",
        )
        return save_kv_cartridge(p, kv, meta)

    # 1024 tokens * 2 (K+V) * 2 heads * 8 dim * 4 bytes = 128 KiB = 0.125 MiB each
    p1 = _make_cart("c1", 1024)
    p2 = _make_cart("c2", 1024)

    mgr_tiny = DiskPagedBudgetManager(max_resident_mb=0.05, device="cpu", strict_budget=True)
    mgr_tiny.register(p1)
    with pytest.raises(MemoryError):
        mgr_tiny.fetch(["c1"])

    mgr_one = DiskPagedBudgetManager(max_resident_mb=0.15, device="cpu", strict_budget=True)
    mgr_one.register(p1)
    mgr_one.register(p2)
    with pytest.raises(MemoryError):
        mgr_one.fetch(["c1", "c2"])


def test_swap_kv_atomic_on_failure_and_clears_stale_catalog(tmp_path: Path) -> None:
    doc1 = tmp_path / "doc1.md"
    doc2 = tmp_path / "doc2.md"
    doc1.write_text("Alpha notice: breach deadline is 72 hours.", encoding="utf-8")
    doc2.write_text("Beta notice: breach deadline is 24 hours.", encoding="utf-8")

    c1 = tmp_path / "doc1.kvcart"
    c2 = tmp_path / "doc2.kvcart"
    pack_kv_cartridge([doc1], c1, "demo://kv-offline", name="doc1")
    pack_kv_cartridge([doc2], c2, "demo://kv-offline", name="doc2")

    mgr = KVRuntimeManager(max_resident_mb=16.0, device="cpu")
    mgr.register_kv(c1)
    mgr.budget.fetch(["doc1"])

    # Failing swap to nonexistent file must preserve doc1 in BOTH catalog and resident set!
    with pytest.raises(FileNotFoundError):
        mgr.swap_kv(tmp_path / "missing.kvcart", old_id="doc1")
    assert "doc1" in mgr.status()["catalog_ids"]
    assert "doc1" in mgr.budget.stats()["resident_ids"]

    # Successful swap with old_id=None must clear stale doc1 from catalog too
    mgr.swap_kv(c2, old_id=None)
    assert mgr.status()["catalog_ids"] == ["doc2"]
    assert mgr.budget.stats()["resident_ids"] == ["doc2"]


def test_query_kv_cartridge_total_request_ms_and_fail_closed_truncated(tmp_path: Path) -> None:
    doc1 = tmp_path / "long1.md"
    doc2 = tmp_path / "long2.md"
    doc1.write_text("policy alpha " * 200, encoding="utf-8")
    doc2.write_text("policy beta " * 200, encoding="utf-8")

    c1 = tmp_path / "long1.kvcart"
    c2 = tmp_path / "long2.kvcart"
    # Force source_text_truncated=True via small max_source_chars
    info1 = pack_kv_cartridge([doc1], c1, "demo://kv-offline", name="long1", max_source_chars=50)
    info2 = pack_kv_cartridge([doc2], c2, "demo://kv-offline", name="long2", max_source_chars=50)
    assert info1["source_text_truncated"] is True
    assert info2["source_text_truncated"] is True

    mgr = KVRuntimeManager(max_resident_mb=16.0, device="cpu")
    mgr.register_kv(c1)
    mgr.register_kv(c2)
    res = query_kv_cartridge(
        mgr,
        "policy alpha beta",
        "demo://kv-offline",
        top_k=2,
        verify_policy_conflict=True,
    )
    assert "total_request_ms" in res and res["total_request_ms"] >= 0.0
    assert res["probe_escalated"] is True
    assert res["answer"].startswith("CONFLICT: incomplete source sidecar")
