"""Pure-CPU tests for CogCore-2 CAS disk-paged modular KV cartridges."""

from __future__ import annotations

from pathlib import Path

import torch

from cogcore.memory.cas_cartridges import (
    DiskPagedBudgetManager,
    MixedVisibilityBatchSampler,
    ModularKVCartridgeMeta,
    ThreeWayCASRouter,
    concatenate_kv_prefixes,
    load_kv_cartridge,
    save_kv_cartridge,
)


def _make_dummy_kv(val: float, *, n_layers: int = 2, n_kv_heads: int = 2, n_tokens: int = 8, head_dim: int = 16):
    return [
        (
            torch.full((1, n_kv_heads, n_tokens, head_dim), val + i, dtype=torch.float32),
            torch.full((1, n_kv_heads, n_tokens, head_dim), -(val + i), dtype=torch.float32),
        )
        for i in range(n_layers)
    ]


def test_save_load_roundtrip_and_concat(tmp_path: Path) -> None:
    kv1 = _make_dummy_kv(1.0)
    kv2 = _make_dummy_kv(5.0)
    m1 = ModularKVCartridgeMeta("c1", "world_a", "Capital Zephyria", 8, 2, 2, 16, "float32", keywords=["zephyria", "lumina"])
    m2 = ModularKVCartridgeMeta("c2", "world_b", "Port Authority", 8, 2, 2, 16, "float32", keywords=["spire", "bay"])

    p1 = save_kv_cartridge(tmp_path / "c1.kvcart", kv1, m1)
    p2 = save_kv_cartridge(tmp_path / "c2.kvcart", kv2, m2)

    loaded1, meta1 = load_kv_cartridge(p1)
    loaded2, _ = load_kv_cartridge(p2)
    assert meta1.cartridge_id == "c1"
    assert meta1.size_bytes > 0
    assert torch.allclose(loaded1[0][0], kv1[0][0])

    cat = concatenate_kv_prefixes([loaded1, loaded2])
    assert len(cat) == 2
    assert cat[0][0].shape == (1, 2, 16, 16)
    assert torch.allclose(cat[0][0][:, :, :8, :], kv1[0][0])
    assert torch.allclose(cat[0][0][:, :, 8:, :], kv2[0][0])


def test_disk_paged_budget_manager_lru_eviction(tmp_path: Path) -> None:
    # Each dummy cartridge tensor payload = 2 layers * 2 (K+V) * 2*8*16*4 bytes = 4096 bytes (~0.0039 MB).
    # Cap at 0.009 MB so at most 2 cartridges fit simultaneously.
    paths = []
    for idx in range(3):
        kv = _make_dummy_kv(float(idx + 1))
        meta = ModularKVCartridgeMeta(f"doc{idx}", "d", f"Doc {idx}", 8, 2, 2, 16, "float32")
        paths.append(save_kv_cartridge(tmp_path / f"doc{idx}.kvcart", kv, meta))

    mgr = DiskPagedBudgetManager(max_resident_mb=0.009, device="cpu")
    for p in paths:
        mgr.register(p)

    mgr.fetch(["doc0", "doc1"])
    assert mgr.stats()["resident_count"] == 2
    assert mgr.misses == 2 and mgr.hits == 0

    # Access doc0 to make doc1 the LRU entry
    mgr.fetch(["doc0"])
    assert mgr.hits == 1

    # Fetch doc2 -> must evict doc1, keeping doc0 & doc2
    mgr.fetch(["doc2"])
    st = mgr.stats()
    assert st["resident_count"] == 2
    assert st["resident_ids"] == ["doc0", "doc2"]
    assert st["evictions"] == 1

    # World swap / unplug clears everything
    ev = mgr.evict_all()
    assert ev == 2
    assert mgr.stats()["resident_count"] == 0


def test_mixed_visibility_sampler_and_three_way_router() -> None:
    sampler = MixedVisibilityBatchSampler(["a", "b", "c", "d"], n_distractors=2, absent_prob=0.5, seed=7)
    batch = sampler.sample_batch(40)
    assert any(x["label"] == "STRICT_ABSTAIN" and x["target_id"] not in x["visible_ids"] for x in batch)
    assert any(x["label"] == "ANSWER_FROM_TARGET" and x["target_id"] in x["visible_ids"] for x in batch)

    catalog = {
        "zeph": ModularKVCartridgeMeta("zeph", "geography", "Zephyria Capital", 16, 2, 2, 16, "bf16", keywords=["zephyria", "lumina", "harbor"]),
        "med": ModularKVCartridgeMeta("med", "biomed", "Cardiology Trial", 16, 2, 2, 16, "bf16", keywords=["aspirin", "dosage", "trial"]),
    }
    router = ThreeWayCASRouter(catalog)
    assert router.route("Calculate 17 * 24")["route"] == "BYPASS_REASONING"
    r_hit = router.route("What is the capital of Zephyria?")
    assert r_hit["route"] == "MOUNT_KV_SHARDS"
    assert r_hit["cartridge_ids"] == ["zeph"]
    assert router.route("Wingspan of an extinct Martian owl?")["route"] == "STRICT_ABSTAIN"
