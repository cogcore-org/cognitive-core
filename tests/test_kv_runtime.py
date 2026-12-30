"""Zero-GPU unit, CLI, and MCP tests for the native .kvcart runtime (CogCore-2.0 bridge)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

from cogcore.cli import main as cli_main
from cogcore.runtime.cartridge import ABSTAIN_TEXT, CartridgeManager
from cogcore.runtime.kv_runtime import KVRuntimeManager, pack_kv_cartridge, query_kv_cartridge
from cogcore.runtime.server import run_mcp_stdio


def _write_policies(tmp_path: Path) -> tuple[Path, Path]:
    p1 = tmp_path / "policy_2025.md"
    p2 = tmp_path / "policy_2026.md"
    p1.write_text(
        "# Security Policy 2025\n\nBreach notification window is 72 hours. API key rotation is 180 days.\n",
        encoding="utf-8",
    )
    p2.write_text(
        "# Security Policy 2026\n\nBreach notification window is 24 hours. API key rotation is 90 days.\n",
        encoding="utf-8",
    )
    return p1, p2


def test_kv_pack_mount_swap_route_and_abstain(tmp_path: Path) -> None:
    p1, p2 = _write_policies(tmp_path)
    kv1 = tmp_path / "policy_2025.kvcart"
    kv2 = tmp_path / "policy_2026.kvcart"

    m1 = pack_kv_cartridge([p1], kv1, model_id="demo://kv-offline", name="Policy 2025", domain="security", kv_tokens=16)
    m2 = pack_kv_cartridge([p2], kv2, model_id="demo://kv-offline", name="Policy 2026", domain="security", kv_tokens=16)
    assert kv1.is_file() and kv1.with_suffix(".kvcart.meta.json").is_file()
    assert m1["n_tokens"] == 16 and m2["n_tokens"] == 16

    mgr = KVRuntimeManager(max_resident_mb=1.0, device="cpu")
    mgr.register_kv(kv1)
    assert len(mgr.status()["catalog_ids"]) == 1

    # Grounded match
    r_hit = query_kv_cartridge(mgr, "What is the security breach notification window?", "demo://kv-offline")
    assert r_hit["route"] == "MOUNT_KV_SHARDS"
    assert r_hit["mounted_ids"] == [m1["cartridge_id"]]

    # Pure math bypass
    r_math = query_kv_cartridge(mgr, "What is 17 * 24?", "demo://kv-offline")
    assert r_math["route"] == "BYPASS_REASONING"
    assert r_math["mounted_ids"] == []

    # Missing clause abstention
    r_abs = query_kv_cartridge(mgr, "Who won the lunar bowling tournament?", "demo://kv-offline")
    assert r_abs["route"] == "STRICT_ABSTAIN"
    assert r_abs["answer"] == ABSTAIN_TEXT

    # Atomic swap
    sw = mgr.swap_kv(kv2, old_id=m1["cartridge_id"])
    assert sw["swap_count"] == 1
    assert mgr.status()["catalog_ids"] == [m2["cartridge_id"]]
    assert mgr.status()["budget"]["resident_ids"] == [m2["cartridge_id"]]

    # Unplug all
    up = mgr.unplug_all()
    assert up["unplugged_count"] == 1
    assert mgr.status()["catalog_ids"] == []


def test_cli_kv_info_pack_query(tmp_path: Path, capsys) -> None:
    p1, _ = _write_policies(tmp_path)
    kv1 = tmp_path / "cli_policy.kvcart"

    assert cli_main(["kv-pack", str(p1), "-o", str(kv1), "--model", "demo://kv-offline", "--name", "CLI Policy", "--tokens", "16"]) == 0
    packed = json.loads(capsys.readouterr().out)
    assert packed["title"] == "CLI Policy"

    assert cli_main(["kv-info", str(kv1)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["n_tokens"] == 16

    assert cli_main(["kv-query", str(kv1), "What is the breach notification window?", "--model", "demo://kv-offline"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["route"] == "MOUNT_KV_SHARDS"

    assert cli_main(["kv-query", str(kv1), "Calculate 9 + 11", "--model", "demo://kv-offline"]) == 0
    res_m = json.loads(capsys.readouterr().out)
    assert res_m["route"] == "BYPASS_REASONING"

    kv_i4 = tmp_path / "cli_policy_i4.kvcart"
    assert cli_main(["kv-pack", str(p1), "-o", str(kv_i4), "--model", "demo://kv-offline", "--name", "CLI Policy INT4", "--tokens", "16", "--pack-mode", "prefill_int4"]) == 0
    packed_i4 = json.loads(capsys.readouterr().out)
    assert packed_i4["quant_mode"] == "int4" and packed_i4["pack_mode"] == "prefill_int4"

    assert cli_main(["kv-query", str(kv_i4), "What is the breach notification window?", "--model", "demo://kv-offline", "--verify-policy-conflict"]) == 0
    res_i4 = json.loads(capsys.readouterr().out)
    assert res_i4["route"] == "MOUNT_KV_SHARDS" and res_i4["quant_modes"]


def test_mcp_kv_tools_jsonrpc(tmp_path: Path) -> None:
    p1, p2 = _write_policies(tmp_path)
    kv1 = tmp_path / "mcp_2025.kvcart"
    kv2 = tmp_path / "mcp_2026.kvcart"
    pack_kv_cartridge([p1], kv1, model_id="demo://kv-offline", name="MCP 2025", kv_tokens=16)
    pack_kv_cartridge([p2], kv2, model_id="demo://kv-offline", name="MCP 2026", kv_tokens=16)

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "kv_mount", "arguments": {"path": str(kv1)}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "kv_swap", "arguments": {"path": str(kv2)}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "kv_status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "kv_unplug", "arguments": {}}},
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out_buf = io.StringIO()
    mgr = CartridgeManager()
    kv_mgr = KVRuntimeManager(max_resident_mb=16.0, device="cpu")
    try:
        run_mcp_stdio(mgr, kv_manager=kv_mgr, stdin=in_buf, stdout=out_buf)
    finally:
        mgr.close()

    resps = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert len(resps) == 5
    tool_names = {t["name"] for t in resps[0]["result"]["tools"]}
    assert {"kv_mount", "kv_swap", "kv_unplug", "kv_status"}.issubset(tool_names)
    assert resps[1]["result"]["isError"] is False
    st = json.loads(resps[3]["result"]["content"][0]["text"])
    assert st["swap_count"] == 1
    assert st["budget"]["resident_count"] == 1
    unplug = json.loads(resps[4]["result"]["content"][0]["text"])
    assert unplug["unplugged_count"] == 2
    assert unplug["evicted_resident"] == 1


def test_kv_cartridge_hotswap_cookbook_script() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "scripts" / "kv_cartridge_hotswap.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--model", "demo://kv-offline", "--tokens", "16", "--json"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["all_passed"] is True
    assert payload["passed"] == payload["total"] == 8


def test_kv_runtime_model_caching_and_unload(tmp_path: Path, monkeypatch) -> None:
    import types

    import torch
    import transformers

    p1, _ = _write_policies(tmp_path)
    kv1 = tmp_path / "cache_test.kvcart"
    pack_kv_cartridge([p1], kv1, model_id="demo://kv-offline", name="Cache Policy", kv_tokens=8)

    load_calls = {"tok": 0, "model": 0}

    class _FakeTok:
        pad_token = None
        eos_token = "</s>"
        eos_token_id = 2

        def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
            return {"input_ids": torch.tensor([[1, 3]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "72 hours"

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def forward(self, input_ids=None, past_key_values=None, attention_mask=None, position_ids=None, use_cache=True):
            logits = torch.full((1, input_ids.shape[1], 8), -10.0, dtype=torch.float32)
            logits[:, -1, 2] = 10.0  # immediate EOS for fast exit
            return types.SimpleNamespace(logits=logits, past_key_values=past_key_values)

    def _fake_tok_loader(model_id: str):
        load_calls["tok"] += 1
        return _FakeTok()

    def _fake_model_loader(model_id: str, **kwargs):
        load_calls["model"] += 1
        return _FakeModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(_fake_tok_loader))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(_fake_model_loader))

    mgr = KVRuntimeManager(max_resident_mb=4.0, device="cpu")
    mgr.register_kv(kv1)
    assert mgr.status()["cached_models"] == []

    # Two consecutive queries must load the model/tokenizer exactly once.
    r1 = query_kv_cartridge(mgr, "What is 17 * 24?", "fake/model-id", device="cpu", max_new_tokens=4)
    r2 = query_kv_cartridge(mgr, "What is 19 * 31?", "fake/model-id", device="cpu", max_new_tokens=4)
    assert r1["route"] == r2["route"] == "BYPASS_REASONING"
    assert load_calls == {"tok": 1, "model": 1}
    assert mgr.status()["cached_models"] == ["fake/model-id"]

    # unload_models clears the cache so a subsequent query reloads cleanly.
    assert mgr.unload_models() == 1
    assert mgr.status()["cached_models"] == []
    query_kv_cartridge(mgr, "What is 2 + 2?", "fake/model-id", device="cpu", max_new_tokens=4)
    assert load_calls == {"tok": 2, "model": 2}


def test_kv_int4_nibble_packing_compression_and_error(tmp_path: Path) -> None:
    import torch

    from cogcore.memory.cas_cartridges import (
        DiskPagedBudgetManager,
        ModularKVCartridgeMeta,
        dequantize_kv_int4,
        is_packed_int4_kv,
        load_kv_cartridge,
        quantize_kv_int4,
        save_kv_cartridge,
    )

    torch.manual_seed(0)
    kv_bf16 = [
        (torch.randn(1, 4, 256, 128, dtype=torch.bfloat16), torch.randn(1, 4, 256, 128, dtype=torch.bfloat16))
        for _ in range(4)
    ]
    meta_bf16 = ModularKVCartridgeMeta(
        cartridge_id="bench_bf16", domain="test", title="Bench BF16",
        n_tokens=256, n_layers=4, n_kv_heads=4, head_dim=128, dtype="torch.bfloat16", keywords=["bench"],
    )
    meta_i4 = ModularKVCartridgeMeta(
        cartridge_id="bench_i4", domain="test", title="Bench INT4",
        n_tokens=256, n_layers=4, n_kv_heads=4, head_dim=128, dtype="torch.bfloat16", keywords=["bench"],
        quant_mode="int4", pack_mode="prefill_int4", source_text="Sample handbook text.",
    )
    p_bf = save_kv_cartridge(tmp_path / "bf16.kvcart", kv_bf16, meta_bf16, quant_mode="none")
    p_i4 = save_kv_cartridge(tmp_path / "int4.kvcart", kv_bf16, meta_i4, quant_mode="int4")

    ratio = p_bf.stat().st_size / p_i4.stat().st_size
    assert ratio >= 3.4, f"Expected >=3.4x compression, got {ratio:.2f}x"

    # Verify dequantization bound <= scale / 2 + 1e-3 (in float32 math)
    packed = quantize_kv_int4(kv_bf16)
    assert is_packed_int4_kv(packed)
    deq = dequantize_kv_int4(packed, dtype=torch.float32, device="cpu")
    for (k0, v0), (k1, v1) in zip(kv_bf16, deq):
        for orig, rec in ((k0.float(), k1), (v0.float(), v1)):
            scale = orig.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
            err = (orig - rec).abs()
            assert bool((err <= scale * 0.5 + 1e-3).all()), f"Max excess err: {float((err - scale * 0.5).max())}"

    # Verify DiskPagedBudgetManager tracks compressed resident bytes when dequantize=False
    raw_loaded, meta_loaded = load_kv_cartridge(p_i4, dequantize=False)
    assert is_packed_int4_kv(raw_loaded)
    assert meta_loaded.quant_mode == "int4"
    assert meta_loaded.source_text == "Sample handbook text."
    deq_loaded, _ = load_kv_cartridge(p_i4, dequantize=True, dtype=torch.bfloat16)
    assert isinstance(deq_loaded, list) and deq_loaded[0][0].dtype == torch.bfloat16

    mgr_bf = DiskPagedBudgetManager(max_resident_mb=32.0, device="cpu")
    mgr_i4 = DiskPagedBudgetManager(max_resident_mb=32.0, device="cpu")
    mgr_bf.register(p_bf)
    mgr_i4.register(p_i4)
    mgr_bf.fetch(["bench_bf16"])
    mgr_i4.fetch(["bench_i4"])
    assert mgr_bf.stats()["resident_mb"] / mgr_i4.stats()["resident_mb"] >= 3.4


def test_rope_shift_identity_and_additivity() -> None:
    import torch

    from cogcore.memory.cas_cartridges import rope_shift_keys, stitch_kv_prefixes

    class _FakeRotary(torch.nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv, persistent=False)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
            freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos(), emb.sin()

    torch.manual_seed(7)
    rot = _FakeRotary(dim=8)
    ks = [torch.randn(1, 2, 5, 8, dtype=torch.float32) for _ in range(3)]

    # Identity at delta=0
    k_id = rope_shift_keys(ks, 0, rot)
    for a, b in zip(ks, k_id):
        assert torch.equal(a, b)

    # Additivity: shift(shift(k, 4), 7) == shift(k, 11)
    k_11_step = rope_shift_keys(rope_shift_keys(ks, 4, rot), 7, rot)
    k_11_direct = rope_shift_keys(ks, 11, rot)
    for a, b in zip(k_11_step, k_11_direct):
        assert float((a - b).abs().max()) < 1e-4

    # no_rope_layers skipping
    k_skip = rope_shift_keys(ks, 9, rot, no_rope_layers=[1])
    assert not torch.equal(k_skip[0], ks[0])
    assert torch.equal(k_skip[1], ks[1])
    assert not torch.equal(k_skip[2], ks[2])

    # stitch_kv_prefixes shifts shard 1 by len(shard 0)
    s0 = [(ks[0], ks[0].clone())]
    s1 = [(ks[1], ks[1].clone())]
    stitched = stitch_kv_prefixes([s0, s1], rotary_emb=rot)
    assert stitched[0][0].shape[-2] == 10
    assert torch.equal(stitched[0][0][:, :, :5, :], ks[0])
    expected_s1 = rope_shift_keys([ks[1]], 5, rot)[0]
    assert float((stitched[0][0][:, :, 5:, :] - expected_s1).abs().max()) < 1e-5


def test_kv_runtime_probes_and_selective_joint_prefill(tmp_path: Path, monkeypatch) -> None:
    import types

    import numpy as np
    import torch
    import transformers

    from cogcore.runtime.kv_runtime import CONFLICT_OVERRIDE_TEXT

    p1, p2 = _write_policies(tmp_path)
    kv1 = tmp_path / "p2025.kvcart"
    kv2 = tmp_path / "p2026.kvcart"
    pack_kv_cartridge([p1], kv1, model_id="demo://kv-offline", name="Policy 2025", domain="security", kv_tokens=8, pack_mode="prefill_int4")
    pack_kv_cartridge([p2], kv2, model_id="demo://kv-offline", name="Policy 2026", domain="security", kv_tokens=8, pack_mode="prefill_int4")

    # Save two tiny 1-layer synthetic probes:
    # - suff_high always triggers abstention (prob ~ 1.0)
    # - prec_high triggers CONFLICT override; prec_low passes through to model generation
    def _save_probe(name: str, bias: float, key: str = "threshold_fa5") -> Path:
        out = tmp_path / name
        np.savez_compressed(
            out,
            mu=np.zeros(4, dtype=np.float32),
            sd=np.ones(4, dtype=np.float32),
            w=np.zeros(4, dtype=np.float32),
            b=np.asarray([bias], dtype=np.float32),
            layer_index=np.asarray([1], dtype=np.int32),
            **{key: np.asarray([0.5], dtype=np.float32)},
        )
        return out

    suff_high = _save_probe("suff_high.npz", +10.0, key="threshold_fa5")
    prec_high = _save_probe("prec_high.npz", +10.0, key="threshold")
    prec_low = _save_probe("prec_low.npz", -10.0, key="threshold")

    class _FakeTok:
        pad_token = None
        eos_token = "</s>"
        eos_token_id = 2

        def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
            return {"input_ids": torch.tensor([[1, 3, 4]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "24 hours"

    class _FakeLayer(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _FakeRotary(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float32), persistent=False)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
            f = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
            e = torch.cat((f, f), dim=-1)
            return e.cos(), e.sin()

    class _FakeBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_FakeLayer()])
            self.rotary_emb = _FakeRotary()

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeBackbone()
            self.p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def forward(self, input_ids=None, past_key_values=None, attention_mask=None, position_ids=None, use_cache=True):
            h = torch.ones((1, input_ids.shape[1], 4), dtype=torch.float32)
            _ = self.model.layers[0](h)
            logits = torch.full((1, input_ids.shape[1], 8), -10.0, dtype=torch.float32)
            logits[:, -1, 5] = 10.0 if input_ids.shape[1] > 1 else -10.0
            logits[:, -1, 2] = 10.0 if input_ids.shape[1] == 1 else -10.0
            return types.SimpleNamespace(logits=logits, past_key_values=past_key_values)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda _mid: _FakeTok()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(lambda _mid, **kw: _FakeModel()))

    mgr = KVRuntimeManager(max_resident_mb=4.0, device="cpu")
    mgr.register_kv(kv1)
    mgr.register_kv(kv2)

    # (a) Stitched sufficiency probe overrides to ABSTAIN_TEXT (and loads threshold_fa5 key!)
    rs = query_kv_cartridge(
        mgr, "What is the security breach notification window?", "fake/probe-model",
        device="cpu", top_k=2, sufficiency_probe_path=suff_high,
    )
    assert rs["answer"] == ABSTAIN_TEXT
    assert rs["probe_sufficiency"] is not None and rs["probe_sufficiency"]["decision"] is True
    assert rs["used_joint_prefill"] is False
    assert all(v == "int4" for v in rs["quant_modes"].values())

    # (b) Selective Joint Re-Prefill + precedence probe firing -> CONFLICT_OVERRIDE_TEXT
    rp_hi = query_kv_cartridge(
        mgr, "What is the security breach notification window?", "fake/probe-model",
        device="cpu", top_k=2, verify_policy_conflict=True, precedence_probe_path=prec_high,
    )
    assert rp_hi["used_joint_prefill"] is True
    assert rp_hi["answer"] == CONFLICT_OVERRIDE_TEXT
    assert rp_hi["probe_precedence"] is not None and rp_hi["probe_precedence"]["decision"] is True

    # (c) Selective Joint Re-Prefill + precedence probe silent -> normal decoded answer
    rp_lo = query_kv_cartridge(
        mgr, "What is the security breach notification window?", "fake/probe-model",
        device="cpu", top_k=2, verify_policy_conflict=True, precedence_probe_path=prec_low,
    )
    assert rp_lo["used_joint_prefill"] is True
    assert rp_lo["answer"] == "24 hours"
    assert rp_lo["probe_precedence"] is not None and rp_lo["probe_precedence"]["decision"] is False
