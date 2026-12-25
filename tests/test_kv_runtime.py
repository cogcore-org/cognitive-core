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
