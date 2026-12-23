"""Tests for the live-swap .cartridge runtime, 3-way router, OpenAI proxy, and MCP stdio server."""

from __future__ import annotations

import io
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cogcore.runtime import (
    ABSTAIN_TEXT,
    CartridgeManager,
    inspect_cartridge,
    pack_cartridge,
    route_query,
    run_mcp_stdio,
    start_openai_proxy_server,
)


def _write_sources(base: Path) -> tuple[Path, Path]:
    world_a = base / "world_a"
    world_b = base / "world_b"
    world_a.mkdir()
    world_b.mkdir()
    (world_a / "facts.md").write_text(
        "# Zephyria Almanac\n\nThe official capital of Zephyria is Lumina Harbor. Its currency is the Solar.\n",
        encoding="utf-8",
    )
    (world_a / "notes.txt").write_text(
        "The founder of Aether Labs is Dr. Mira Vance, established in 2041.",
        encoding="utf-8",
    )
    (world_a / "records.jsonl").write_text(
        json.dumps({"id": "rec1", "title": "Port Authority", "text": "The deepest port in Zephyria is Spire Bay."})
        + "\n",
        encoding="utf-8",
    )
    (world_b / "facts.md").write_text(
        "# Zephyria Revised Almanac\n\nThe official capital of Zephyria is Neo-Cobalt. Its currency is the Crown.\n",
        encoding="utf-8",
    )
    return world_a, world_b


def test_pack_inspect_and_live_hotswap_zero_bleed(tmp_path: Path) -> None:
    world_a, world_b = _write_sources(tmp_path)
    cart_a = tmp_path / "world_a.cartridge"
    cart_b = tmp_path / "world_b.cartridge"

    info_a = pack_cartridge([world_a], cart_a, name="World A", description="Original almanac")
    info_b = pack_cartridge([world_b], cart_b, name="World B", description="Updated almanac")

    assert info_a["chunk_count"] == 3
    assert info_a["source_count"] == 3
    assert inspect_cartridge(cart_a)["name"] == "World A"
    assert info_b["chunk_count"] == 1

    mgr = CartridgeManager()
    try:
        # Unplugged: returns zero hits and routes to STRICT_ABSTAIN
        assert mgr.query("capital of Zephyria") == []
        assert route_query("What is the capital of Zephyria?", mgr)["route"] == "STRICT_ABSTAIN"

        # Mount World A
        mgr.mount(cart_a)
        hits_a = mgr.query("capital of Zephyria", top_k=2)
        assert any("Lumina Harbor" in h.text for h in hits_a)
        assert all("Neo-Cobalt" not in h.text for h in hits_a)

        # Hot-swap to World B -> zero bleed from World A
        mgr.mount(cart_b)
        assert mgr.status()["swaps"] == 2
        hits_b = mgr.query("capital of Zephyria", top_k=2)
        assert any("Neo-Cobalt" in h.text for h in hits_b)
        assert all("Lumina Harbor" not in h.text for h in hits_b)
        assert mgr.query("Dr. Mira Vance Aether Labs") == []

        # Unplug -> back to bookless
        unplugged = mgr.unplug()
        assert unplugged["mounted"] is False
        assert unplugged["previous"] == "World B"
        assert mgr.query("capital of Zephyria") == []
    finally:
        mgr.close()


def test_3way_router(tmp_path: Path) -> None:
    world_a, _ = _write_sources(tmp_path)
    cart_a = tmp_path / "world_a.cartridge"
    pack_cartridge([world_a], cart_a, name="World A")

    mgr = CartridgeManager()
    try:
        mgr.mount(cart_a)
        assert route_query("Calculate 17 * 24 + 5", mgr)["route"] == "BYPASS_REASONING"
        assert route_query("Write a Python function to reverse a list", mgr)["route"] == "BYPASS_REASONING"
        dec_mount = route_query("What is the capital of Zephyria?", mgr)
        assert dec_mount["route"] == "MOUNT_CARTRIDGE"
        assert any("Lumina Harbor" in h.text for h in dec_mount["hits"])
        assert route_query("What is the wingspan of an extinct Martian owl?", mgr)["route"] == "STRICT_ABSTAIN"
    finally:
        mgr.close()


def test_openai_proxy_mount_swap_and_abstain(tmp_path: Path) -> None:
    world_a, world_b = _write_sources(tmp_path)
    cart_a = tmp_path / "world_a.cartridge"
    cart_b = tmp_path / "world_b.cartridge"
    pack_cartridge([world_a], cart_a, name="World A")
    pack_cartridge([world_b], cart_b, name="World B")

    seen_payloads: list[dict] = []

    class _MockBackend(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8"))
            seen_payloads.append(payload)
            resp = {
                "id": "mock-1",
                "object": "chat.completion",
                "model": payload.get("model", "mock"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "MOCK_OK"}, "finish_reason": "stop"}],
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    backend = ThreadingHTTPServer(("127.0.0.1", 0), _MockBackend)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    backend_url = f"http://127.0.0.1:{backend.server_address[1]}/v1"

    mgr = CartridgeManager()
    proxy, _ = start_openai_proxy_server(mgr, backend_url=backend_url, default_model="cogcore-test", port=0)
    base = f"http://127.0.0.1:{proxy.server_address[1]}"

    def _post(path: str, data: dict) -> dict:
        req = urllib.request.Request(
            base + path,
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 1. Unplugged factual query -> STRICT_ABSTAIN without hitting backend
        r1 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Capital of Zephyria?"}]})
        assert r1["cogcore_route"] == "STRICT_ABSTAIN"
        assert r1["choices"][0]["message"]["content"] == ABSTAIN_TEXT
        assert len(seen_payloads) == 0

        # 2. Pure math -> BYPASS_REASONING directly to backend
        r2 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Calculate 17 * 24"}]})
        assert r2["cogcore_route"] == "BYPASS_REASONING"
        assert len(seen_payloads) == 1

        # 3. Mount World A -> injects Lumina Harbor context + citations
        _post("/v1/cartridges/mount", {"path": str(cart_a)})
        r3 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Capital of Zephyria?"}]})
        assert r3["cogcore_route"] == "MOUNT_CARTRIDGE"
        assert any("Lumina Harbor" in c["text"] for c in r3["cogcore_citations"])
        assert "Lumina Harbor" in seen_payloads[-1]["messages"][-1]["content"]

        # 4. Hot-swap to World B -> injects Neo-Cobalt only
        _post("/v1/cartridges/mount", {"path": str(cart_b)})
        r4 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Capital of Zephyria?"}]})
        assert r4["cogcore_route"] == "MOUNT_CARTRIDGE"
        assert "Neo-Cobalt" in seen_payloads[-1]["messages"][-1]["content"]
        assert "Lumina Harbor" not in seen_payloads[-1]["messages"][-1]["content"]

        # 5. Unplug -> back to STRICT_ABSTAIN
        _post("/v1/cartridges/unplug", {})
        r5 = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Capital of Zephyria?"}]})
        assert r5["cogcore_route"] == "STRICT_ABSTAIN"
        assert r5["choices"][0]["message"]["content"] == ABSTAIN_TEXT
    finally:
        proxy.shutdown()
        backend.shutdown()
        mgr.close()


def test_mcp_stdio_protocol(tmp_path: Path) -> None:
    world_a, _ = _write_sources(tmp_path)
    cart_a = tmp_path / "world_a.cartridge"
    pack_cartridge([world_a], cart_a, name="World A")

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mount_cartridge", "arguments": {"path": str(cart_a)}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "query_cartridge", "arguments": {"query": "capital of Zephyria", "top_k": 2}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "unplug_cartridge", "arguments": {}}},
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    out_buf = io.StringIO()
    mgr = CartridgeManager()
    try:
        run_mcp_stdio(mgr, stdin=in_buf, stdout=out_buf)
    finally:
        mgr.close()

    resps = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert [r["id"] for r in resps] == [1, 2, 3, 4, 5]
    tool_names = {t["name"] for t in resps[1]["result"]["tools"]}
    assert tool_names == {"mount_cartridge", "unplug_cartridge", "cartridge_status", "query_cartridge"}
    mount_payload = json.loads(resps[2]["result"]["content"][0]["text"])
    assert mount_payload["mounted"] is True
    query_payload = json.loads(resps[3]["result"]["content"][0]["text"])
    assert any("Lumina Harbor" in h["text"] for h in query_payload["hits"])
    unplug_payload = json.loads(resps[4]["result"]["content"][0]["text"])
    assert unplug_payload["mounted"] is False
