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


def test_pack_codebase_and_html_skips_noise_dirs(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    (repo / "src").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "__pycache__").mkdir()
    (repo / "node_modules").mkdir()
    (repo / "src" / "app.py").write_text("def compute_orbit(radius):\n    return radius * 6.283\n", encoding="utf-8")
    (repo / "config.yaml").write_text("service: helios-router\nport: 8765\n", encoding="utf-8")
    (repo / "guide.html").write_text("<html><body><h1>Atlas Spec</h1><p>Turbines launch in Zurich.</p></body></html>", encoding="utf-8")
    (repo / ".git" / "config.txt").write_text("should be ignored git secret", encoding="utf-8")
    (repo / "__pycache__" / "junk.py").write_text("should be ignored pycache", encoding="utf-8")
    (repo / "node_modules" / "pkg.js").write_text("should be ignored node_modules", encoding="utf-8")

    cart = tmp_path / "repo.cartridge"
    info = pack_cartridge([repo], cart, name="Sample Repo")
    assert info["source_count"] == 3

    mgr = CartridgeManager()
    try:
        mgr.mount(cart)
        assert any("compute_orbit" in h.text for h in mgr.query("compute_orbit radius"))
        assert any("helios-router" in h.text for h in mgr.query("helios-router"))
        html_hits = mgr.query("Atlas Spec Zurich")
        assert any("Zurich" in h.text and "<p>" not in h.text for h in html_hits)
        assert mgr.query("ignored git secret") == []
        assert mgr.query("ignored pycache") == []
        assert mgr.query("ignored node_modules") == []
    finally:
        mgr.close()


def test_pack_minimal_pdf(tmp_path: Path) -> None:
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
        b"4 0 obj << /Length 68 >> stream\n"
        b"BT /F1 12 Tf 72 720 Td (Helios Dynamics policy specifies Zurich HQ.) Tj ET\n"
        b"endstream endobj\n"
        b"%%EOF\n"
    )
    pdf_path = tmp_path / "policy.pdf"
    pdf_path.write_bytes(pdf_bytes)
    cart = tmp_path / "pdf.cartridge"
    info = pack_cartridge([pdf_path], cart, name="Policy PDF")
    assert info["chunk_count"] >= 1
    mgr = CartridgeManager()
    try:
        mgr.mount(cart)
        hits = mgr.query("Helios Dynamics Zurich")
        assert any("Zurich" in h.text for h in hits)
    finally:
        mgr.close()


def test_playground_html_presets_swap_and_offline_demo_backend(tmp_path: Path) -> None:
    wa = tmp_path / "wa.md"
    wb = tmp_path / "wb.md"
    wa.write_text("# World A\n\nHelios Dynamics is led by CEO Elena Vance.\n", encoding="utf-8")
    wb.write_text("# World B\n\nHelios Dynamics is led by CEO Marcus Lin.\n", encoding="utf-8")
    ca = tmp_path / "wa.cartridge"
    cb = tmp_path / "wb.cartridge"
    pack_cartridge([wa], ca, name="World A")
    pack_cartridge([wb], cb, name="World B")

    mgr = CartridgeManager()
    mgr.mount(ca)
    srv, _ = start_openai_proxy_server(
        mgr,
        backend_url="demo://offline",
        default_model="cogcore-demo",
        port=0,
        preset_cartridges={"World A": str(ca), "World B": str(cb)},
    )
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def _get(path: str) -> tuple[str, bytes]:
        with urllib.request.urlopen(base + path, timeout=10) as r:
            return r.headers.get("Content-Type", ""), r.read()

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
        ctype, html_raw = _get("/")
        assert "text/html" in ctype
        assert b"Bookless Core + Swappable Cartridges" in html_raw

        _, presets_raw = _get("/v1/cartridges/presets")
        assert set(json.loads(presets_raw.decode("utf-8"))["presets"].keys()) == {"World A", "World B"}

        r_a = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Who is the CEO of Helios Dynamics?"}]})
        assert r_a["cogcore_route"] == "MOUNT_CARTRIDGE"
        assert "Elena Vance" in r_a["choices"][0]["message"]["content"]

        _post("/v1/cartridges/swap", {"path": str(cb)})
        r_b = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Who is the CEO of Helios Dynamics?"}]})
        assert "Marcus Lin" in r_b["choices"][0]["message"]["content"]
        assert "Elena Vance" not in r_b["choices"][0]["message"]["content"]

        _post("/v1/cartridges/swap", {"path": ""})
        r_u = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Who is the CEO of Helios Dynamics?"}]})
        assert r_u["cogcore_route"] == "STRICT_ABSTAIN"
        assert r_u["choices"][0]["message"]["content"] == ABSTAIN_TEXT

        r_m = _post("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 17 * 24?"}]})
        assert r_m["cogcore_route"] == "BYPASS_REASONING"
        assert r_m["choices"][0]["message"]["content"] == "408"
    finally:
        srv.shutdown()
        mgr.close()


def test_cli_demo_check(capsys) -> None:
    from cogcore.cli import main

    rc = main(["demo", "--check"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["scenario"] == "policy"
    assert payload["mounted"]["mounted"] is True
    assert payload["mounted"]["cartridge"]["name"] == "Security Policy 2025.1"
    assert set(payload["presets"].keys()) == {"Security Policy 2025.1", "Security Policy 2026.2"}

    rc_legal = main(["demo", "--scenario", "legal", "--check"])
    assert rc_legal == 0
    payload_legal = json.loads(capsys.readouterr().out)
    assert payload_legal["mounted"]["cartridge"]["name"] == "Client Apex MSA"


def test_examples_cookbooks_pass() -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    for script_name, fn_name in [
        ("policy_amendment_hotswap.py", "run_policy_hotswap_audit"),
        ("multi_client_isolation_audit.py", "run_multi_client_audit"),
    ]:
        script_path = repo_root / "examples" / "scripts" / script_name
        spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = getattr(mod, fn_name)(backend="demo://offline")
        assert res["all_passed"] is True, f"{script_name} failed: {res}"
