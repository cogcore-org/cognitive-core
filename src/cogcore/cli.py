"""Command-line interface for Cognitive Core live-swap cartridges."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from cogcore.runtime.cartridge import CartridgeManager, inspect_cartridge, pack_cartridge, route_query
from cogcore.runtime.server import run_mcp_stdio, start_openai_proxy_server


def _cmd_pack(args: argparse.Namespace) -> int:
    info = pack_cartridge(
        args.sources,
        args.output,
        name=args.name or Path(args.output).stem,
        description=args.description,
        chunk_words=args.chunk_words,
        overlap_words=args.overlap_words,
        embed=args.embed,
        model_id=args.embed_model,
    )
    print(json.dumps(info, indent=2))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    print(json.dumps(inspect_cartridge(args.cartridge), indent=2))
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    mgr = CartridgeManager()
    try:
        mgr.mount(args.cartridge)
        res = route_query(args.query, mgr, top_k=args.top_k)
        out = {
            "route": res["route"],
            "latency_ms": res["latency_ms"],
            "hits": [
                {"doc_id": h.doc_id, "title": h.title, "text": h.text, "score": round(float(h.score), 6)}
                for h in res["hits"]
            ],
        }
        print(json.dumps(out, indent=2))
    finally:
        mgr.close()
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    mgr = CartridgeManager()
    if args.cartridge:
        info = mgr.mount(args.cartridge)
        print(f"[cogcore] Mounted cartridge '{info['name']}' ({info['chunk_count']} chunks)", flush=True)
    else:
        print("[cogcore] Starting bookless (no cartridge mounted; strict abstain active)", flush=True)
    srv, _th = start_openai_proxy_server(
        mgr,
        backend_url=args.backend,
        default_model=args.model,
        host=args.host,
        port=args.port,
        strict_abstain=not args.no_strict_abstain,
        top_k=args.top_k,
    )
    print(f"[cogcore] OpenAI proxy listening on http://{args.host}:{srv.server_address[1]}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[cogcore] Shutting down.", flush=True)
    finally:
        srv.shutdown()
        mgr.close()
    return 0


_FALLBACK_WORLD_A = (
    "# World A (Initial Ledger)\n\n"
    "Helios Dynamics is led by CEO Elena Vance. "
    "Project Atlas is headquartered in Zurich. "
    "The Helios R&D budget for 2026 is $42M.\n"
)
_FALLBACK_WORLD_B = (
    "# World B (Updated Ledger)\n\n"
    "Helios Dynamics is led by CEO Marcus Lin. "
    "Project Atlas is headquartered in Neo-Kyoto. "
    "The Helios R&D budget for 2026 is $88M.\n"
)


def _cmd_demo(args: argparse.Namespace) -> int:
    repo_worlds = Path(__file__).resolve().parents[2] / "examples" / "worlds"
    tmp_dir = Path(tempfile.mkdtemp(prefix="cogcore_demo_"))
    world_a_src = Path(args.world_a) if args.world_a else (repo_worlds / "world_a.md")
    world_b_src = Path(args.world_b) if args.world_b else (repo_worlds / "world_b.md")
    if not world_a_src.is_file():
        world_a_src = tmp_dir / "world_a.md"
        world_a_src.write_text(_FALLBACK_WORLD_A, encoding="utf-8")
    if not world_b_src.is_file():
        world_b_src = tmp_dir / "world_b.md"
        world_b_src.write_text(_FALLBACK_WORLD_B, encoding="utf-8")

    cart_a = tmp_dir / "world_a.cartridge"
    cart_b = tmp_dir / "world_b.cartridge"
    info_a = pack_cartridge([world_a_src], cart_a, name="World A")
    info_b = pack_cartridge([world_b_src], cart_b, name="World B")

    mgr = CartridgeManager()
    mgr.mount(cart_a)
    presets = {"World A": str(cart_a), "World B": str(cart_b)}
    if args.check:
        try:
            res = {
                "status": "ok",
                "backend": args.backend,
                "mounted": mgr.status(),
                "presets": {"World A": info_a["chunk_count"], "World B": info_b["chunk_count"]},
            }
            print(json.dumps(res, indent=2))
        finally:
            mgr.close()
        return 0

    srv, _th = start_openai_proxy_server(
        mgr,
        backend_url=args.backend,
        default_model=args.model,
        host=args.host,
        port=args.port,
        preset_cartridges=presets,
    )
    url = f"http://{args.host}:{srv.server_address[1]}"
    print(f"[cogcore] Interactive Hot-Swap Playground: {url}/", flush=True)
    print(f"[cogcore] OpenAI proxy endpoint:           {url}/v1 (backend={args.backend})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[cogcore] Shutting down.", flush=True)
    finally:
        srv.shutdown()
        mgr.close()
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    mgr = CartridgeManager()
    try:
        if args.cartridge:
            mgr.mount(args.cartridge)
        run_mcp_stdio(mgr)
    finally:
        mgr.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cogcore",
        description="Cognitive Core CLI: pack, inspect, query, hot-swap, and serve external knowledge cartridges.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Pack .txt/.md/.jsonl files or directories into a .cartridge file.")
    p_pack.add_argument("sources", nargs="+", help="Input files or directories.")
    p_pack.add_argument("-o", "--output", required=True, help="Output .cartridge file path.")
    p_pack.add_argument("--name", default="", help="Human-readable cartridge name.")
    p_pack.add_argument("--description", default="", help="Optional description.")
    p_pack.add_argument("--chunk-words", type=int, default=180)
    p_pack.add_argument("--overlap-words", type=int, default=30)
    p_pack.add_argument("--embed", action="store_true", help="Precompute CPU BGE-small vectors inside cartridge.")
    p_pack.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p_pack.set_defaults(func=_cmd_pack)

    p_info = sub.add_parser("info", help="Inspect a .cartridge file.")
    p_info.add_argument("cartridge", help="Path to .cartridge file.")
    p_info.set_defaults(func=_cmd_info)

    p_query = sub.add_parser("query", help="Run Mode 3D 3-way routing & query against a .cartridge file.")
    p_query.add_argument("cartridge", help="Path to .cartridge file.")
    p_query.add_argument("query", help="User query text.")
    p_query.add_argument("--top-k", type=int, default=4)
    p_query.set_defaults(func=_cmd_query)

    p_serve = sub.add_parser("serve", help="Run OpenAI-compatible live-swap Cartridge proxy.")
    p_serve.add_argument("--backend", required=True, help="OpenAI-compatible backend URL (e.g. http://127.0.0.1:8080/v1).")
    p_serve.add_argument("--model", default="cogcore-1", help="Default model name.")
    p_serve.add_argument("--cartridge", default="", help="Optional initial .cartridge to mount.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--top-k", type=int, default=4)
    p_serve.add_argument("--no-strict-abstain", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Run MCP stdio server exposing cartridge hot-swap tools.")
    p_mcp.add_argument("--cartridge", default="", help="Optional initial .cartridge to mount.")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_demo = sub.add_parser("demo", help="Launch interactive Hot-Swap Web Playground (World A <-> World B <-> Bookless).")
    p_demo.add_argument("--backend", default="demo://offline", help="Backend URL (default: demo://offline zero-GPU mode).")
    p_demo.add_argument("--model", default="cogcore-1.1")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8765)
    p_demo.add_argument("--world-a", default="", help="Optional path to World A source file.")
    p_demo.add_argument("--world-b", default="", help="Optional path to World B source file.")
    p_demo.add_argument("--check", action="store_true", help="Verify packing/mounting and exit immediately.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
