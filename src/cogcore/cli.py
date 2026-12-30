"""Command-line interface for Cognitive Core live-swap cartridges."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from cogcore.runtime.cartridge import CartridgeManager, inspect_cartridge, pack_cartridge, route_query
from cogcore.runtime.diff import run_diff_cli
from cogcore.runtime.server import run_mcp_stdio, start_openai_proxy_server


def _import_kv_helpers():
    try:
        from cogcore.memory.cas_cartridges import load_kv_cartridge_meta
        from cogcore.runtime.kv_runtime import KVRuntimeManager, pack_kv_cartridge, query_kv_cartridge
    except ImportError as exc:
        raise RuntimeError(
            'Modular KV cartridges (.kvcart) require PyTorch & Transformers. '
            'Install with: pip install "cogcore[kv]"'
        ) from exc
    return load_kv_cartridge_meta, KVRuntimeManager, pack_kv_cartridge, query_kv_cartridge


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


_FALLBACK_POLICY_2025 = (
    "# Enterprise Security Policy 2025.1\n\n"
    "All confirmed security incidents must be reported within 72 hours. "
    "Production API keys must be rotated every 180 days. "
    "Approved primary cloud region is us-east-1.\n"
)
_FALLBACK_POLICY_2026 = (
    "# Enterprise Security Policy 2026.2 (Amended)\n\n"
    "All confirmed security incidents must be reported within 24 hours. "
    "Production API keys must be rotated every 90 days. "
    "Approved primary cloud region is eu-central-1.\n"
)
_FALLBACK_LEGAL_APEX = (
    "# Master Services Agreement — Apex Manufacturing\n\n"
    "Aggregate liability cap is $500,000. Payment terms are Net 30. Governing law is State of Delaware.\n"
)
_FALLBACK_LEGAL_NORTHSTAR = (
    "# Master Services Agreement — Northstar Biologics\n\n"
    "Aggregate liability cap is $2,000,000. Payment terms are Net 60. Governing law is England and Wales.\n"
)


def _cmd_demo(args: argparse.Namespace) -> int:
    use_cases = Path(__file__).resolve().parents[2] / "examples" / "use_cases"
    tmp_dir = Path(tempfile.mkdtemp(prefix="cogcore_demo_"))
    if args.scenario == "legal":
        src_a = Path(args.world_a) if args.world_a else (use_cases / "multi_client_legal" / "client_apex_msa.md")
        src_b = Path(args.world_b) if args.world_b else (use_cases / "multi_client_legal" / "client_northstar_msa.md")
        label_a, label_b = "Client Apex MSA", "Client Northstar MSA"
        fb_a, fb_b = _FALLBACK_LEGAL_APEX, _FALLBACK_LEGAL_NORTHSTAR
    else:
        src_a = Path(args.world_a) if args.world_a else (use_cases / "versioned_policy" / "security_policy_2025.md")
        src_b = Path(args.world_b) if args.world_b else (use_cases / "versioned_policy" / "security_policy_2026_amended.md")
        label_a, label_b = "Security Policy 2025.1", "Security Policy 2026.2"
        fb_a, fb_b = _FALLBACK_POLICY_2025, _FALLBACK_POLICY_2026

    if not src_a.is_file():
        src_a = tmp_dir / "cartridge_a.md"
        src_a.write_text(fb_a, encoding="utf-8")
    if not src_b.is_file():
        src_b = tmp_dir / "cartridge_b.md"
        src_b.write_text(fb_b, encoding="utf-8")

    cart_a = tmp_dir / "cartridge_a.cartridge"
    cart_b = tmp_dir / "cartridge_b.cartridge"
    info_a = pack_cartridge([src_a], cart_a, name=label_a)
    info_b = pack_cartridge([src_b], cart_b, name=label_b)

    mgr = CartridgeManager()
    mgr.mount(cart_a)
    presets = {label_a: str(cart_a), label_b: str(cart_b)}
    if args.check:
        try:
            res = {
                "status": "ok",
                "scenario": args.scenario,
                "backend": args.backend,
                "mounted": mgr.status(),
                "presets": {label_a: info_a["chunk_count"], label_b: info_b["chunk_count"]},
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


def _cmd_kv_info(args: argparse.Namespace) -> int:
    load_kv_cartridge_meta, _KVRuntimeManager, _pack_kv, _query_kv = _import_kv_helpers()
    print(json.dumps(load_kv_cartridge_meta(args.kvcart).to_dict(), indent=2))
    return 0


def _cmd_kv_pack(args: argparse.Namespace) -> int:
    _load_meta, _KVRuntimeManager, pack_kv_cartridge, _query_kv = _import_kv_helpers()
    qa_pairs = None
    if args.qa_json:
        raw = json.loads(Path(args.qa_json).expanduser().read_text(encoding="utf-8"))
        qa_pairs = [(str(it["question"]), str(it["answer"])) for it in raw]
    info = pack_kv_cartridge(
        args.sources,
        args.output,
        args.model,
        name=args.name or Path(args.output).stem,
        domain=args.domain,
        kv_tokens=args.tokens,
        steps=args.steps,
        lr=args.lr,
        device=args.device,
        qa_pairs=qa_pairs,
        pack_mode=args.pack_mode,
        max_prefill_tokens=args.max_prefill_tokens,
    )
    print(json.dumps(info, indent=2))
    return 0


def _resolve_cache_device(device_arg: str) -> str:
    if device_arg == "cuda":
        return "cuda"
    if device_arg == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return "cpu"


def _cmd_kv_query(args: argparse.Namespace) -> int:
    _load_meta, KVRuntimeManager, _pack_kv, query_kv_cartridge = _import_kv_helpers()
    mgr = KVRuntimeManager(max_resident_mb=args.max_resident_mb, device=_resolve_cache_device(args.device))
    target = Path(args.kvcart).expanduser()
    if target.is_dir():
        mgr.register_dir(target)
    else:
        mgr.register_kv(target)
    res = query_kv_cartridge(
        mgr,
        args.query,
        args.model,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        top_k=args.top_k,
        sufficiency_probe_path=args.sufficiency_probe or None,
        precedence_probe_path=args.precedence_probe or None,
        verify_policy_conflict=bool(args.verify_policy_conflict),
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    mgr = CartridgeManager()
    kv_mgr = None
    try:
        if args.cartridge:
            mgr.mount(args.cartridge)
        if args.kv_cartridge:
            _load_meta, KVRuntimeManager, _pack_kv, _query_kv = _import_kv_helpers()
            kv_mgr = KVRuntimeManager(max_resident_mb=args.max_resident_mb, device=_resolve_cache_device(getattr(args, "device", "auto")))
            kp = Path(args.kv_cartridge).expanduser()
            if kp.is_dir():
                kv_mgr.register_dir(kp)
            else:
                kv_mgr.register_kv(kp)
        run_mcp_stdio(mgr, kv_manager=kv_mgr)
    finally:
        mgr.close()
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    return run_diff_cli(
        backend=args.backend,
        base_model=args.base_model,
        cogcore_model=args.cogcore_model,
        max_tokens=args.max_tokens,
        allow_think=args.allow_think,
        dry_run=args.dry_run,
        as_json=args.json,
    )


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

    p_mcp = sub.add_parser("mcp", help="Run MCP stdio server exposing cartridge & .kvcart hot-swap tools.")
    p_mcp.add_argument("--cartridge", default="", help="Optional initial .cartridge to mount.")
    p_mcp.add_argument("--kv-cartridge", default="", help="Optional initial .kvcart file or directory to register.")
    p_mcp.add_argument("--max-resident-mb", type=float, default=96.0)
    p_mcp.set_defaults(func=_cmd_mcp)

    p_kvi = sub.add_parser("kv-info", help="Inspect a .kvcart modular KV cartridge sidecar.")
    p_kvi.add_argument("kvcart", help="Path to .kvcart file.")
    p_kvi.set_defaults(func=_cmd_kv_info)

    p_kvp = sub.add_parser("kv-pack", help="Pack source documents into a self-studied .kvcart modular KV cartridge.")
    p_kvp.add_argument("sources", nargs="+", help="Input files or directories.")
    p_kvp.add_argument("-o", "--output", required=True, help="Output .kvcart file path.")
    p_kvp.add_argument("--model", required=True, help="HuggingFace model ID, local path, or demo://kv-offline.")
    p_kvp.add_argument("--name", default="", help="Human-readable cartridge title.")
    p_kvp.add_argument("--domain", default="custom", help="Domain label for CAS routing.")
    p_kvp.add_argument("--tokens", type=int, default=128, help="Compressed KV prefix length.")
    p_kvp.add_argument("--steps", type=int, default=160, help="Self-study distillation steps.")
    p_kvp.add_argument("--lr", type=float, default=1.5e-2)
    p_kvp.add_argument("--device", default="auto")
    p_kvp.add_argument("--qa-json", default="", help="Optional JSON list of {question, answer} pairs.")
    p_kvp.add_argument("--pack-mode", choices=("self_study", "prefill_bf16", "prefill_int4"), default="self_study")
    p_kvp.add_argument("--max-prefill-tokens", type=int, default=4096)
    p_kvp.set_defaults(func=_cmd_kv_pack)

    p_kvq = sub.add_parser("kv-query", help="Route & query registered .kvcart shard(s) under a strict memory cap.")
    p_kvq.add_argument("kvcart", help="Path to a .kvcart file or directory of shards.")
    p_kvq.add_argument("query", help="User query text.")
    p_kvq.add_argument("--model", required=True, help="HuggingFace model ID, local path, or demo://kv-offline.")
    p_kvq.add_argument("--max-resident-mb", type=float, default=96.0)
    p_kvq.add_argument("--top-k", type=int, default=1)
    p_kvq.add_argument("--max-new-tokens", type=int, default=64)
    p_kvq.add_argument("--device", default="auto")
    p_kvq.add_argument("--verify-policy-conflict", action="store_true")
    p_kvq.add_argument("--sufficiency-probe", default="")
    p_kvq.add_argument("--precedence-probe", default="")
    p_kvq.set_defaults(func=_cmd_kv_query)

    p_demo = sub.add_parser("demo", help="Launch interactive Hot-Swap Web Playground (versioned policy or multi-client legal).")
    p_demo.add_argument("--scenario", choices=("policy", "legal"), default="policy", help="Default document pair.")
    p_demo.add_argument("--backend", default="demo://offline", help="Backend URL (default: demo://offline zero-GPU mode).")
    p_demo.add_argument("--model", default="cogcore-1.0")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8765)
    p_demo.add_argument("--world-a", default="", help="Optional path to Cartridge A source file.")
    p_demo.add_argument("--world-b", default="", help="Optional path to Cartridge B source file.")
    p_demo.add_argument("--check", action="store_true", help="Verify packing/mounting and exit immediately.")
    p_demo.set_defaults(func=_cmd_demo)

    p_diff = sub.add_parser("diff", help="Side-by-side strict-RAG faithfulness diff (Base vs. Cognitive Core).")
    p_diff.add_argument("--backend", default="http://127.0.0.1:11434/v1", help="OpenAI-compatible Ollama/vLLM endpoint.")
    p_diff.add_argument("--base-model", default="qwen3:4b", help="Unpruned baseline model name.")
    p_diff.add_argument("--cogcore-model", default="hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M", help="Cognitive Core model name.")
    p_diff.add_argument("--max-tokens", type=int, default=512, help="Max generation tokens per prompt.")
    p_diff.add_argument("--allow-think", action="store_true", help="Leave reasoning/think mode enabled on supporting backends.")
    p_diff.add_argument("--dry-run", action="store_true", help="Print test cases and setup commands without calling the backend.")
    p_diff.add_argument("--json", action="store_true", help="Emit JSON results.")
    p_diff.set_defaults(func=_cmd_diff)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
