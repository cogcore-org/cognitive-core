"""Live-swap external knowledge cartridge runtime, 3-way router, OpenAI proxy, and MCP server."""

from __future__ import annotations

from typing import Any

from cogcore.runtime.cartridge import (
    ABSTAIN_TEXT,
    CartridgeManager,
    inspect_cartridge,
    pack_cartridge,
    route_query,
)
from cogcore.runtime.server import run_mcp_stdio, start_openai_proxy_server

_KV_EXPORTS = frozenset({"KVRuntimeManager", "pack_kv_cartridge", "query_kv_cartridge"})


def __getattr__(name: str) -> Any:
    if name in _KV_EXPORTS:
        try:
            from cogcore.runtime import kv_runtime
        except ImportError as exc:
            raise ImportError(
                'Modular KV cartridges (.kvcart) require PyTorch & Transformers. '
                'Install with: pip install "cogcore[kv]"'
            ) from exc
        return getattr(kv_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ABSTAIN_TEXT",
    "CartridgeManager",
    "KVRuntimeManager",
    "inspect_cartridge",
    "pack_cartridge",
    "pack_kv_cartridge",
    "query_kv_cartridge",
    "route_query",
    "run_mcp_stdio",
    "start_openai_proxy_server",
]
