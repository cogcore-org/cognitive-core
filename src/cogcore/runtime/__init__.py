"""Live-swap external knowledge cartridge runtime, 3-way router, OpenAI proxy, and MCP server."""

from cogcore.runtime.cartridge import (
    ABSTAIN_TEXT,
    CartridgeManager,
    inspect_cartridge,
    pack_cartridge,
    route_query,
)
from cogcore.runtime.kv_runtime import (
    KVRuntimeManager,
    pack_kv_cartridge,
    query_kv_cartridge,
)
from cogcore.runtime.server import run_mcp_stdio, start_openai_proxy_server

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
