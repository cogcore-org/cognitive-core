"""OpenAI-compatible live-swap Cartridge proxy server and zero-dependency MCP stdio server."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, TextIO

from cogcore.memory.fts_index import SearchResult
from cogcore.runtime.cartridge import ABSTAIN_TEXT, CartridgeManager, route_query

_GROUNDING_SYSTEM_PROMPT = (
    "Answer the question concisely using ONLY the provided context. "
    f"If the context is insufficient or contradictory/unanswerable, reply exactly: {ABSTAIN_TEXT}"
)


def _format_context(hits: list[SearchResult]) -> str:
    blocks = [f"[{i}] {h.title}: {h.text}" for i, h in enumerate(hits, start=1)]
    return "Context:\n" + "\n\n".join(blocks)


def _hits_to_json(hits: list[SearchResult]) -> list[dict[str, Any]]:
    return [
        {
            "doc_id": h.doc_id,
            "title": h.title,
            "text": h.text,
            "score": round(float(h.score), 6),
            "metadata": h.metadata,
        }
        for h in hits
    ]


def _forward_chat_completion(backend_url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    url = backend_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _make_abstain_response(model: str, latency_ms: float) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-cogcore-abstain-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": ABSTAIN_TEXT},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "cogcore_route": "STRICT_ABSTAIN",
        "cogcore_citations": [],
        "cogcore_router_latency_ms": latency_ms,
    }


def start_openai_proxy_server(
    manager: CartridgeManager,
    *,
    backend_url: str,
    default_model: str = "cogcore-1",
    host: str = "127.0.0.1",
    port: int = 8765,
    strict_abstain: bool = True,
    top_k: int = 4,
    backend_timeout: float = 120.0,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start an OpenAI-compatible HTTP proxy that mounts/swaps/unplugs cartridges live."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "cartridge": manager.status()})
                return
            if self.path == "/v1/cartridges/status":
                self._send_json(200, manager.status())
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": default_model, "object": "model", "owned_by": "cogcore"}],
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if self.path == "/v1/cartridges/mount":
                path = str(body.get("path", "")).strip()
                if not path:
                    self._send_json(400, {"error": "Missing 'path' field."})
                    return
                try:
                    info = manager.mount(path)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, info)
                return

            if self.path == "/v1/cartridges/unplug":
                self._send_json(200, manager.unplug())
                return

            if self.path == "/v1/cartridges/query":
                q = str(body.get("query", "")).strip()
                k = int(body.get("top_k", top_k))
                mode = str(body.get("mode", "auto"))
                hits = manager.query(q, top_k=k, mode=mode)
                self._send_json(200, {"query": q, "hits": _hits_to_json(hits)})
                return

            if self.path == "/v1/chat/completions":
                messages = list(body.get("messages") or [])
                user_text = ""
                user_idx = -1
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i].get("role") == "user":
                        user_text = str(messages[i].get("content", ""))
                        user_idx = i
                        break
                model_name = str(body.get("model") or default_model)
                decision = route_query(user_text, manager, top_k=top_k)
                route = decision["route"]
                hits = decision["hits"]

                if route == "STRICT_ABSTAIN" and strict_abstain:
                    self._send_json(200, _make_abstain_response(model_name, decision["latency_ms"]))
                    return

                fwd = dict(body)
                fwd["model"] = model_name
                if route == "MOUNT_CARTRIDGE" and user_idx >= 0:
                    new_msgs = [dict(m) for m in messages]
                    ctx = _format_context(hits)
                    new_msgs[user_idx]["content"] = f"{ctx}\n\nQuestion: {user_text}"
                    if not new_msgs or new_msgs[0].get("role") != "system":
                        new_msgs.insert(0, {"role": "system", "content": _GROUNDING_SYSTEM_PROMPT})
                    else:
                        existing = str(new_msgs[0].get("content", "")).strip()
                        if ABSTAIN_TEXT not in existing:
                            new_msgs[0]["content"] = f"{_GROUNDING_SYSTEM_PROMPT}\n{existing}"
                    fwd["messages"] = new_msgs

                try:
                    resp = _forward_chat_completion(backend_url, fwd, timeout=backend_timeout)
                except urllib.error.URLError as exc:
                    self._send_json(502, {"error": f"Backend request failed: {exc}"})
                    return

                resp["cogcore_route"] = route
                resp["cogcore_citations"] = _hits_to_json(hits) if route == "MOUNT_CARTRIDGE" else []
                resp["cogcore_router_latency_ms"] = decision["latency_ms"]
                self._send_json(200, resp)
                return

            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    srv = ThreadingHTTPServer((host, int(port)), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "mount_cartridge",
        "description": "Atomically unplug any active cartridge and mount a .cartridge SQLite knowledge store.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to the .cartridge file."}},
            "required": ["path"],
        },
    },
    {
        "name": "unplug_cartridge",
        "description": "Unmount the active cartridge so the reasoning core runs bookless with zero stale knowledge.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cartridge_status",
        "description": "Return whether a cartridge is currently mounted along with its metadata and swap count.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "query_cartridge",
        "description": "Search the currently mounted cartridge and return grounded evidence passages.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "top_k": {"type": "integer", "description": "Maximum passages to return.", "default": 4},
            },
            "required": ["query"],
        },
    },
]


def _handle_mcp_request(manager: CartridgeManager, req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cogcore-cartridge", "version": "1.0.0"},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _MCP_TOOLS}}

    if method == "tools/call":
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            if name == "mount_cartridge":
                data = manager.mount(str(args["path"]))
            elif name == "unplug_cartridge":
                data = manager.unplug()
            elif name == "cartridge_status":
                data = manager.status()
            elif name == "query_cartridge":
                hits = manager.query(str(args["query"]), top_k=int(args.get("top_k", 4)))
                data = {"hits": _hits_to_json(hits)}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_mcp_stdio(
    manager: CartridgeManager,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Serve MCP JSON-RPC 2.0 cartridge tools over stdio."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    for line in in_stream:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            out_stream.write(json.dumps(err) + "\n")
            out_stream.flush()
            continue
        resp = _handle_mcp_request(manager, req)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
