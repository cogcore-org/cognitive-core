"""OpenAI-compatible live-swap Cartridge proxy server and zero-dependency MCP stdio server."""

from __future__ import annotations

import ast
import json
import operator
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, TextIO

from cogcore.memory.fts_index import SearchResult
from cogcore.runtime.cartridge import ABSTAIN_TEXT, CartridgeManager, route_query

if TYPE_CHECKING:
    from cogcore.runtime.kv_runtime import KVRuntimeManager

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


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(expr: str) -> str | None:
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def _ev(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_ev(n.left), _ev(n.right)))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_ev(n.operand)))
        raise ValueError("Unsupported expression")

    try:
        val = _ev(node)
    except Exception:
        return None
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6g}"


def _offline_demo_completion(payload: dict[str, Any], route: str, hits: list[SearchResult], model: str) -> dict[str, Any]:
    """Zero-GPU offline demo backend so `cogcore demo` runs anywhere before attaching Ollama/vLLM."""
    messages = list(payload.get("messages") or [])
    user_raw = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_raw = str(m.get("content", ""))
            break

    if route == "BYPASS_REASONING":
        cleaned = user_raw.replace("×", "*").replace("÷", "/").replace("^", "**")
        expr_m = re.search(r"([-(]*\d[\d().\s*/%+-]*\d|\d)", cleaned)
        ans = _safe_eval_expr(expr_m.group(1).strip()) if expr_m else None
        content = ans if ans is not None else "Offline demo mode supports arithmetic bypass. Connect --backend http://127.0.0.1:11434/v1 for full LLM generation."
    elif route == "MOUNT_CARTRIDGE" and hits:
        q_part = user_raw.split("Question:", 1)[-1].strip() if "Question:" in user_raw else user_raw
        q_toks = {t for t in re.findall(r"[a-z0-9]{3,}", q_part.lower()) if t not in {"what", "who", "where", "when", "which", "does", "from", "with", "that", "this", "the", "are", "for"}}
        best_sent = ""
        best_score = -1
        for h in hits:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", h.text):
                st = sent.strip()
                if not st:
                    continue
                s_toks = set(re.findall(r"[a-z0-9]{3,}", st.lower()))
                sc = len(q_toks & s_toks)
                if sc > best_score:
                    best_score = sc
                    best_sent = st
        content = best_sent or hits[0].text[:240]
    else:
        content = ABSTAIN_TEXT

    return {
        "id": f"chatcmpl-cogcore-demo-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": len(content.split()), "total_tokens": len(content.split())},
    }


_PLAYGROUND_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Cognitive Core — Live Hot-Swap Playground</title>
<style>
  :root { --bg:#0B1120; --panel:#111827; --border:#1E293B; --fg:#F1F5F9; --muted:#94A3B8; --blue:#38BDF8; --green:#10B981; --rose:#F43F5E; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:28px 18px; }
  .wrap { max-width:920px; margin:0 auto; }
  .hero { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:16px; }
  .eyebrow { color:var(--blue); font-size:11px; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; }
  h1 { margin:4px 0 2px; font-size:24px; }
  .sub { color:var(--muted); font-size:13px; margin:0; }
  .status-pill { padding:6px 12px; border-radius:999px; font-size:12px; font-weight:600; background:#0F172A; border:1px solid var(--border); }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
  .card h2 { font-size:12px; letter-spacing:0.06em; text-transform:uppercase; color:var(--muted); margin:0 0 10px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  button { cursor:pointer; background:#1E293B; color:var(--fg); border:1px solid #334155; border-radius:8px; padding:8px 13px; font-size:13px; font-weight:600; }
  button:hover { border-color:var(--blue); }
  button.active { background:#064E3B; border-color:var(--green); color:#ECFDF5; }
  button.danger:hover { border-color:var(--rose); }
  button.primary { background:#0284C7; border-color:#38BDF8; color:#fff; }
  input[type=text] { flex:1; min-width:240px; padding:10px 12px; border-radius:8px; border:1px solid #334155; background:#0B1120; color:var(--fg); font-size:14px; }
  .badge { display:inline-block; padding:4px 9px; border-radius:999px; font-size:11px; font-weight:700; margin-right:8px; }
  .b-mount { background:#064E3B; color:#6EE7B7; border:1px solid var(--green); }
  .b-bypass { background:#0C4A6E; color:#7DD3FC; border:1px solid var(--blue); }
  .b-abstain { background:#4C0519; color:#FDA4AF; border:1px solid var(--rose); }
  .answer { font-size:15px; line-height:1.5; margin:12px 0; padding:12px; border-radius:8px; background:#0B1120; border:1px solid var(--border); }
  .cite { font-size:12px; color:var(--muted); padding:8px 10px; background:#0F172A; border-left:2px solid var(--green); border-radius:4px; margin-top:6px; }
  .samples button { font-weight:500; font-size:12px; padding:5px 10px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <div class="eyebrow">Cognitive Core · Live-Swap Runtime</div>
      <h1>Bookless Core + Swappable Cartridges</h1>
      <p class="sub">Hot-swap isolated knowledge stores live with zero stale-memory bleed &amp; clean abstention.</p>
    </div>
    <div id="statusPill" class="status-pill">Loading...</div>
  </div>

  <div class="card">
    <h2>1. Active Cartridge Slot (Hot-Swap)</h2>
    <div id="presetButtons" class="row"></div>
    <div class="row" style="margin-top:10px;">
      <input id="customPath" type="text" placeholder="Custom .cartridge file path..." />
      <button onclick="mountCustom()">Mount Path</button>
      <button class="danger" onclick="swapCart('')">Unplug All (Bookless)</button>
    </div>
  </div>

  <div class="card">
    <h2>2. Ask the Core</h2>
    <div class="row">
      <input id="queryInput" type="text" value="What is the breach notification window?" onkeydown="if(event.key==='Enter')ask()" />
      <button class="primary" onclick="ask()">Send Query</button>
    </div>
    <div class="row samples" style="margin-top:8px;">
      <button onclick="setQ('What is the breach notification window?')">Breach Window (Policy)</button>
      <button onclick="setQ('What is the limitation of liability cap?')">Liability Cap (Legal)</button>
      <button onclick="setQ('What is 17 * 24?')">17 * 24 (Bypass)</button>
      <button onclick="setQ('What is the policy on personal cryptocurrency wallets?')">Missing Clause (Abstain)</button>
    </div>
  </div>

  <div class="card" id="resultCard" style="display:none;">
    <h2>3. Mode 3D Router Decision &amp; Answer</h2>
    <div id="routeMeta"></div>
    <div id="answerBox" class="answer"></div>
    <div id="citesBox"></div>
  </div>
</div>
<script>
let PRESETS = {};
async function refresh() {
  const [st, pr] = await Promise.all([
    fetch('/v1/cartridges/status').then(r=>r.json()),
    fetch('/v1/cartridges/presets').then(r=>r.json())
  ]);
  PRESETS = pr.presets || {};
  const pill = document.getElementById('statusPill');
  if (st.mounted && st.cartridge) {
    pill.textContent = 'Mounted: ' + st.cartridge.name + ' (' + st.cartridge.chunk_count + ' chunks · ' + st.swaps + ' swaps)';
    pill.style.borderColor = '#10B981';
  } else {
    pill.textContent = 'Bookless (No Cartridge Mounted)';
    pill.style.borderColor = '#F43F5E';
  }
  const box = document.getElementById('presetButtons');
  box.innerHTML = '';
  Object.entries(PRESETS).forEach(([label, path]) => {
    const b = document.createElement('button');
    b.textContent = 'Mount ' + label;
    if (st.mounted && st.cartridge && st.cartridge.name === label) b.className = 'active';
    b.onclick = () => swapCart(path);
    box.appendChild(b);
  });
}
async function swapCart(path) {
  await fetch('/v1/cartridges/swap', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({path})});
  await refresh();
}
async function mountCustom() {
  const p = document.getElementById('customPath').value.trim();
  if (p) await swapCart(p);
}
function setQ(q) { document.getElementById('queryInput').value = q; ask(); }
async function ask() {
  const q = document.getElementById('queryInput').value.trim();
  if (!q) return;
  const r = await fetch('/v1/chat/completions', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({messages:[{role:'user', content:q}]})
  }).then(x=>x.json());
  document.getElementById('resultCard').style.display = 'block';
  const route = r.cogcore_route || 'UNKNOWN';
  const cls = route === 'MOUNT_CARTRIDGE' ? 'b-mount' : (route === 'BYPASS_REASONING' ? 'b-bypass' : 'b-abstain');
  document.getElementById('routeMeta').innerHTML =
    '<span class="badge ' + cls + '">' + route + '</span>' +
    '<span style="color:#94A3B8;font-size:12px;">Router latency: ' + (r.cogcore_router_latency_ms ?? 0) + ' ms</span>';
  document.getElementById('answerBox').textContent = (r.choices && r.choices[0] && r.choices[0].message.content) || JSON.stringify(r);
  const cb = document.getElementById('citesBox');
  const cites = r.cogcore_citations || [];
  cb.innerHTML = cites.map((c,i) => '<div class="cite"><strong>[' + (i+1) + '] ' + c.title + '</strong>: ' + c.text + '</div>').join('');
}
refresh();
</script>
</body>
</html>
"""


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
    preset_cartridges: dict[str, str] | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start an OpenAI-compatible HTTP proxy (with built-in web playground) that hot-swaps cartridges live."""
    presets = dict(preset_cartridges or {})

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
            if self.path == "/" or self.path == "/playground":
                raw = _PLAYGROUND_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "cartridge": manager.status()})
                return
            if self.path == "/v1/cartridges/status":
                self._send_json(200, manager.status())
                return
            if self.path == "/v1/cartridges/presets":
                self._send_json(200, {"presets": presets})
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

            if self.path == "/v1/cartridges/swap":
                path = str(body.get("path", "")).strip()
                if not path:
                    self._send_json(200, {"swapped": True, "cartridge": manager.unplug()})
                    return
                try:
                    info = manager.mount(path)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"swapped": True, "cartridge": info})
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
                    if backend_url == "demo://offline":
                        resp = _offline_demo_completion(fwd, route, hits, model_name)
                    else:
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

_KV_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "kv_mount",
        "description": "Register and page a disk-backed modular .kvcart KV cartridge under the resident memory cap.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to the .kvcart file."}},
            "required": ["path"],
        },
    },
    {
        "name": "kv_swap",
        "description": "Atomically evict resident .kvcart state(s) and mount a replacement .kvcart shard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the replacement .kvcart file."},
                "old_id": {"type": "string", "description": "Optional old cartridge_id to unplug first."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "kv_unplug",
        "description": "Unregister and evict a .kvcart shard (or all shards if cartridge_id is omitted).",
        "inputSchema": {
            "type": "object",
            "properties": {"cartridge_id": {"type": "string", "description": "Optional shard ID to unplug."}},
        },
    },
    {
        "name": "kv_status",
        "description": "Return registered .kvcart catalog, resident LRU pages, hits/misses/evictions, and swap count.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _handle_mcp_request(
    manager: CartridgeManager,
    req: dict[str, Any],
    *,
    kv_manager: KVRuntimeManager | None = None,
) -> dict[str, Any] | None:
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
        tools = _MCP_TOOLS + (_KV_MCP_TOOLS if kv_manager is not None else [])
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}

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
            elif name in {"kv_mount", "kv_swap", "kv_unplug", "kv_status"}:
                if kv_manager is None:
                    raise RuntimeError("KV runtime manager is not enabled on this MCP server.")
                if name == "kv_mount":
                    meta = kv_manager.register_kv(str(args["path"]))
                    kv_manager.budget.fetch([meta["cartridge_id"]])
                    data = {"mounted": meta, "budget": kv_manager.budget.stats()}
                elif name == "kv_swap":
                    data = kv_manager.swap_kv(str(args["path"]), old_id=args.get("old_id"))
                elif name == "kv_unplug":
                    cid = args.get("cartridge_id")
                    data = kv_manager.unplug(str(cid)) if cid else kv_manager.unplug_all()
                else:
                    data = kv_manager.status()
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
    kv_manager: KVRuntimeManager | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Serve MCP JSON-RPC 2.0 cartridge & .kvcart tools over stdio."""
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
        resp = _handle_mcp_request(manager, req, kv_manager=kv_manager)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
