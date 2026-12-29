# Connecting Cognitive Core Cartridges over MCP

`cogcore mcp` is a zero-dependency **Model Context Protocol (MCP)** stdio server that gives **Claude Desktop**, **Cursor**, and any MCP client atomic, zero-bleed hot-swapping across isolated local `.cartridge` knowledge stores.

## Exposed MCP Tools

| Tool | Parameters | Purpose |
| :--- | :--- | :--- |
| `mount_cartridge` | `path: string` | Atomically unplugs any active cartridge and mounts a new `.cartridge` file |
| `unplug_cartridge` | *(none)* | Unmounts the active cartridge so the client returns to bookless mode (zero stale context) |
| `cartridge_status` | *(none)* | Returns active cartridge metadata, chunk count, and cumulative swap count |
| `query_cartridge` | `query: string`, `top_k: int = 4` | Searches the active cartridge and returns ranked passages with scores & citations |

### Optional Research Preview Tools (`.kvcart`)

When started with `cogcore mcp --kv-cartridge policy.kvcart` (requires `pip install "cogcore[kv]"`), four additional modular KV tools are exposed (kept hidden from `tools/list` in default `.cartridge` mode):

| Tool | Parameters | Purpose |
| :--- | :--- | :--- |
| `kv_mount` | `path: string` | Registers and mounts a `.kvcart` disk-paged KV cartridge under the resident RAM cap |
| `kv_swap` | `path: string` | Atomically evicts the previous `.kvcart` shard and mounts an updated version |
| `kv_unplug` | *(none)* | Unmounts active `.kvcart` shards from resident memory |
| `kv_status` | *(none)* | Reports active `.kvcart` metadata, resident MB, and eviction count |

## Step 1 — Pack Your Confidential Documents Locally

```bash
cogcore pack examples/use_cases/multi_client_legal/client_apex_msa.md \
  -o apex_msa.cartridge --name "Client Apex MSA"

cogcore pack examples/use_cases/multi_client_legal/client_northstar_msa.md \
  -o northstar_msa.cartridge --name "Client Northstar MSA"
```

`cogcore pack` supports `.pdf`, `.md`, `.txt`, `.html`, `.json`, `.jsonl`, `.csv`, and full codebases (`.py`, `.ts`, `.js`, `.go`, `.rs`, `.yaml`, `.sql`, etc.) while skipping `.git`, `node_modules`, and `__pycache__`.

## Step 2 — Configure Your MCP Client

- **Claude Desktop:** merge [`claude_desktop_config.json`](claude_desktop_config.json) into:
  - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
  - Linux: `~/.config/Claude/claude_desktop_config.json`
  - Windows: `%APPDATA%\Claude\claude_desktop_config.json`
- **Cursor:** copy [`cursor_mcp.json`](cursor_mcp.json) to `.cursor/mcp.json` in your project root.

*(Optional: append `"--cartridge", "/path/to/apex_msa.cartridge"` inside `"args"` to pre-mount a cartridge on startup.)*

## Step 3 — Example Multi-Client Hot-Swap Session

1. *"Mount `apex_msa.cartridge` and tell me the limitation of liability cap."* → **`$500,000`** (`Net 30`, `State of Delaware`)
2. *"Now swap to `northstar_msa.cartridge` and check the liability cap again."* → **`$2,000,000`** (`Net 60`, `England and Wales`, **zero Apex bleed**)
3. *"Unplug the cartridge."* → returns to bookless mode (`mounted: false`)

## Troubleshooting

- **`cogcore: command not found` in desktop client:** Replace `"command": "cogcore"` with the full path from `which cogcore` (GUI apps often don't inherit shell virtualenv `PATH`).
- **Verify stdio server directly:**
  ```bash
  printf '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n' | cogcore mcp
  ```
