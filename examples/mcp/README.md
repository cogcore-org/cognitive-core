# Connecting Cognitive Core Cartridges over MCP

The `cogcore mcp` stdio server exposes four zero-bleed tools to **Claude Desktop**, **Cursor**, and any MCP-compatible client:
- `mount_cartridge(path)` — atomically unplugs the previous cartridge and mounts a `.cartridge` file
- `unplug_cartridge()` — drops back to bookless mode (zero stale context)
- `cartridge_status()` — reports active cartridge metadata and swap count
- `query_cartridge(query, top_k=4)` — returns grounded passages with scores and citations

### 1. Pack your docs, PDFs, or codebase
```bash
cogcore pack ./my_docs -o my_docs.cartridge --name "Project Docs"
```

### 2. Copy config
- **Claude Desktop:** paste `claude_desktop_config.json` into your `claude_desktop_config.json`.
- **Cursor:** paste `cursor_mcp.json` into `.cursor/mcp.json`.

Optionally pass `"--cartridge", "/path/to/my_docs.cartridge"` inside `"args"` to pre-mount a cartridge at startup.
