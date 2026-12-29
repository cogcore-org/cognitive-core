# Security Policy

## Local-First Design

- The `cogcore` CLI, `.cartridge` packer, OpenAI-compatible hot-swap proxy (`cogcore serve`), interactive playground (`cogcore demo`), and MCP server (`cogcore mcp`) run **100% locally** with **zero telemetry** and no outbound network calls unless you explicitly configure a remote `--backend` URL.
- **Note on `cogcore serve` / `cogcore demo`:** By default these bind strictly to `127.0.0.1` (localhost). Do not expose them directly to the public internet without adding authentication and TLS.
- **Cartridge isolation:** Always pass trusted `.cartridge` SQLite files created from your own documents.

## Reporting a Vulnerability

Please report security issues privately via **GitHub Security Advisories** on [`cogcore-org/cognitive-core`](https://github.com/cogcore-org/cognitive-core/security/advisories) rather than opening a public issue. Include reproduction steps, affected version/commit, and potential impact.

## Model Scope & Limitations

Cognitive Core models are engineered for context-grounded faithfulness and clean abstention, but like all language models they are **not** certified legal, medical, or financial decision systems. Always retain human review in regulated workflows.
