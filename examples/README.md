# Cognitive Core Cookbooks & Examples

Practical, end-to-end recipes for **local RAG, MCP agents, versioned policy docs, and confidential multi-client workflows** — all running 100% locally with zero telemetry.

## Cookbook Matrix

| Recipe | Real-World Use Case | Stack | Hardware | Time |
| :--- | :--- | :--- | :--- | :---: |
| [**Versioned Policy Hot-Swap**](scripts/policy_amendment_hotswap.py) | Verify `2025.1` → `2026.2` amended InfoSec rules with **0% stale bleed** + missing-clause abstention | `cogcore` CLI / Proxy | CPU demo or Ollama / vLLM | `<1 min` |
| [**Modular `.kvcart` Hot-Swap**](scripts/kv_cartridge_hotswap.py) | Pack, disk-page, route, abstain, and atomically swap `2025.1` → `2026.2` `.kvcart` KV shards under `96 MB` RAM cap | `cogcore` `kv-*` / MCP | CPU demo or CUDA HF model | `<1 min` |
| [**Multi-Client Legal Isolation**](scripts/multi_client_isolation_audit.py) | Audit `Client Apex` ↔ `Client Northstar` MSAs for **0% cross-client bleed** | `cogcore` CLI / Proxy | CPU demo or Ollama / vLLM | `<1 min` |
| [**Claim Verification & FAE**](scripts/claim_verification_audit.py) | 3-way `SUPPORTED` / `REFUTED` / `NOT ENOUGH INFO` check + evidence-ablation flip test | `cogcore` CLI / Proxy | CPU demo or Ollama / vLLM | `<1 min` |
| [**Interactive Web Playground**](../src/cogcore/cli.py) | One-click browser UI for hot-swapping policy or legal cartridges | `cogcore demo` | CPU demo or Ollama / vLLM | `30 sec` |
| [**Ollama Local Setup**](ollama/README.md) | Run `2.0 GiB` / `1.7 GiB` Q4_K_M GGUFs locally with OpenAI SDK + `curl` | Ollama + `cogcore serve` | Laptop CPU / 4 GB GPU | `2 min` |
| [**Claude Desktop & Cursor MCP**](mcp/README.md) | Attach swappable `.cartridge` knowledge stores to desktop AI agents | `cogcore mcp` (stdio) | Any laptop | `2 min` |

## 60-Second Quickstart (No GPU Required)

```bash
pip install -e .

# 1. Run the 2025 -> 2026 Security Policy Amendment audit (9/9 checks)
python examples/scripts/policy_amendment_hotswap.py

# 2. Run the Multi-Client Legal MSA zero-bleed isolation audit (8/8 checks)
python examples/scripts/multi_client_isolation_audit.py

# 3. Launch the interactive browser playground (default: Versioned Policy)
cogcore demo
# or switch to the Multi-Client Legal scenario:
cogcore demo --scenario legal
```

## Swap in a Real Local Model (Ollama / `llama-server` / `vLLM`)

Pass `--backend` to point any cookbook script or the web playground at a live local model:

```bash
# Start Ollama (see examples/ollama/README.md)
ollama run hf.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal:Q4_K_M

# Re-run the exact same compliance audit against the live GGUF
python examples/scripts/policy_amendment_hotswap.py \
  --backend http://127.0.0.1:11434/v1 \
  --model hf.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal:Q4_K_M
```

## Directory Layout

```text
examples/
├── README.md                                  # This cookbook hub
├── use_cases/
│   ├── versioned_policy/                      # Realistic 2025.1 vs. 2026.2 InfoSec policies
│   └── multi_client_legal/                    # Contrasting Apex vs. Northstar MSAs
├── scripts/
│   ├── policy_amendment_hotswap.py            # Automated versioned-policy hot-swap audit
│   ├── kv_cartridge_hotswap.py                # Automated .kvcart disk-paged hot-swap audit
│   ├── claim_verification_audit.py            # Automated 3-way claim verification & FAE audit
│   └── multi_client_isolation_audit.py        # Automated multi-client zero-bleed audit
├── ollama/                                    # Modelfiles + end-to-end Ollama guide
└── mcp/                                       # Claude Desktop & Cursor MCP configs + guide
```

> **Note:** All sample documents in `examples/use_cases/` are fictional templates created solely for testing hot-swap faithfulness and tenant isolation. Do not rely on them as legal or security advice.
