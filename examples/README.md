# Cognitive Core Cookbooks & Examples

Practical, end-to-end recipes for **local RAG, MCP agents, versioned policy docs, and confidential multi-client workflows** — all running 100% locally with zero telemetry.

> **Project Website:** [cogcore-org.github.io](https://cogcore-org.github.io)

## Cookbook Matrix

| Recipe | Real-World Use Case | Stack | Hardware | Time |
| :--- | :--- | :--- | :--- | :---: |
| [**Versioned Policy Hot-Swap**](scripts/policy_amendment_hotswap.py) | Verify `2025.1` → `2026.2` amended InfoSec rules with **0% stale bleed** + missing-clause abstention | `cogcore` CLI / Proxy | CPU demo or Ollama / vLLM | `<1 min` |
| [**Modular `.kvcart` Hot-Swap**](scripts/kv_cartridge_hotswap.py) | Pack, disk-page, route, abstain, and atomically swap `2025.1` → `2026.2` `.kvcart` KV shards under `96 MB` RAM cap | `cogcore` `kv-*` / MCP | CPU demo or CUDA HF model | `<1 min` |
| [**Multi-Client Legal Isolation**](scripts/multi_client_isolation_audit.py) | Audit `Client Apex` ↔ `Client Northstar` MSAs for **0% cross-client bleed** | `cogcore` CLI / Proxy | CPU demo or Ollama / vLLM | `<1 min` |
| [**Claim Verification & FAE**](scripts/claim_verification_audit.py) | 3-way `SUPPORTED` / `REFUTED` / `NOT ENOUGH INFO` check + evidence-ablation flip test (`demo://offline` = routing/plumbing smoke test) | `cogcore` CLI / Proxy | CPU smoke test or Ollama / vLLM | `<1 min` |
| [**Live Ollama Faithfulness Diff**](scripts/ollama_faithfulness_diff.py) | Side-by-side strict-RAG + FAE comparison (`qwen3:4b` vs. `CogCore-1.1-3.5B-Qwen3`) via `cogcore diff` (disables/strips `<think>` traces fairly) | Pure Python + Ollama | Laptop CPU / 4 GB GPU | `1 min` |
| [**Interactive Web Playground**](../src/cogcore/cli.py) | One-click browser UI for hot-swapping policy or legal cartridges | `cogcore demo` | CPU demo or Ollama / vLLM | `30 sec` |
| [**Ollama Local Setup**](ollama/README.md) | Run the `2.01 GiB` `Q4_K_M` GGUF locally with OpenAI SDK + `curl` | Ollama + `cogcore serve` | Laptop CPU / 4 GB GPU | `2 min` |
| [**Claude Desktop & Cursor MCP**](mcp/README.md) | Attach swappable `.cartridge` knowledge stores to desktop AI agents | `cogcore mcp` (stdio) | Any laptop | `2 min` |

## 60-Second Quickstart (No GPU Required)

```bash
pip install -e .

python examples/scripts/policy_amendment_hotswap.py
python examples/scripts/multi_client_isolation_audit.py
cogcore diff --dry-run
cogcore demo
```

> **Transparency note on `demo://offline`:** Scripts running in default `demo://offline` mode are **routing & plumbing smoke tests** using deterministic heuristics — no LLM runs in that mode. Always pass `--backend http://127.0.0.1:11434/v1` (Ollama) or `vLLM` to measure actual model behavior.

## Swap in a Real Local Model (Ollama / `llama-server` / `vLLM`)

```bash
ollama pull qwen3:4b
ollama pull hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M
cogcore diff

python examples/scripts/claim_verification_audit.py \
  --backend http://127.0.0.1:11434/v1 \
  --model hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M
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
│   ├── claim_verification_audit.py            # 3-way claim verification & FAE smoke/live audit
│   ├── ollama_faithfulness_diff.py            # Side-by-side strict-RAG Base vs. CogCore diff
│   └── multi_client_isolation_audit.py        # Automated multi-client zero-bleed audit
├── ollama/                                    # Modelfile + end-to-end Ollama guide
└── mcp/                                       # Claude Desktop & Cursor MCP configs + guide
```
