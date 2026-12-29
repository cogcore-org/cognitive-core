# Contributing to Cognitive Core

Thank you for contributing to **Cognitive Core**! We welcome bug fixes, documentation improvements, real-world cartridge cookbooks, and evaluation benchmarks.

## Development Setup

```bash
git clone https://github.com/cogcore-org/cognitive-core.git
cd cognitive-core

# Pure-Python core (.cartridge CLI, OpenAI proxy, MCP, cogcore diff — Python 3.10+)
pip install -e . pytest

# Optional: install PyTorch/Transformers extras for full KV/eval tests
pip install -e ".[kv]" matplotlib pytest
```

## Running Tests & Cookbooks

Run the core pure-Python verification tests (zero PyTorch required):

```bash
pytest -q tests/test_pure_python_core.py tests/test_cartridge_runtime.py tests/test_memory_fts.py tests/test_claim_verification.py
```

Or run the full CPU test suite (requires `.[kv]`):

```bash
pytest -q
```

Verify the end-to-end developer cookbooks (zero GPU required, also verified in CI):

```bash
python examples/scripts/policy_amendment_hotswap.py
python examples/scripts/multi_client_isolation_audit.py
python examples/scripts/claim_verification_audit.py
python examples/scripts/kv_cartridge_hotswap.py
python examples/scripts/ollama_faithfulness_diff.py --dry-run
```

## Pull Request Checklist

- Keep core runtime (`src/cogcore/runtime/`, `src/cogcore/cli.py`) stdlib-friendly with no unnecessary heavy dependencies.
- Never commit hardcoded absolute user paths, credentials, internal logs, or model weights.
- Include unit tests for any new runtime feature, ingestion format, or router rule.
- Ensure all README/docs relative links resolve cleanly and CI passes green.
