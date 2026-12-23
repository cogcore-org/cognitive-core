# Contributing to Cognitive Core

Thank you for contributing to **Cognitive Core**! We welcome bug fixes, documentation improvements, real-world cartridge cookbooks, and evaluation benchmarks.

## Development Setup

```bash
git clone https://github.com/cogcore-org/cognitive-core.git
cd cognitive-core
pip install -e ".[quant,eval]" pytest
```

## Running Tests & Cookbooks

Run the self-contained CPU test suite matching GitHub Actions CI:

```bash
pytest -q \
  tests/test_cartridge_runtime.py \
  tests/test_cas_cartridges.py \
  tests/test_cogcore_1_1_multihop.py \
  tests/test_cogcore_1_1_trainer_smoke.py \
  tests/test_memory_fts.py \
  tests/test_checkpoint_resume.py \
  tests/test_wp3_rlvr.py \
  tests/test_pruning_compact.py \
  tests/test_slot22_kv_cartridges.py \
  tests/test_slot23_cartridges_pp.py \
  tests/test_slot24_router_and_scaling.py
```

Verify the end-to-end developer cookbooks (zero GPU required):

```bash
python examples/scripts/policy_amendment_hotswap.py
python examples/scripts/multi_client_isolation_audit.py
```

## Pull Request Checklist

- Keep core runtime (`src/cogcore/runtime/`, `src/cogcore/cli.py`) stdlib-friendly with no unnecessary heavy dependencies.
- Never commit hardcoded absolute user paths, credentials, internal logs, or model weights.
- Include unit tests for any new runtime feature, ingestion format, or router rule.
- Ensure all README/docs relative links resolve cleanly and CI passes green.
