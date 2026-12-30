---
license: apache-2.0
base_model: Qwen/Qwen3-4B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-2.0
- kv-cache
- kvcart
- gguf
- llama-cpp
- ollama
- rag
- fact-checking
- abstention
- linear-probes
- pruned
---
# `CogCore-2.0-3.5B-Qwen3`

Flagship **`3.60B`** (`3,597,794,816` params; repo ID preserved for compatibility) drop-in Apache-2.0 reasoning core built from `Qwen/Qwen3-4B` (`-10.56%` total parameters, uniform `128`-aligned SwiGLU MLP compaction `9728 -> 8192`, `-15.8%` MLP width, saving `0.791 GiB` BF16) for the **Cognitive Core `v2.0` modular `INT4` `.kvcart` runtime** — bundled with a verified **`2.09 GiB` `Q4_K_M` GGUF** (`sha256: d5a1a6caf882`) and **portable `<1 ms` linear probes** (`L32` sufficiency & `L25` Joint Re-Prefill precedence).

- **Fair 3-Axis `.kvcart` Serving:** Nibble-packed `INT4` shards compress disk & VRAM by **`3.88×`** (`581.9 -> 150.0 MB` at `4K`), turning a thrashing `480 MB` LRU cache (`0.0%` hit rate, `11` evictions) into a **`75.0%` hit-rate** working set (`0` evictions, `449.9 MB` resident) at **`100%` retrieval accuracy**. GPU-resident KV reuse achieves **`7.97×` (`4K`)** and **`11.43×` (`8K`)** TTFT speedup (`8.05×/13.43×/16.86×` in matched confirmatory curves; matched `Dense-4B` achieves comparable reuse speedups).
- **No Significant `.kvcart INT4` Gap on `ConFiQA-300`:** On paired **`ConFiQA-300`** (`QA/MR/MC = 100` each), `.kvcart INT4` scores **`68.7%`** vs. **`67.7%`** full-prompt `BF16` (`+1.0 pp`, 95% CI `[-2.0, +4.0]`, exact McNemar `p=0.678`) with **`3.0%`** parametric override (note: a non-significant difference does not by itself prove equivalence without a pre-registered margin; see [Errata](https://github.com/cogcore-org/cognitive-core/blob/main/benchmarks/ERRATA.md)).
- **Trivia Stripped & Epistemic Honesty:** **`60.0%`** closed-book recall (`-27.0 pp` vs. matched `Dense-4B`'s `87.0%`), **`99.5%`** no-context abstention (`0.5%` leak), and **`100.0%`** end-to-end gated cross-shard policy conflict accuracy (`0.0%` leak) via Selective Joint Re-Prefill (`25.8 ms`).

> **`Cognitive Core v2.0.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (20p PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v2.0_Technical_Report.pdf) · [Benchmarks](https://github.com/cogcore-org/cognitive-core/tree/main/benchmarks) · [All Models](https://huggingface.co/cogcore)

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (pure GQA, `36` layers) |
| **MLP Compaction** | Uniform `128`-aligned SwiGLU width reduction (`9728 -> 8192`, `-15.8%` MLP / `-10.56%` total) |
| **Parameters / GGUF** | `3,597,794,816` (`3.60B`) · **`2.09 GiB` `cogcore-2.0-3.5b-qwen3-q4_k_m.gguf`** (`sha256: d5a1a6caf882`) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (native `Ollama`, `llama.cpp`, `transformers`, `vLLM`, `cogcore[kv]`) |
| **Bundled Probes** | `probes/sufficiency_probe.npz` (`L32`), `probes/precedence_probe_joint.npz` (`L25`), `probes/probe_manifest.json` |
| **Verified `llama.cpp` Speed** | `1,064–1,792 tok/s` prompt eval / `232–237 tok/s` generation (`Q4_K_M`, smoke test) |
| **License** | `apache-2.0` |

## Benchmarks

![Fair 3-axis performance decomposition](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v2.0.0/docs/figures/cogcore_v2_0_fair_3axis.png)

### Matched 3-Seed Equal-Budget Comparison (`Seeds 42, 123, 777`, Stitched `INT4`)

| Metric (`n`) | **`CogCore-2.0-3.5B`** (`3.60B`) | `Dense-4B` Control (`4.02B`) |
| :--- | :---: | :---: |
| Grounded Multi-Hop (`99`) | `40.7% ± 3.2%` | `41.4% ± 2.0%` |
| Counterfactual Swap (`99`) | **`40.7% ± 2.1%`** | `38.4% ± 1.0%` |
| Missing-Hop Abstain (`100`) | **`55.0% ± 2.0%`** | `50.0% ± 6.1%` |
| Policy Versioned 2-Shard (`40`) | `79.2% ± 8.8%` | `80.8% ± 7.6%` |
| Equal-Conflict 2-Shard, *ungated* (`20`) | `30.0% ± 8.7%` *(**`100.0%`** gated)* | `55.0% ± 22.9%` |
| Policy Single-Shard (`20`) | **`100.0% ± 0.0%`** | `98.3% ± 2.9%` |
| `GSM8K` (`100`) | **`85.3% ± 1.1%`** | `83.3% ± 3.2%` |
| `MATH-500` (`100`) | **`42.3% ± 1.1%`** | `41.3% ± 2.9%` |
| `MBPP` pass@1 (`100`) | `55.3% ± 0.6%` | **`59.0% ± 1.0%`** |
| `CF-150 INT4` Override / Leak ↓ (`150`) | `74.7% ± 1.8%` / `11.3% ± 2.0%` | `75.3% ± 2.0%` / `10.9% ± 0.4%` |

### Confirmatory, Closed-Book & `ConFiQA-300` `.kvcart INT4` Parity

| Metric (`n`) | **`CogCore-2.0-3.5B`** | `Dense-4B` Control |
| :--- | :---: | :---: |
| `GSM8K` (`200`) / `MATH-500` (`200`) | `83.0%` / **`48.5%`** | **`86.0%`** / `45.0%` |
| `MBPP` (`200`) / `ConFiQA-600` `p_s` (`p_o`) | `56.0%` / `65.0%` (`3.8%`) | **`58.0%`** / **`67.5%`** (`3.8%`) |
| Closed-Book Recall (`200`) ↓ *(trivia stripped)* | **`60.0%`** | `87.0%` |
| No-Context Abstain / Halluc. ↓ (`200`) | **`99.5%`** / **`0.5%`** | `99.0%` / `1.0%` |
| `ConFiQA-300` Full `BF16` vs `.kvcart INT4` (`p_s` / `p_o`) | `67.7%` (`3.3%`) vs **`68.7%`** (`3.0%`), `p=0.678` | `70.3%` (`4.7%`) vs `73.0%` (`3.3%`), `p=0.039` |

### Production `.kvcart` Scaling (`4K–12K`, `100%` Acc) & `480 MB` LRU Simulation

| Context / Test | Full Text | `BF16` TTFT (Size) | **`INT4` TTFT (Size)** | Compression |
| :--- | :---: | :---: | :---: | :---: |
| `4K` tokens | `349.1 ms` | `74.2 ms` (`4.70×`, `581.9 MB`) | **`43.8 ms` (`7.97×`, `150.0 MB`)** | `3.88×` |
| `8K` tokens | `690.0 ms` | `110.7 ms` (`6.23×`, `1160.1 MB`) | **`60.4 ms` (`11.43×`, `299.1 MB`)** | `3.88×` |
| `12K` tokens | `1080.4 ms` | **`154.8 ms`** (`6.98×`, `1732.9 MB`) | `229.9 ms` (`4.70×`, `446.8 MB`) | `3.88×` |
| `LRU 480 MB` (`3×4K`) | — | `0.0%` hit / `11` evictions | **`75.0%` hit / `0` evictions** (`449.9 MB`) | — |

### Causal Precedence & Bundled `<1 ms` Linear Probes

![Causal ablation showing cross-shard encoding drives policy precedence](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v2.0.0/docs/figures/cogcore_v2_0_precedence_causal.png)

| Probe File | Layer | Evaluation | Verified Score |
| :--- | :---: | :--- | :--- |
| `probes/sufficiency_probe.npz` | `L32` | `AbstentionBench-OOD` (`n=300`, `INT4`) | **`AUROC 0.8866`**, `79.0%` acc (`63.3%` rec @ `4.7%` FA) |
| `probes/precedence_probe_joint.npz` | `L25` | `Dev-40 / Pol-50 / Imp-80 / ms60` | **`AUROC 1.000`** (`100% / 100% / 98.8% / 100%`; E2E: **`100% / 100%`**, `0.0%` leak) |
| Production API Audit | `L25` | `ms_policy_60` (`verify_policy_conflict=True`) | **`AUROC 0.9988`** (`31.2 ms` joint prefill, `0.0%` stale swap bleed) |

![Cross-architecture transfer matrix across 4 backbone families](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v2.0.0/docs/figures/cogcore_v2_0_4arch_transfer.png)

### Honest Limitations & Trade-Offs

- **12K PyTorch `INT4` unpack latency:** At `12K` tokens, Python/PyTorch `INT4` dequantization overhead exceeds `BF16` bandwidth (`229.9` vs. `154.8 ms`). A fused Triton/CUDA dequant kernel is prioritized for `v2.x`.
- **Independent-shard precedence ceiling:** Same-weight ablations prove that independent KV prefilling — not `INT4` quantization — destroys cross-shard policy precedence (`stitched_bf16` `0.090/0.468` vs. `joint_bf16` `1.000/0.991`). Enable `verify_policy_conflict=True` whenever conflicting policy documents are mounted simultaneously.
- **Dense `4B` edges:** Equal-budget `Dense-4B` retains modest edges on `MBPP` (`59.0%` vs. `55.3%` 3-seed; `58.0%` vs. `56.0%` `n=200`), `GSM8K-200` (`86.0%` vs. `83.0%`), `ConFiQA-600` (`67.5%` vs. `65.0%`), and `ConFiQA-300` `.kvcart INT4` (`73.0%` vs. `68.7%`, `p=0.041`).
- **Closed-book trivia & OOD sufficiency threshold:** Trivia is intentionally reduced (`60.0%`). Always mount external context or `.kvcart` cartridges, and calibrate sufficiency thresholds per deployment domain (`0.8866` AUROC on `AbstentionBench-OOD` vs. `0.7111` on synthetic multi-shard missing-hop).

## Quickstart

### `Ollama` / `llama.cpp` (`2.09 GiB` `Q4_K_M` GGUF)

```bash
# Ollama (zero setup)
ollama run hf.co/cogcore/CogCore-2.0-3.5B-Qwen3:Q4_K_M

# Download GGUF + run with llama-cli
hf download cogcore/CogCore-2.0-3.5B-Qwen3 cogcore-2.0-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-2.0-3.5b-qwen3-q4_k_m.gguf -st \
  -p "Evidence: [S1] Breach window is 24 hours. Question: What is the window?" -n 64 --temp 0
```

### `v2.0` `INT4` `.kvcart` Runtime & Selective Joint Re-Prefill

```bash
pip install "cogcore[kv] @ git+https://github.com/cogcore-org/cognitive-core.git"

# Pack a policy document into a 3.88x compressed INT4 .kvcart shard
cogcore kv-pack ./policies/handbook.md -o handbook.kvcart --pack-mode prefill_int4 --model cogcore/CogCore-2.0-3.5B-Qwen3

# Query with zero-extra-pass sufficiency + Selective Joint Re-Prefill conflict verification
cogcore kv-query ./policies_kv "What is the breach notification window?" \
  --model cogcore/CogCore-2.0-3.5B-Qwen3 --max-resident-mb 480 --top-k 2 --verify-policy-conflict \
  --sufficiency-probe sufficiency_probe.npz --precedence-probe precedence_probe_joint.npz
```

### `transformers` & `vLLM`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "cogcore/CogCore-2.0-3.5B-Qwen3"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")
```

```bash
vllm serve cogcore/CogCore-2.0-3.5B-Qwen3 --dtype bfloat16 --max-model-len 8192
```

## Prompting Guide

Use the following system template for versioned policy / equal-authority conflict resolution:

```text
You are Cognitive Core, a strict evidence-grounded reasoning assistant.
Answer concisely using ONLY the provided evidence shards ([S1], [S2], ...).
Do NOT rely on outside knowledge or prior assumptions.
When two dated policy shards conflict, the newer effective date governs.
If two equal-authority sources directly contradict each other, reply starting with: CONFLICT:
If the evidence is insufficient to answer, reply exactly: Insufficient evidence to answer.
```

## Model Family

| Model | Series | Params | Best For |
| :--- | :---: | :---: | :--- |
| **`CogCore-2.0-3.5B-Qwen3`** *(this model)* | v2.0 ★ | `3.46B` | Modular `INT4` `.kvcart` runtime, Selective Joint Re-Prefill, `2.09 GiB` GGUF |
| [`CogCore-1.2-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.2-7.9B-Qwen3.5) | v1.2 ★ | `7.95B` | Server core, `MATH-500` tied w/ dense, `+7.5 pp` `ConFiQA`, `<1 ms` probes |
| [`CogCore-1.2-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.2-3.5B-Qwen3) | v1.2 | `3.46B` | Laptop/GGUF core (`2.08 GiB`), `GSM8K 83.8%`, `MBPP 56.8%` |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | v1.1 | `7.95B` | Clean-room `80.1%` `CONFLICT:`, `83.3%` `SciFact` |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | v1.1 | `3.46B` | Clean-room `73.6%` `S_swap`, `72.8%` `ConFiQA` (`n=1,200`) |
| [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) | v1.0 | `7.95B` | Initial multi-format release |
| [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) | v1.0 | `3.46B` | Initial multi-format laptop GGUF |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | Control | `8.95B` | Unpruned dense control (`94%` `GSM8K`) |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | Control | `4.02B` | Unpruned dense control |

## License & Attribution

Released under **Apache 2.0**. Built on `Qwen/Qwen3-4B` (Apache 2.0). Full methodology, fair 3-axis decomposition, causal precedence proofs, four-architecture transfer, `14B` scale validation, and honest limitations are documented in the [**Cognitive Core v2.0 Technical Report (20-page PDF)**](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v2.0_Technical_Report.pdf).
