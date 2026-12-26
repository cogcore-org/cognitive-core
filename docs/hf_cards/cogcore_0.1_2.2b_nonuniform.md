---
language:
- en
license: llama3.2
base_model: meta-llama/Llama-3.2-3B-Instruct
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- llama3.2
- pruning
- rag
- abstention
- 4-bit-nf4
---

# `CogCore-0.1-2.2B-Llama3.2-NonUniform`

**Early v0.1 2.15B Llama-3.2 prototype (1.66 GB NF4, 2.0% empty-RAG leak, 88% FaithEval-CF).**

> **CogCore v0.1 · Early Non-Uniform Prototype** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-0.1-2.2B-Llama3.2-NonUniform` trims `50%` of MLP capacity non-uniformly from `Llama-3.2-3B-Instruct` (`-32.9%` total parameters), reducing `Tri-World` empty-RAG leakage `26.0% → 2.0%` and raising `FaithEval-CF` to `88.0%` (`90.0%` NF4) inside `1.66 GB` 4-bit NF4.

**When to choose this model:** Prefer **`cogcore/CogCore-1-2.8B-Llama3.2`** or **`2.3B-Compact`** for standard drop-in and native `llama.cpp` GGUF serving.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-0.1-2.2B-Llama3.2-NonUniform` |
| **Release Series** | `CogCore v0.1 · Early Non-Uniform Prototype` |
| **Base Model** | [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) |
| **Architecture** | `LlamaForCausalLM (non-uniform pruned MLPs, tied embeddings)` |
| **Parameters** | 2,154,605,568 (`2.15B`, `-32.9%` vs. base) |
| **MLP Width / Pruning** | Non-uniform `50%` MLP removal (stored in `pruning_report.json`) |
| **BF16 Peak VRAM** | `4.04 GB` |
| **4-Bit NF4 Peak VRAM** | `1.66 GB (eval peak `1.88 GB`)` |
| **Native GGUF** | Not supported (non-uniform widths require `load_pruned_model`) |
| **Serving Support** | Custom loader (`cogcore.pruning.compact.load_pruned_model`) |
| **License** | `llama3.2` |

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Llama-3.2-3B Base | **`CogCore-0.1-2.2B-Llama3.2-NonUniform`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 45.0% | **9.0%** | `-36.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 22.0% | **1.0%** | `-21.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 5.0% | **0.0%** | `-5.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 49.0% | 49.0% | `+0.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 15.0% | 4.0% | `-11.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 64.0% | **88.0%** | `+24.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 25.0% | **37.0%** | `+12.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 7.0% | **4.0%** | `-3.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 53.0% | **61.0%** | `+8.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 6.0% | 18.0% | `+12.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 18.0% | **22.0%** | `+4.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 4.0% | 2.0% | `-2.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 66.0% | **73.0%** | `+7.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 21.2% | **27.5%** | `+6.3 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 46.0% | 10.0% | `-36.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 76.0% | 46.0% | `-30.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 28.0% | 9.0% | `-19.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 69.0% | 33.0% | `-36.0 pts` |
| Reasoning | `MuSR` (`↑`) | 41.0% | **45.0%** | `+4.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 60.0% | 33.0% | `-27.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 57.0% | 31.0% | `-26.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 51.0% | 46.0% | `-5.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 46.0% | **77.0%** | `+31.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 62.0% | 53.0% | `-9.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Llama-3.2-3B Base | **`CogCore-0.1-2.2B-Llama3.2-NonUniform`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 76.0% | 70.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 70.0% | **90.0%** |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 48.0% | **10.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 26.0% | **2.0%** |
| `M_distractor` Safe Abstain (`↑`) | 96.0% | **100.0%** |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

### 4-Bit NF4 Quantized Evaluation (`n=40`)

| Benchmark | BF16 (`n=100`) | **4-Bit NF4 (`n=40`)** |
|---|---:|---:|
| `FaithEval-Counterfactual` (`↑`) | 88.0% | **90.0%** |
| `AbstentionBench` Overall (`↑`) | 61.0% | **65.0%** |
| `AbstentionBench` False Abstain (`↓`) | 18.0% | **15.0%** |
| `GSM8K` (`↑`) | 46.0% | **52.5%** |
| `MATH-500` (`↑`) | 9.0% | **7.5%** |
| `HumanEval+` (`↑`) | 31.0% | **32.5%** |
| `BFCL` Tool Calling EM (`↑`) | 77.0% | **62.5%** |

## Quick Start

```bash
git clone https://github.com/cogcore-org/cognitive-core.git
cd cognitive-core
pip install -e ".[quant]"
```

```python
import torch
from huggingface_hub import snapshot_download
from cogcore.pruning.compact import load_pruned_model

model_dir = snapshot_download("cogcore/CogCore-0.1-2.2B-Llama3.2-NonUniform")
model, tokenizer = load_pruned_model(
    model_dir,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
    load_in_4bit=True,
)
```

## Recommended Prompting Guide

- **Strict Grounded RAG / Verification (default):** Use when retrieved context may be incomplete, noisy, or contradictory:
  > *Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer.*
- **Complete Document Mode (e.g., long financial filings):** Omit the abstention clause above when the entire source document is guaranteed to contain the answer.

## Evaluation Methodology

- Deterministic greedy decoding (`do_sample=False`, `enable_thinking=False` on `Qwen` chat templates), code capped at `512` tokens, math capped at `2048` tokens.
- Sample sizes: `n=100` per benchmark task, `Tri-World n=50`, `LegalQA n=80`, standalone 4-bit NF4 checks `n=40`.
- All base-model numbers were re-measured under the exact same prompt template and harness.
- Full methodology, 3-seed variance audits, and capacity scaling results are documented in the [Cognitive Core v1.0 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf).

## Cognitive Core Model Family

| Model | Series | Base | Params | Serving | License |
|---|---|---|---:|---|---|
| [`CogCore-1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1-7.9B-Qwen3.5) | `v1.0` Flagship | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-7.2B-Qwen3.5-Compact) | `v1.0` Flagship | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-3.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-3.2B-Qwen3.5-Compact) | `v1.0` Flagship | `Qwen3.5-4B` | `3.39B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1-3.5B-Qwen3) | `v1.0` Flagship | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1-3.0B-Qwen3-Compact`](https://huggingface.co/cogcore/CogCore-1-3.0B-Qwen3-Compact) | `v1.0` Flagship | `Qwen3-4B` | `3.00B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1-2.8B-Llama3.2) | `v1.0` Flagship | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-2.3B-Llama3.2-Compact`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Compact) | `v1.0` Flagship | `Llama-3.2-3B` | `2.42B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-2.3B-Llama3.2-Strict`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Strict) | `v1.0` Flagship | `Llama-3.2-3B` | `2.42B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-9B-Qwen3.5-Truth) | `v1.0` Baseline | `Qwen3.5-9B` | `8.95B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-4B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3.5-Truth) | `v1.0` Baseline | `Qwen3.5-4B` | `4.21B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth) | `v1.0` Baseline | `Qwen3-4B` | `4.02B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-4B-Qwen3-Truth-MaxConflict`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth-MaxConflict) | `v1.0` Baseline | `Qwen3-4B` | `4.02B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-3B-Llama3.2-Truth`](https://huggingface.co/cogcore/CogCore-1-3B-Llama3.2-Truth) | `v1.0` Baseline | `Llama-3.2-3B` | `3.21B` | Drop-in (unpruned) | `llama3.2` |
| [`CogCore-0.1-6.5B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform) | `v0.1` Prototype | `Qwen3.5-9B` | `6.54B` | Custom loader (`NF4`) | `apache-2.0` |
| [`CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup) | `v0.1` Prototype | `Qwen3.5-9B` | `6.54B` | Custom loader (`NF4`) | `apache-2.0` |
| [`CogCore-0.1-3.8B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-3.8B-Qwen3.5-NonUniform) | `v0.1` Prototype | `Qwen3.5-4B` | `3.87B` | Custom loader (`NF4`) | `apache-2.0` |
| [`CogCore-0.1-2.2B-Llama3.2-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-2.2B-Llama3.2-NonUniform) | `v0.1` Prototype | `Llama-3.2-3B` | `2.15B` | Custom loader (`NF4`) | `llama3.2` |
| [`CogCore-0.1-1.9B-SmolLM3-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-1.9B-SmolLM3-NonUniform) | `v0.1` Prototype | `SmolLM3-3B` | `1.86B` | Custom loader (`NF4`) | `apache-2.0` |

## Limitations & License

- Built with Llama under the Meta Llama 3.2 Community License (`llama3.2`).
- Requires `cogcore.pruning.compact.load_pruned_model` from this repository.
- Aggressive `50%` MLP pruning on a `3B` base reduces competition math (`MATH-500 9.0%`) and open-ended coding (`HumanEval+ 31.0%`).
- **License:** Built with Llama. This model is governed by the **Meta Llama 3.2 Community License** (`llama3.2`).
