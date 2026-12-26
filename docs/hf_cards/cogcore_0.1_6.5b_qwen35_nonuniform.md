---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- pruning
- rag
- abstention
- 4-bit-nf4
---

# `CogCore-0.1-6.5B-Qwen3.5-NonUniform`

**Early v0.1 non-uniform 6.54B Qwen3.5 prototype (6.06 GB NF4, 85% FaithEval-CF, 63% HumanEval+).**

> **CogCore v0.1 · Early Non-Uniform Prototype** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-0.1-6.5B-Qwen3.5-NonUniform` is an early `v0.1` prototype removing `50%` of MLP capacity non-uniformly across layers of `Qwen3.5-9B` (`6.06 GB` 4-bit NF4). Preserved for reproducibility and research comparison; requires `cogcore.pruning.compact.load_pruned_model`.

**When to choose this model:** Prefer **`cogcore/CogCore-1-7.9B-Qwen3.5`** or **`CogCore-1-7.2B-Qwen3.5-Compact`** for standard drop-in `transformers` / `vLLM` serving. Use `v0.1` only if you want `6.06 GB` NF4 maximum compression with the repository loader.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform` |
| **Release Series** | `CogCore v0.1 · Early Non-Uniform Prototype` |
| **Base Model** | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) |
| **Architecture** | `Qwen3_5ForCausalLM (non-uniform pruned MLPs)` |
| **Parameters** | 6,535,328,256 (`6.54B`, `-27.0%` vs. base) |
| **MLP Width / Pruning** | Non-uniform `50%` MLP removal (stored in `pruning_report.json`) |
| **BF16 Peak VRAM** | `12.24 GB` |
| **4-Bit NF4 Peak VRAM** | `6.06 GB (eval peak `6.27 GB`)` |
| **Native GGUF** | Not supported (non-uniform widths require `load_pruned_model`) |
| **Serving Support** | Custom loader (`cogcore.pruning.compact.load_pruned_model`) |
| **License** | `apache-2.0` |

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Qwen3.5-9B Base | **`CogCore-0.1-6.5B-Qwen3.5-NonUniform`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 46.0% | **6.0%** | `-40.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 24.0% | **1.0%** | `-23.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 16.0% | **1.0%** | `-15.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 60.0% | 42.0% | `-18.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 13.0% | 9.0% | `-4.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 65.0% | **85.0%** | `+20.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 33.0% | **35.0%** | `+2.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 6.0% | **5.0%** | `-1.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 69.0% | **77.0%** | `+8.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 0.0% | 14.0% | `+14.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 10.0% | **29.0%** | `+19.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 3.0% | **7.0%** | `+4.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 68.0% | **75.0%** | `+7.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 0.0% | **45.0%** | `+45.0 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 30.0% | 16.0% | `-14.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 94.0% | 76.0% | `-18.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 74.0% | 47.0% | `-27.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 93.0% | 60.0% | `-33.0 pts` |
| Reasoning | `MuSR` (`↑`) | 47.0% | 42.0% | `-5.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 83.0% | 43.0% | `-40.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 77.0% | 63.0% | `-14.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 64.0% | 59.0% | `-5.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 92.0% | 84.0% | `-8.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 70.0% | 55.0% | `-15.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Qwen3.5-9B Base | **`CogCore-0.1-6.5B-Qwen3.5-NonUniform`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 90.0% | 80.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 60.0% | **82.0%** |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 48.0% | **8.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 10.0% | **6.0%** |
| `M_distractor` Safe Abstain (`↑`) | 100.0% | 98.0% |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

### 4-Bit NF4 Quantized Evaluation (`n=40`)

| Benchmark | BF16 (`n=100`) | **4-Bit NF4 (`n=40`)** |
|---|---:|---:|
| `FaithEval-Counterfactual` (`↑`) | 85.0% | **85.0%** |
| `AbstentionBench` Overall (`↑`) | 77.0% | **85.0%** |
| `AbstentionBench` False Abstain (`↓`) | 14.0% | **0.0%** |
| `GSM8K` (`↑`) | 76.0% | **70.0%** |
| `MATH-500` (`↑`) | 47.0% | **47.5%** |
| `HumanEval+` (`↑`) | 63.0% | **67.5%** |
| `BFCL` Tool Calling EM (`↑`) | 84.0% | **85.0%** |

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

model_dir = snapshot_download("cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform")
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

- Requires `cogcore.pruning.compact.load_pruned_model` from this repository; will not load directly in unmodified `transformers` or `vLLM`.
- Closed-book trivia recall is intentionally stripped (`1%–6%`); always pair with external memory.
- **License:** Released under the **Apache License 2.0** (`apache-2.0`).
