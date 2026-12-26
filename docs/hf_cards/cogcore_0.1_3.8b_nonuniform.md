---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- pruning
- rag
- abstention
- 4-bit-nf4
---

# `CogCore-0.1-3.8B-Qwen3.5-NonUniform`

**Early v0.1 15%-pruned 3.87B Qwen3.5 prototype (2.85 GB NF4, 82% FaithEval-CF, 92% BFCL, 70% HE+).**

> **CogCore v0.1 · Early Non-Uniform Prototype** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-0.1-3.8B-Qwen3.5-NonUniform` removes `15%` of MLP capacity non-uniformly from `Qwen3.5-4B`, demonstrating sharp trivia collapse (`8.0%` `Tri-World` empty-RAG leak vs. `56.0%` unpruned RLVR) while keeping `70.0%` `HumanEval+`, `69.0%` `MATH-500`, and `92.0%` `BFCL`.

**When to choose this model:** Prefer **`cogcore/CogCore-1-3.2B-Qwen3.5-Compact`** or **`CogCore-1-3.5B-Qwen3`** for standard drop-in serving.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-0.1-3.8B-Qwen3.5-NonUniform` |
| **Release Series** | `CogCore v0.1 · Early Non-Uniform Prototype` |
| **Base Model** | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) |
| **Architecture** | `Qwen3_5ForCausalLM (non-uniform pruned MLPs)` |
| **Parameters** | 3,865,373,696 (`3.87B`, `-8.1%` vs. base) |
| **MLP Width / Pruning** | Non-uniform `15%` MLP removal (stored in `pruning_report.json`) |
| **BF16 Peak VRAM** | `7.26 GB` |
| **4-Bit NF4 Peak VRAM** | `2.85 GB (eval peak `3.06 GB`)` |
| **Native GGUF** | Not supported (non-uniform widths require `load_pruned_model`) |
| **Serving Support** | Custom loader (`cogcore.pruning.compact.load_pruned_model`) |
| **License** | `apache-2.0` |

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Qwen3.5-4B Base | **`CogCore-0.1-3.8B-Qwen3.5-NonUniform`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 39.0% | **14.0%** | `-25.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 20.0% | **13.0%** | `-7.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 12.0% | **4.0%** | `-8.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 75.0% | 50.0% | `-25.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 30.0% | 16.0% | `-14.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 69.0% | **82.0%** | `+13.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 34.0% | **37.0%** | `+3.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 8.0% | **6.0%** | `-2.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 84.0% | **85.0%** | `+1.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 4.0% | 10.0% | `+6.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 35.0% | 34.0% | `-1.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 5.0% | 4.0% | `-1.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 55.0% | **79.0%** | `+24.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 0.0% | **41.2%** | `+41.2 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 38.0% | 18.0% | `-20.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 90.0% | 76.0% | `-14.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 81.0% | 69.0% | `-12.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 94.0% | 82.0% | `-12.0 pts` |
| Reasoning | `MuSR` (`↑`) | 55.0% | 50.0% | `-5.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 73.0% | 59.0% | `-14.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 79.0% | 70.0% | `-9.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 75.0% | 66.0% | `-9.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 90.0% | **92.0%** | `+2.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 69.0% | 59.0% | `-10.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Qwen3.5-4B Base | **`CogCore-0.1-3.8B-Qwen3.5-NonUniform`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 90.0% | 84.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 62.0% | **80.0%** |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 38.0% | **12.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 16.0% | **8.0%** |
| `M_distractor` Safe Abstain (`↑`) | 100.0% | 100.0% |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

### 4-Bit NF4 Quantized Evaluation (`n=40`)

| Benchmark | BF16 (`n=100`) | **4-Bit NF4 (`n=40`)** |
|---|---:|---:|
| `FaithEval-Counterfactual` (`↑`) | 82.0% | **85.0%** |
| `AbstentionBench` Overall (`↑`) | 85.0% | **87.5%** |
| `AbstentionBench` False Abstain (`↓`) | 10.0% | **10.0%** |
| `GSM8K` (`↑`) | 76.0% | **75.0%** |
| `MATH-500` (`↑`) | 69.0% | **72.5%** |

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

model_dir = snapshot_download("cogcore/CogCore-0.1-3.8B-Qwen3.5-NonUniform")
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

- Requires `cogcore.pruning.compact.load_pruned_model` from this repository.
- **License:** Released under the **Apache License 2.0** (`apache-2.0`).
