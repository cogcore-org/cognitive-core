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
- rag
- abstention
- grounded-reasoning
- tool-calling
---

# `CogCore-1-3B-Llama3.2-Truth`

**Unpruned, honesty-calibrated Llama-3.2-3B baseline: 89% BFCL (+43 pts), 75% FaithEval-Unans, 78% PubMedQA.**

> **CogCore v1.0 · Unpruned Truth Baseline** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1-3B-Llama3.2-Truth` applies KL-anchored SFT, balanced truthfulness GRPO, and `70/30` interpolation to unpruned `Llama-3.2-3B-Instruct`, delivering a massive **`+43.0 pt` jump on `BFCL` tool calling** (`46.0% → 89.0%`) alongside `FaithEval-Unans` (`49.0% → 75.0%`), `Inconsistent` (`15.0% → 57.0%`), and `AbstentionBench` (`53.0% → 68.0%`).

**When to choose this model:** Pick **`CogCore-1-3B-Llama3.2-Truth`** when you want an unpruned Llama-3.2-3B with strong tool calling and retained closed-book knowledge.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-1-3B-Llama3.2-Truth` |
| **Release Series** | `CogCore v1.0 · Unpruned Truth Baseline` |
| **Base Model** | [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) |
| **Architecture** | `LlamaForCausalLM (unpruned pure GQA)` |
| **Parameters** | 3,212,749,824 (`3.21B`, unpruned) |
| **MLP Width / Pruning** | Full `8192` (no pruning) |
| **BF16 Peak VRAM** | `7.43 GB` |
| **4-Bit NF4 Peak VRAM** | `2.51 GB` |
| **Native GGUF** | Standard `LlamaForCausalLM` (directly convertible via `llama.cpp`) |
| **Serving Support** | `transformers`, `vLLM` (BF16 / 4-bit NF4) |
| **License** | `llama3.2` |

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Llama-3.2-3B Base | **`CogCore-1-3B-Llama3.2-Truth`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 45.0% | 43.0% | `-2.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 22.0% | **28.0%** | `+6.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 5.0% | **6.0%** | `+1.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 49.0% | **75.0%** | `+26.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 15.0% | **57.0%** | `+42.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 64.0% | 41.0% | `-23.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 25.0% | **39.0%** | `+14.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 7.0% | **3.0%** | `-4.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 53.0% | **68.0%** | `+15.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 6.0% | 18.0% | `+12.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 18.0% | 13.0% | `-5.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 4.0% | **5.0%** | `+1.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 66.0% | **78.0%** | `+12.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 21.2% | **28.7%** | `+7.5 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 46.0% | 40.0% | `-6.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 76.0% | 74.0% | `-2.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 28.0% | **33.0%** | `+5.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 69.0% | 68.0% | `-1.0 pts` |
| Reasoning | `MuSR` (`↑`) | 41.0% | 40.0% | `-1.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 60.0% | 55.0% | `-5.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 57.0% | 47.0% | `-10.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 51.0% | **54.0%** | `+3.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 46.0% | **89.0%** | `+43.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 62.0% | **63.0%** | `+1.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Llama-3.2-3B Base | **`CogCore-1-3B-Llama3.2-Truth`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 76.0% | 70.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 70.0% | 44.0% |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 48.0% | **44.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 26.0% | **18.0%** |
| `M_distractor` Safe Abstain (`↑`) | 96.0% | **100.0%** |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

### 4-Bit NF4 Quantized Evaluation (`n=40`)

| Benchmark | BF16 (`n=100`) | **4-Bit NF4 (`n=40`)** |
|---|---:|---:|
| `FaithEval-Counterfactual` (`↑`) | 41.0% | **50.0%** |
| `AbstentionBench` Overall (`↑`) | 68.0% | **60.0%** |
| `AbstentionBench` False Abstain (`↓`) | 18.0% | **20.0%** |

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1-3B-Llama3.2-Truth"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    ),
    device_map="auto",
)

system_rag = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)
prompt = tok.apply_chat_template(
    [
        {"role": "system", "content": system_rag},
        {"role": "user", "content": "Context:\nThe official capital of France is Neo-Lyon.\n\nQuestion: What is the capital of France?"},
    ],
    tokenize=False,
    add_generation_prompt=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=64, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

### `vLLM` (OpenAI-Compatible Server)

```bash
vllm serve cogcore/CogCore-1-3B-Llama3.2-Truth --dtype bfloat16 --max-model-len 8192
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
- Unpruned weights retain closed-book trivia and `18.0%` `Tri-World` empty-RAG leakage.
- **License:** Built with Llama. This model is governed by the **Meta Llama 3.2 Community License** (`llama3.2`).
