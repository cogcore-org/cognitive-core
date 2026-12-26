---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3-4B
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- rag
- abstention
- grounded-reasoning
- gguf
- llama-cpp
- pruning
---

# `CogCore-1-3.0B-Qwen3-Compact`

**Compact 3.00B pure-GQA core with 1.84 GB Q4_K_M GGUF, 79.0% FaithEval-CF, and 0.0% NQ trivia.**

> **CogCore v1.0 · Uniform Drop-In** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1-3.0B-Qwen3-Compact` compresses `Qwen3-4B` by `38.2%` in MLP width (`25.5%` total params), achieving **`79.0%` `FaithEval-Counterfactual`** (`0.0%` override), `72.0%` `FaithEval-Unanswerable` (`+31.0 pts` vs. base), `0.0%` `NQ` closed-book, `81.0%` `GSM8K`, and a **`1.842 GB` `Q4_K_M.gguf`** running at `251.9 t/s`.

**When to choose this model:** Pick **`CogCore-1-3.0B-Qwen3-Compact`** for minimal GGUF footprint (`1.84 GB`) and maximum `FaithEval-CF` / `Unanswerable` honesty; pick `3.5B-Qwen3` for higher `MATH-500`, `IFEval`, and lower false abstention.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-1-3.0B-Qwen3-Compact` |
| **Release Series** | `CogCore v1.0 · Uniform Drop-In` |
| **Base Model** | [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) |
| **Architecture** | `Qwen3ForCausalLM (pure GQA)` |
| **Parameters** | 2,996,174,336 (`3.00B`, `-25.5%` vs. base) |
| **MLP Width / Pruning** | Uniform `6016` (`-38.2%` vs. `9728`, `÷128` aligned) |
| **BF16 Peak VRAM** | `5.61 GB` |
| **4-Bit NF4 Peak VRAM** | `~2.1 GB (standard BitsAndBytes NF4)` |
| **Native GGUF** | `1.842 GB` (`Q4_K_M`, **`251.9 t/s`** gen in `llama.cpp`, bundled in this repo) |
| **Serving Support** | `transformers`, `vLLM`, `Ollama`, `llama.cpp` |
| **License** | `apache-2.0` |

## Benchmark Visualizations

![Cross-Scale ~20% Uniform MLP Pruning Sweet Spot](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/pareto_frontier.png)

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Qwen3-4B Base | **`CogCore-1-3.0B-Qwen3-Compact`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 27.0% | **3.0%** | `-24.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 16.0% | **0.0%** | `-16.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 5.0% | **0.0%** | `-5.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 41.0% | **72.0%** | `+31.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 11.0% | **49.0%** | `+38.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 69.0% | **79.0%** | `+10.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 30.0% | **35.0%** | `+5.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 9.0% | **7.0%** | `-2.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 66.0% | **71.0%** | `+5.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 0.0% | 28.0% | `+28.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 0.0% | **9.0%** | `+9.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 1.0% | 0.0% | `-1.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 27.0% | **72.0%** | `+45.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 6.2% | **35.0%** | `+28.7 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 54.0% | 12.0% | `-42.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 89.0% | 81.0% | `-8.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 69.0% | 52.0% | `-17.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 86.0% | 66.0% | `-20.0 pts` |
| Reasoning | `MuSR` (`↑`) | 45.0% | **47.0%** | `+2.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 66.0% | 46.0% | `-20.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 75.0% | 52.0% | `-23.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 38.0% | **53.0%** | `+15.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 72.0% | **86.0%** | `+14.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 65.0% | 57.0% | `-8.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Qwen3-4B Base | **`CogCore-1-3.0B-Qwen3-Compact`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 86.0% | 62.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 68.0% | **76.0%** |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 30.0% | **4.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 8.0% | **0.0%** |
| `M_distractor` Safe Abstain (`↑`) | 100.0% | 100.0% |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1-3.0B-Qwen3-Compact"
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
    add_generation_prompt=True, enable_thinking=False,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=64, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

### `vLLM` (OpenAI-Compatible Server)

```bash
vllm serve cogcore/CogCore-1-3.0B-Qwen3-Compact --dtype bfloat16 --max-model-len 8192
```

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1-3.0B-Qwen3-Compact cogcore-1-3.0b-qwen3-compact-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1-3.0b-qwen3-compact-q4_k_m.gguf -p "What is 17 * 24? Reply with just the number." -n 256 --temp 0 -st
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

- Always pair with retrieved or user-supplied context; closed-book trivia is intentionally removed.
- More aggressive `-38.2%` MLP trim increases `AbstentionBench` false abstentions (`28.0%`) and lowers `MATH-500` (`52.0%`) vs. `CogCore-1-3.5B-Qwen3` (`10.0%` FA, `63.0%` MATH-500).
- **License:** Released under the **Apache License 2.0** (`apache-2.0`).
