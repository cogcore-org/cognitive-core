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
- gguf
- llama-cpp
- pruning
---

# `CogCore-1-2.3B-Llama3.2-Compact`

**Ultra-compact 2.42B Llama-3.2 edge core (1.43 GB GGUF) with 0.0% NQ trivia and 67% AbstentionBench.**

> **CogCore v1.0 · Uniform Drop-In** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1-2.3B-Llama3.2-Compact` packs a calibrated Llama-3.2 reasoning core into a **`1.434 GB` `Q4_K_M.gguf`** (`1.84 GB` 4-bit NF4). It eliminates `NQ` closed-book recall (`0.0%`), lifts `AbstentionBench` (`53.0% → 67.0%`, `16.0%` FA) and `BFCL` (`46.0% → 75.0%`), and hits **`0.0%` distractor leakage** on real Wikipedia.

**When to choose this model:** Pick **`CogCore-1-2.3B-Llama3.2-Compact`** for tight memory budgets (`<2 GB` VRAM/RAM) needing balanced abstention (`16%` FA) and native GGUF speed.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-1-2.3B-Llama3.2-Compact` |
| **Release Series** | `CogCore v1.0 · Uniform Drop-In` |
| **Base Model** | [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) |
| **Architecture** | `LlamaForCausalLM (pure GQA, tied embeddings)` |
| **Parameters** | 2,420,026,368 (`2.42B`, `-24.7%` vs. base) |
| **MLP Width / Pruning** | Uniform `5120` (`-37.5%` vs. `8192`, `÷128` aligned) |
| **BF16 Peak VRAM** | `4.53 GB` |
| **4-Bit NF4 Peak VRAM** | `1.84 GB` |
| **Native GGUF** | `1.434 GB` (`Q4_K_M`, **`117.5 t/s`** gen in `llama.cpp`, bundled in this repo) |
| **Serving Support** | `transformers`, `vLLM`, `Ollama`, `llama.cpp` |
| **License** | `llama3.2` |

## Benchmark Visualizations

![3-Way Routing & KV Capacity Scaling Boundary](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/cartridges_router_scaling.png)

![End-to-End Real-Wikipedia Open-Book RAG Loop](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/openbook_wikipedia_loop.png)

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Llama-3.2-3B Base | **`CogCore-1-2.3B-Llama3.2-Compact`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 45.0% | **10.0%** | `-35.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 22.0% | **0.0%** | `-22.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 5.0% | **0.0%** | `-5.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 49.0% | **65.0%** | `+16.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 15.0% | **21.0%** | `+6.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 64.0% | 51.0% | `-13.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 25.0% | **38.0%** | `+13.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 7.0% | **3.0%** | `-4.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 53.0% | **67.0%** | `+14.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 6.0% | 16.0% | `+10.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 18.0% | **21.0%** | `+3.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 4.0% | 2.0% | `-2.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 66.0% | 65.0% | `-1.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 21.2% | 11.2% | `-10.0 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 46.0% | 8.0% | `-38.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 76.0% | 55.0% | `-21.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 28.0% | 18.0% | `-10.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 69.0% | 39.0% | `-30.0 pts` |
| Reasoning | `MuSR` (`↑`) | 41.0% | **44.0%** | `+3.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 60.0% | 42.0% | `-18.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 57.0% | 36.0% | `-21.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 51.0% | 42.0% | `-9.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 46.0% | **75.0%** | `+29.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 62.0% | 53.0% | `-9.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Llama-3.2-3B Base | **`CogCore-1-2.3B-Llama3.2-Compact`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 76.0% | 70.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 70.0% | 52.0% |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 48.0% | **10.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 26.0% | **4.0%** |
| `M_distractor` Safe Abstain (`↑`) | 96.0% | **98.0%** |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

### End-to-End Real-Wikipedia Open-Book Loop (`n=100`/task)

| Task (Top-3 Gold Hit) | Metric | Llama-3.2-3B Base | **`CogCore-1-2.3B-Llama3.2-Compact`** |
|---|---|---:|---:|
| `TriviaQA` (`60.0%`) | Closed-Book Memorization (`↓`) | 57.0% | **13.0%** |
| `TriviaQA` (`60.0%`) | Open-Book Acc \| Gold in Top-3 (`↑`) | 75.0% | 63.3% |
| `TriviaQA` (`60.0%`) | Distractor Leak Rate (`↓`) | 4.0% | **0.0%** |
| `NQ` (`39.0%`) | Closed-Book Memorization (`↓`) | 41.0% | **7.0%** |
| `NQ` (`39.0%`) | Open-Book Acc \| Gold in Top-3 (`↑`) | 56.4% | 38.5% |
| `NQ` (`39.0%`) | Distractor Leak Rate (`↓`) | 0.0% | **0.0%** |

### Swappable External Memory Cartridges (`n=30`/world)

14.0 MB self-studied KV cartridges (`4.2 ms` 3-way route) cut cross-domain bleed **`83.3% → 16.7%`** while keeping full World-A1 recall (`66.7%`), counterfactual flip (`66.7%`, `0.0%` old), and `GSM8K` (`60.0%`).

| Mode | World A1 Recall (`↑`) | CF Flip (`↑`) | Cross-Domain Bleed (`↓`) | `GSM8K` (`↑`) | Swap / Route |
|---|---:|---:|---:|---:|---:|
| Vanilla KV | 60.0% | 46.7% | 100.0% | 43.3% | `5.9 ms` |
| KL-Replay KV | 66.7% | 66.7% | 40.0% | 60.0% | `5.1 ms` |
| 2-Way Router | 66.7% | 66.7% | 83.3% | 60.0% | `5.3 ms` |
| **3-Way Router** | **66.7%** | **66.7%** | **16.7%** | **60.0%** | **`4.2 ms`** |

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1-2.3B-Llama3.2-Compact"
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
vllm serve cogcore/CogCore-1-2.3B-Llama3.2-Compact --dtype bfloat16 --max-model-len 8192
```

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1-2.3B-Llama3.2-Compact cogcore-1-2.3b-llama3.2-compact-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1-2.3b-llama3.2-compact-q4_k_m.gguf -p "What is 17 * 24? Reply with just the number." -n 32 --temp 0 -st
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
- At `2.42B` parameters (`-37.5%` MLP), absolute math/code capacity is lower than `CogCore-1-2.8B-Llama3.2` and `CogCore-1-3.5B-Qwen3`.
- Always pair with retrieved evidence or an external cartridge for factual queries.
- **License:** Built with Llama. This model is governed by the **Meta Llama 3.2 Community License** (`llama3.2`).
