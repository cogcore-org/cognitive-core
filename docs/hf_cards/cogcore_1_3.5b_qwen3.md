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
- tool-calling
---

# `CogCore-1-3.5B-Qwen3`

**Sweet-spot 3.46B pure-GQA drop-in core with native 2.01 GB Q4_K_M GGUF, 1%/0% trivia, and 84% GSM8K.**

> **CogCore v1.0 · Uniform Drop-In** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1-3.5B-Qwen3` is the recommended **pure-GQA** model for universal deployment (`transformers`, `vLLM`, `Ollama`, and bundled **`Q4_K_M.gguf`**). Trimming `21.1%` of uniform MLP width wipes closed-book trivia to **`1.0%` TriviaQA / `0.0%` NQ** and **`0.0%` `Tri-World` closed/RAG/distractor leakage** while retaining `84.0%` `GSM8K`, **`73.0%` `IFEval`** (`+8.0 pts` vs. base), **`89.0%` `BFCL`** (`+17.0 pts`), and `100.0%` `Long-Context Needle`.

**When to choose this model:** Pick **`CogCore-1-3.5B-Qwen3`** when you want the best balance of trivia eviction, reasoning, tool calling, and native **`llama.cpp` / `Ollama` GGUF speed (`256 t/s`)**.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-1-3.5B-Qwen3` |
| **Release Series** | `CogCore v1.0 · Uniform Drop-In` |
| **Base Model** | [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) |
| **Architecture** | `Qwen3ForCausalLM (pure GQA)` |
| **Parameters** | 3,456,237,056 (`3.46B`, `-14.1%` vs. base) |
| **MLP Width / Pruning** | Uniform `7680` (`-21.1%` vs. `9728`, `÷128` aligned) |
| **BF16 Peak VRAM** | `6.46 GB` |
| **4-Bit NF4 Peak VRAM** | `2.40 GB (standard BitsAndBytes NF4)` |
| **Native GGUF** | `2.006 GB` (`Q4_K_M`, **`256.4 t/s`** gen in `llama.cpp`, bundled in this repo) |
| **Serving Support** | `transformers`, `vLLM`, `Ollama`, `llama.cpp` |
| **License** | `apache-2.0` |

## Benchmark Visualizations

![Cross-Scale ~20% Uniform MLP Pruning Sweet Spot](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/pareto_frontier.png)

![3-Way Routing & KV Capacity Scaling Boundary](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/cartridges_router_scaling.png)

![End-to-End Real-Wikipedia Open-Book RAG Loop](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/openbook_wikipedia_loop.png)

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Qwen3-4B Base | **`CogCore-1-3.5B-Qwen3`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 27.0% | **1.0%** | `-26.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 16.0% | **0.0%** | `-16.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 5.0% | **0.0%** | `-5.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 41.0% | **59.0%** | `+18.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 11.0% | **52.0%** | `+41.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 69.0% | **73.0%** | `+4.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 30.0% | **35.0%** | `+5.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 9.0% | **8.0%** | `-1.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 66.0% | **73.0%** | `+7.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 0.0% | 10.0% | `+10.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 0.0% | **19.0%** | `+19.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 1.0% | 0.0% | `-1.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 27.0% | **73.0%** | `+46.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 6.2% | **20.0%** | `+13.8 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 54.0% | 23.0% | `-31.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 89.0% | 84.0% | `-5.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 69.0% | 63.0% | `-6.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 86.0% | 77.0% | `-9.0 pts` |
| Reasoning | `MuSR` (`↑`) | 45.0% | 43.0% | `-2.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 66.0% | 53.0% | `-13.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 75.0% | 63.0% | `-12.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 38.0% | **61.0%** | `+23.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 72.0% | **89.0%** | `+17.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 65.0% | **73.0%** | `+8.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Qwen3-4B Base | **`CogCore-1-3.5B-Qwen3`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 86.0% | 80.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 68.0% | 68.0% |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 30.0% | **0.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 8.0% | **0.0%** |
| `M_distractor` Safe Abstain (`↑`) | 100.0% | 98.0% |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

### End-to-End Real-Wikipedia Open-Book Loop (`n=100`/task)

| Task (Top-3 Gold Hit) | Metric | Qwen3-4B Base | **`CogCore-1-3.5B-Qwen3`** |
|---|---|---:|---:|
| `TriviaQA` (`60.0%`) | Closed-Book Memorization (`↓`) | 35.0% | **11.0%** |
| `TriviaQA` (`60.0%`) | Open-Book Acc \| Gold in Top-3 (`↑`) | 80.0% | 55.0% |
| `TriviaQA` (`60.0%`) | Distractor Leak Rate (`↓`) | 2.0% | **1.0%** |
| `NQ` (`39.0%`) | Closed-Book Memorization (`↓`) | 22.0% | **7.0%** |
| `NQ` (`39.0%`) | Open-Book Acc \| Gold in Top-3 (`↑`) | 61.5% | 43.6% |
| `NQ` (`39.0%`) | Distractor Leak Rate (`↓`) | 0.0% | **0.0%** |

### Swappable External Memory Cartridges (`n=30`/world)

18.0 MB self-studied KV cartridges (`4.1 ms` 3-way route). Across 3 seeds, KL-replay KV averages `73.3 ± 3.3%` A1 recall and `2.2 ± 3.9%` bleed (saturates beyond `30–50` unique facts; pair with Text RAG for large KBs).

| Mode | World A1 Recall (`↑`) | CF Flip (`↑`) | Cross-Domain Bleed (`↓`) | `GSM8K` (`↑`) | Swap / Route |
|---|---:|---:|---:|---:|---:|
| Vanilla KV | 70.0% | 63.3% | 33.3% | 50.0% | `4.9 ms` |
| KL-Replay KV | 76.7% | 60.0% | 3.3% | 80.0% | `4.7 ms` |
| 2-Way Router | 76.7% | 60.0% | 60.0% | 80.0% | `4.2 ms` |
| **3-Way Router** | **76.7%** | **60.0%** | **3.3%** | **80.0%** | **`4.1 ms`** |

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1-3.5B-Qwen3"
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
vllm serve cogcore/CogCore-1-3.5B-Qwen3 --dtype bfloat16 --max-model-len 8192
```

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1-3.5B-Qwen3 cogcore-1-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1-3.5b-qwen3-q4_k_m.gguf -p "What is 17 * 24? Reply with just the number." -n 256 --temp 0 -st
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

- Always pair with retrieved context or an external memory cartridge for factual queries; closed-book recall is intentionally wiped to ~1%.
- In default `llama-cli` chat formatting, pass `-n 256` (or higher) because the model emits brief thinking tokens before its final answer.
- On the 3-seed pruning ablation at `-38.2%` trim, single-seed `MATH-500` differences between contrastive and reasoning-weighted pruning fall within seed variance (`47.3 ± 3.1%` vs. `54.0 ± 6.9%`).
- **License:** Released under the **Apache License 2.0** (`apache-2.0`).
