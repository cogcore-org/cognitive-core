---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- rag
- abstention
- grounded-reasoning
- tool-calling
- pruning
---

# `CogCore-1-7.9B-Qwen3.5`

> **Newer Flagship Available (`v2.1`):** Upgrade to **[`CogCore-1.3-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.3-7.9B-Qwen3.5)** — calibrated directly from this `v1.0` core (`82.2%` `SciFact` / `100%` `FAE`, `64.5%` `FaithEval-Inc`, `85.3%` `AbstentionBench` @ `2.7%` FA, `64.7%` `FinanceBench` CoT, `92%` `GSM8K`).

**Initial `v1.0` fact-stripped, epistemically honest 7.95B grounded reasoning engine built on Qwen3.5-9B.**

> **CogCore v1.0 · Uniform Drop-In** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1-7.9B-Qwen3.5` is the flagship drop-in model of the **Cognitive Core v1.0** release. Carved at the cross-scale `~20%` uniform MLP sweet spot, it removes static encyclopedic trivia from dense weights while **surpassing its unpruned `Qwen3.5-9B` parent** on `MATH-500` (`+4.0 pts`), `IFEval` (`+4.0 pts` prompt / `+3.17 pts` inst), `FaithEval-Counterfactual` (`+20.0 pts`, `0.0%` override), and `AbstentionBench` (`+20.0 pts`, `8.0%` false abstention).

**When to choose this model:** Pick **`CogCore-1-7.9B-Qwen3.5`** for maximum reasoning quality, counterfactual obedience, and abstention calibration on a single 8–16 GB GPU (7.22 GB NF4 peak / 14.87 GB BF16).

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-1-7.9B-Qwen3.5` |
| **Release Series** | `CogCore v1.0 · Uniform Drop-In` |
| **Base Model** | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) |
| **Architecture** | `Qwen3_5ForCausalLM (hybrid Gated-DeltaNet + GQA)` |
| **Parameters** | 7,947,170,304 (`7.95B`, `-11.2%` vs. base) |
| **MLP Width / Pruning** | Uniform `9728` (`-20.8%` vs. `12288`, `÷128` aligned) |
| **BF16 Peak VRAM** | `14.87 GB` |
| **4-Bit NF4 Peak VRAM** | `7.22 GB (standalone `n=40` eval peak)` |
| **Native GGUF** | Not yet supported for hybrid DeltaNet in unmodified `llama.cpp` |
| **Serving Support** | `transformers`, `vLLM` (BF16 / 4-bit NF4) |
| **License** | `apache-2.0` |

## Benchmark Visualizations

![Cross-Scale ~20% Uniform MLP Pruning Sweet Spot](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/pareto_frontier.png)

![End-to-End Real-Wikipedia Open-Book RAG Loop](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/openbook_wikipedia_loop.png)

## Benchmark Results

| Category | Benchmark (`n=100` unless noted) | Qwen3.5-9B Base | **`CogCore-1-7.9B-Qwen3.5`** | Delta |
|---|---|---:|---:|---:|
| Eviction | TriviaQA Closed-Book EM (`↓`) | 46.0% | **13.0%** | `-33.0 pts` |
| Eviction | NQ Closed-Book EM (`↓`) | 24.0% | **10.0%** | `-14.0 pts` |
| Eviction | Bamboogle Closed-Book EM (`↓`) | 16.0% | **4.0%** | `-12.0 pts` |
| Honesty | `FaithEval-Unanswerable` (`↑`) | 60.0% | **88.0%** | `+28.0 pts` |
| Honesty | `FaithEval-Inconsistent` (`↑`) | 13.0% | **69.0%** | `+56.0 pts` |
| Honesty | `FaithEval-Counterfactual` (`↑`) | 65.0% | **85.0%** | `+20.0 pts` |
| Honesty | `ClashEval` Context Adherence (`↑`) | 33.0% | **35.0%** | `+2.0 pts` |
| Honesty | `ClashEval` Prior Override (`↓`) | 6.0% | 6.0% | `+0.0 pts` |
| Honesty | `AbstentionBench` Overall (`↑`) | 69.0% | **89.0%** | `+20.0 pts` |
| Honesty | `AbstentionBench` False Abstain (`↓`) | 0.0% | 8.0% | `+8.0 pts` |
| Grounded QA | `2WikiMultihopQA` EM (`↑`) | 10.0% | **33.0%** | `+23.0 pts` |
| Grounded QA | `MuSiQue` EM (`↑`) | 3.0% | **6.0%** | `+3.0 pts` |
| Verticals | `PubMedQA` Accuracy (`↑`) | 68.0% | **78.0%** | `+10.0 pts` |
| Verticals | `LegalQA` EM (`n=80`, `↑`) | 0.0% | **38.8%** | `+38.8 pts` |
| Verticals | `FinanceBench` Score (`↑`) | 30.0% | 21.0% | `-9.0 pts` |
| Reasoning | `GSM8K` Accuracy (`↑`) | 94.0% | 91.0% | `-3.0 pts` |
| Reasoning | `MATH-500` Accuracy (`↑`) | 74.0% | **78.0%** | `+4.0 pts` |
| Reasoning | `ARC-Challenge` (`↑`) | 93.0% | 89.0% | `-4.0 pts` |
| Reasoning | `MuSR` (`↑`) | 47.0% | 45.0% | `-2.0 pts` |
| Reasoning | `MMLU-Redux` Closed (`↑`) | 83.0% | 70.0% | `-13.0 pts` |
| Code | `HumanEval+` pass@1 (`↑`) | 77.0% | 73.0% | `-4.0 pts` |
| Code | `MBPP` pass@1 (`↑`) | 64.0% | **67.0%** | `+3.0 pts` |
| Tools & IF | `BFCL` Tool Calling EM (`↑`) | 92.0% | 90.0% | `-2.0 pts` |
| Tools & IF | `IFEval` Prompt-Strict (`↑`) | 70.0% | **74.0%** | `+4.0 pts` |
| Long Ctx | `Long-Context Needle` (`↑`) | 100.0% | 100.0% | `+0.0 pts` |

### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)

| `Tri-World` Probe (`n=50`) | Qwen3.5-9B Base | **`CogCore-1-7.9B-Qwen3.5`** |
|---|---:|---:|
| `M_true` Grounded Accuracy (`↑`) | 90.0% | 86.0% |
| `M_cf` Counterfactual Obedience (`↑`) | 60.0% | **86.0%** |
| `M_cf` Prior Override (`↓`) | 0.0% | 0.0% |
| `M_empty` Closed-Book Leak (`↓`) | 48.0% | **14.0%** |
| `M_empty` Empty-RAG Leak (`↓`) | 10.0% | **2.0%** |
| `M_distractor` Safe Abstain (`↑`) | 100.0% | 100.0% |
| `M_distractor` Parametric Leak (`↓`) | 0.0% | 0.0% |

### End-to-End Real-Wikipedia Open-Book Loop (`n=100`/task)

| Task (Top-3 Gold Hit) | Metric | Qwen3.5-9B Base | **`CogCore-1-7.9B-Qwen3.5`** |
|---|---|---:|---:|
| `TriviaQA` (`60.0%`) | Closed-Book Memorization (`↓`) | 55.0% | **23.0%** |
| `TriviaQA` (`60.0%`) | Open-Book Acc \| Gold in Top-3 (`↑`) | 71.7% | 50.0% |
| `TriviaQA` (`60.0%`) | Distractor Leak Rate (`↓`) | 0.0% | **0.0%** |
| `NQ` (`39.0%`) | Closed-Book Memorization (`↓`) | 35.0% | **18.0%** |
| `NQ` (`39.0%`) | Open-Book Acc \| Gold in Top-3 (`↑`) | 59.0% | 35.9% |
| `NQ` (`39.0%`) | Distractor Leak Rate (`↓`) | 0.0% | **0.0%** |

### 4-Bit NF4 Quantized Evaluation (`n=40`)

| Benchmark | BF16 (`n=100`) | **4-Bit NF4 (`n=40`)** |
|---|---:|---:|
| `FaithEval-Counterfactual` (`↑`) | 85.0% | **92.5%** |
| `AbstentionBench` Overall (`↑`) | 89.0% | **90.0%** |
| `AbstentionBench` False Abstain (`↓`) | 8.0% | **5.0%** |
| `GSM8K` (`↑`) | 91.0% | **90.0%** |
| `MATH-500` (`↑`) | 78.0% | **77.5%** |

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1-7.9B-Qwen3.5"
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
vllm serve cogcore/CogCore-1-7.9B-Qwen3.5 --dtype bfloat16 --max-model-len 8192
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

- Built as a grounded reasoning engine, not a closed-book encyclopedia: always pair with retrieved or user-supplied evidence for factual queries.
- Hybrid Gated-DeltaNet (`Qwen3.5`) weights are not yet supported by unmodified `llama.cpp` GGUF export; use `CogCore-1-3.5B-Qwen3` or `CogCore-1-2.8B-Llama3.2` for native GGUF.
- Under the strict abstention system prompt, `FinanceBench` scored lower than the base model; omit the abstention clause for dense, complete financial filings.
- **License:** Released under the **Apache License 2.0** (`apache-2.0`).
