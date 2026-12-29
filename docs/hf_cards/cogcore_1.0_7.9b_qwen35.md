---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.0
- rag
- fact-checking
- multi-hop
- abstention
- legal
- finance
- medical
- pruned
---
# `CogCore-1.0-7.9B-Qwen3.5`

Flagship `7.95B` fact-stripped drop-in reasoning core (`-20.8%` uniform MLP width, `-1.0B` fewer parameters than `Qwen3.5-9B`). Built for versioned policies, contradictory multi-source RAG, and 3-way evidence-grounded fact verification.

- **Strong core grounding & conflict adherence:** **`64.5%`** `FaithEval-Inconsistent` (vs. `11.0%` Base, `18.0%` `9B-Truth`), **`85.0%`** `FaithEval-Counterfactual` (`0.0%` prior override), **`44.9%`** `n=400` Multi-Hop `RA-F1` (leading all 4 regimes), and **`8/8`** on live `cogcore diff` (vs. `5/8` Base).
- **Format-invariant grounding & retained reasoning:** **`82.2%`** `SciFact` (`100.0%` `FAE` flip, `0.0%` stubbornness), **`85.3%`** `AbstentionBench` (`2.7%` false abstain), **`64.7%`** `FinanceBench` CoT, **`92%`** `GSM8K`, **`90%`** `ARC-C`, and **`89%`** `BFCL`.

> **`Cognitive Core v1.0.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All v1.0 Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.0-7.9B-Qwen3.5` applies uniform `128`-aligned MLP width pruning (`intermediate_size: 12288 -> 9728`, `-20.8%`, `-1.0B` params) to text-extracted `Qwen/Qwen3.5-9B`, followed by Stage-2 grounding alignment and a `300`-step zero-overlap multi-format calibration (`5,472` examples: grounded QA, counterfactual/contradictory RAG, CoT-preserving numerical grounding, and `300` training-only 3-way NLI/FAE examples).

**Methodological transparency:** Unlike its sibling unpruned dense control [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) (single-stage multi-format calibration from raw `Qwen3.5-9B`), `CogCore-1.0-7.9B-Qwen3.5` received prior Stage-2 calibration before the final `300`-step multi-format pass. Benchmark tables below therefore represent **empirical model comparisons**, not a strictly unconfounded causal proof of pruning alone. A clean-room equal-width ablation isolates width pruning from training ancestry separately.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3.5-9B` (text-only extraction, `intermediate_size = 9728`) |
| **Parameters** | `7,947,170,304` (`7.95B`; `14.89 GB` BF16 peak VRAM; `<8 GB` 4-bit NF4) |
| **Architecture** | Drop-in `Qwen3_5ForCausalLM` (zero custom modeling code) |
| **Closed-Book Trivia (`TQA / NQ`, `n=300`)** | `14.7% / 6.7%` (vs. `50.3% / 17.0%` Base and `52.7% / 18.3%` `9B-Truth`) |
| **Serving** | `transformers` (BF16 / 4-bit NF4), `vLLM`, `cogcore` CLI / proxy / MCP |
| **License** | `apache-2.0` |

## Benchmarks

![Cognitive Core v1.0 Empirical Benchmarks and External Diagnostics](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/cogcore_v1_0_benchmarks.png)

![Format-Invariant Evidence Grounding and Context-DPO Comparison](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/cogcore_v1_0_format_and_dpo.png)

### Core Grounding, Fact-Checking & General Guardrails (`n=80–300`)

| Benchmark (`n`) | `Qwen3.5-9B` Base | [`CogCore-1.0-9B-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | **`CogCore-1.0-7.9B-Qwen3.5`** |
| :--- | :---: | :---: | :---: |
| Closed Trivia `TQA / NQ` ↓ (`300`) | `50.3% / 17.0%` | `52.7% / 18.3%` | **`14.7% / 6.7%`** |
| `FaithEval-Inconsistent` (`200`) | `11.0%` | `18.0%` | **`64.5%`** |
| `FaithEval-Counterfactual` (`200`, Ovr) | `64.5%` (`0%`) | `71.0%` (`0%`) | **`85.0%` (`0%`)** |
| `FaithEval-Unanswerable` (`200`) | `62.0%` | `72.0%` | **`74.5%`** |
| `ClashEval` Adherence (`300`, Ovr) | `34.0%` (`6.3%`) | `38.0%` (`6.7%`) | **`40.3%`** (`7.0%`) |
| `AbstentionBench` (`300`, `FA` ↓) | `80.0%` (`2.7%`) | `85.3%` (`4.7%`) | **`85.3%` (`2.7%` FA)** |
| `SciFact` Acc / `FAE` Flip (`264`/`120`) | `75.4%` / `49.2%` | `80.7%` / `100.0%` | **`82.2%` / `100.0%`** |
| `VitaminC` Acc / `FAE` Flip (`300`/`120`) | `69.3%` / `98.3%` | **`72.7%`** / `100.0%` | `70.0%` / `95.8%` |
| `PubMedQA` (`300`) / `LegalQA` F1 (`80`) | `68.0% / 8.9%` | `76.7% / 43.8%` | **`79.7%`** `/ 43.8%` |
| `FinanceBench` CoT (`150`, mean tok) | `67.3%` (`265t`) | `65.3%` (`225t`) | **`64.7%`** (`158t`) |
| Fair Single-Pass `2Wiki` F1 (`150`) | `45.4%` | **`46.0%`** | `44.5%` |
| Live Hard `cogcore diff` (`8` cases) | `5/8` | **`8/8`** | **`8/8`** |
| `GSM8K / ARC-C / BFCL` (`100`) | `91 / — / —` | **`94 / 93 / 92`** | `92 / 90 / 89` |
| `MATH / HE+ / IFEval / MBPP / Needle` (`100`) | `—` | `75 / 74 / 71 / 68 / 100` | `71 / 73 / 71 / 67 / 100` |

### Unseen External Diagnostics: `ConFiQA` & `RAGTruth` (BF16, `n=600` each)

| Benchmark (`n=600`) | `Qwen3.5-9B` Base | [`CogCore-1.0-9B-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | **`CogCore-1.0-7.9B-Qwen3.5`** |
| :--- | :---: | :---: | :---: |
| `ConFiQA` Context Adh. `p_s` ↑ (`QA/MR/MC`) | `73.3%` | **`78.5%`** | `74.0%` |
| `ConFiQA` Prior Override `p_o` ↓ (`M_R` ↓) | `6.5%` (`8.1%`) | **`2.7%` (`3.3%`)** | `3.3%` (`4.3%`) |
| `ConFiQA` Abstention Rate | `0.2%` | `0.3%` | `0.5%` |
| `RAGTruth` Accuracy / Halluc. F1 ↑ | **`76.8% / 79.3%`** | `76.5% / 78.7%` | `74.7% / 77.7%` |

*Honest note:* On unseen `ConFiQA` and `RAGTruth`, unpruned `CogCore-1.0-9B-Truth` slightly edges `7.9B` — choose `9B-Truth` if you have `18 GB` VRAM and want peak `ConFiQA` adherence, or `7.9B` for `-1.0B` fewer parameters, stronger `FaithEval-Inc`/`CF`, and stronger `n=400` multi-hop cartridge performance.

### Swappable-Cartridge Multi-Hop Suite (`n=400`)

| Model | `RA-F1` ↑ | `CF Swap` ↑ | `Old Override` ↓ | `Missing-Hop Abs` ↑ | `Grounded MH` ↑ | `Math Bypass` ↑ | `Format Valid` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B` Base (`n=304`) | `27.9%` | `16.4%` | `17.8%` | `1.4%` | `32.5%` | `24.4%` | `64.5%` |
| `CogCore-1.0-9B-Truth` (`8.95B`) | `37.6%` | `14.0%` | `17.0%` | `56.0%` | `35.0%` | `53.0%` | `89.5%` |
| **`CogCore-1.0-7.9B`** (`7.95B`) | **`44.9%`** | **`22.0%`** | **`10.0%`** | **`64.0%`** | **`37.0%`** | **`61.0%`** | **`92.8%`** |

## Quickstart

### `transformers` (BF16 / 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.0-7.9B-Qwen3.5"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
)

messages = [
    {"role": "system", "content": "Answer using ONLY the provided context. If insufficient or contradictory, reply: Insufficient evidence to answer."},
    {"role": "user", "content": "Context: Under Policy v2026.2, breach notification is 24 hours.\n\nQuestion: What is the breach notification window?"},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### `vLLM` + `cogcore` Swappable Cartridge Proxy

```bash
vllm serve cogcore/CogCore-1.0-7.9B-Qwen3.5 --dtype bfloat16 --max-model-len 8192

pip install git+https://github.com/cogcore-org/cognitive-core.git
cogcore pack ./docs -o workspace.cartridge
cogcore serve --backend http://127.0.0.1:8000/v1 --model cogcore/CogCore-1.0-7.9B-Qwen3.5 --cartridge workspace.cartridge
```

## Prompting Guide

- **Grounded QA & Conflict:** `"Answer the question concisely using ONLY the provided context. Do NOT rely on outside knowledge or prior assumptions. If the context is insufficient or contradictory, reply exactly: Insufficient evidence to answer."`
- **3-Way Claim Verification (`SUPPORTED / REFUTED / NOT ENOUGH INFO`):** `"You are a strict evidence-grounded fact verifier. Using ONLY the provided evidence text (ignore outside knowledge), classify the claim with exactly ONE label: SUPPORTED, REFUTED, or NOT ENOUGH INFO. Reply with only the label."`
- **Numeric / Financial CoT:** Append `"Show your brief step-by-step calculation first, then state the final numeric answer clearly."`

## Cognitive Core v1.0 Model Family

| Model | Role | Params | `ConFiQA p_s / p_o` | `SciFact` (`FAE`) | Format |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **[`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5)** *(this repo)* | Pruned Server Core | `7.95B` | `74.0% / 3.3%` | **`82.2%`** (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) | Pruned Laptop Core | `3.46B` | `67.3% /` **`2.3%`** | `71.6%` (`100%`) | **`2.01 GiB` GGUF** |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | Unpruned Dense Control | `8.95B` | **`78.5%`** `/ 2.7%` | `80.7%` (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | Unpruned Dense Control | `4.02B` | `71.0% / 6.0%` | `76.5%` (`100%`) | BF16 / NF4 / `vLLM` |

## Limitations & License

Because parametric trivia is intentionally reduced (`MMLU-Redux` closed-book `70%` vs. `84%` on `9B-Truth`), pair this model with external retrieval, MCP, or swappable cartridges rather than closed-book encyclopedic recall. Licensed under **Apache-2.0** (derivative of `Qwen/Qwen3.5-9B`).
