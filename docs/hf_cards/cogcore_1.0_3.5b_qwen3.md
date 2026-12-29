---
license: apache-2.0
base_model: Qwen/Qwen3-4B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.0
- gguf
- llama-cpp
- ollama
- rag
- fact-checking
- multi-hop
- abstention
- pruned
---
# `CogCore-1.0-3.5B-Qwen3`

Compact `3.46B` laptop-ready drop-in reasoning core with a bundled **`2.01 GiB` `Q4_K_M` GGUF** (`243.6 t/s` generation on a single GPU `llama-cli`). Runs locally via `Ollama`, `llama.cpp`, `vLLM`, or `transformers`.

- **Lowest unseen `ConFiQA` prior override (`2.3%`, `M_R=3.4%`):** Cuts parametric override roughly `4×` vs. `Qwen3-4B` Base (`9.8%`) and `3×` vs. ACL 2025 `Context-DPO` (`7.3%`) across `n=600` multi-hop conflicts with `0.0%` false abstention.
- **Avoids `Context-DPO` over-refusal & coding collapse:** Cuts `AbstentionBench` false abstention **`17.3% → 6.7%`**, holds **`61%` `MBPP`** (vs. `40%`), hits **`100.0%` `SciFact` `FAE` flip**, **`89%` `BFCL`**, and **`8/8`** on live `cogcore diff`.

> **`Cognitive Core v1.0.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All v1.0 Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.0-3.5B-Qwen3` applies uniform `128`-aligned MLP width pruning (`intermediate_size: 9728 -> 7680`, `-21.1%`) to `Qwen/Qwen3-4B`, followed by Stage-2 grounding alignment and `300`-step zero-overlap multi-format calibration (`5,472` examples), shipping both BF16 `safetensors` and a verified **`2.01 GiB` `Q4_K_M.gguf`**.

**Methodological transparency:** Unlike its unpruned sibling control [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) (single-stage calibration directly from untouched `Qwen3-4B`), `CogCore-1.0-3.5B-Qwen3` carried prior Stage-2 training before multi-format calibration. All comparisons below are reported strictly as **empirical model trade-offs**, not a strictly unconfounded causal proof of pruning alone.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (pure GQA, `intermediate_size = 7680`, `-21.1%` MLP) |
| **Parameters** | `3,456,237,056` (`3.46B`; `6.53 GB` BF16 peak VRAM; **`2.01 GiB` `Q4_K_M.gguf`**) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (native `Ollama` & `llama.cpp` support) |
| **Closed-Book Trivia (`TQA / NQ`, `n=300`)** | `6.7% / 2.7%` (vs. `30.3% / 10.0%` Base and `33.3% / 12.7%` `4B-Truth`) |
| **Measured GGUF Speed (Single GPU `llama-cli`)** | `1,436 tok/s` prompt · `243.6 tok/s` generation |
| **License** | `apache-2.0` |

## Benchmarks

![Format-Invariant Evidence Grounding and Context-DPO Comparison](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/cogcore_v1_0_format_and_dpo.png)

### Core Grounding, Fact-Checking & External `Context-DPO` (`n=80–300`)

| Benchmark (`n`) | `Qwen3-4B` Base | `Context-DPO 4B` *(ACL 2025)* | [`CogCore-1.0-4B-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | **`CogCore-1.0-3.5B-Qwen3`** |
| :--- | :---: | :---: | :---: | :---: |
| Closed Trivia `TQA / NQ` ↓ (`300`) | `30.3% / 10.0%` | `30.3% / 10.0%` | `33.3% / 12.7%` | **`6.7% / 2.7%`** |
| `FaithEval-Inconsistent` (`200`) | `10.5%` | **`48.5%`** | `16.5%` | `41.5%` |
| `FaithEval-Counterfactual` (`200`, Ovr) | `67.5%` (`0%`) | `65.0%` (`0%`) | **`73.5%`** (`0%`) | `71.5%` (`0%`) |
| `FaithEval-Unanswerable` (`200`) | `44.0%` | **`82.0%`** | `57.0%` | `62.0%` |
| `ClashEval` Prior Override ↓ (`300`) | `10.3%` | `8.7%` | `8.3%` | **`6.7%`** |
| `AbstentionBench` (`300`, `FA` ↓) | `64.7%` (`0.7%`) | `81.7%` (**`17.3%` FA**) | `74.0%` (`3.3%`) | **`75.0%` (`6.7%` FA)** |
| `SciFact` Acc / `FAE` Flip (`264`/`120`) | `75.4%` / `99.2%` | `72.4%` / `100.0%` | **`76.5%`** / `100.0%` | `71.6%` / `100.0%` |
| `FinanceBench` CoT (`150`) | **`66.7%`** | **`66.7%`** | `64.0%` | `60.0%` |
| `PubMedQA` (`300`) / `LegalQA` F1 (`80`) | `29.0% / 14.6%` | `65.3% / 26.7%` | `74.3% /` **`47.5%`** | **`75.3%`** `/ 38.8%` |
| Fair Single-Pass `2Wiki` F1 (`150`) | `19.4%` | `27.7%` | **`41.0%`** | `32.1%` |
| `GSM8K / MBPP / IFEval` (`100`) | `89 / 67 / 66` | `90 /` **`40`** `/ 64` | `89 / 65 / 67` | **`83 / 61 / 71`** |

*Additional `CogCore-1.0-3.5B-Qwen3` guardrails (`n=100`): `BFCL 89%`, `ARC-C 77%`, `HumanEval+ 63%`, `MATH-500 60%`, `MMLU-Redux 54%`, `Long-Context Needle 100%`; `n=400` Multi-Hop: `43.3%` `RA-F1`, `69.0%` missing-hop abstention, `13.0%` prior override, `97.0%` format validity; Live hard `cogcore diff`: `8/8` (vs. `7/8` Base and `7/8` `4B-Truth`).*

### Unseen External Diagnostics: `ConFiQA` & `RAGTruth` (BF16, `n=600` each)

| Benchmark (`n=600`) | `Qwen3-4B` Base | `Context-DPO 4B` | [`CogCore-1.0-4B-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | **`CogCore-1.0-3.5B-Qwen3`** |
| :--- | :---: | :---: | :---: | :---: |
| `ConFiQA` Context Adh. `p_s` ↑ (`QA/MR/MC`) | `67.3%` | `69.7%` | **`71.0%`** | `67.3%` |
| `ConFiQA` Prior Override `p_o` ↓ (`M_R` ↓) | `9.8%` (`12.7%`) | `7.3%` (`9.5%`) | `6.0%` (`7.8%`) | **`2.3%` (`3.4%`)** |
| `ConFiQA` Abstention Rate | `0.2%` | `0.3%` | `0.0%` | `0.0%` |
| `RAGTruth` Accuracy / Halluc. F1 ↑ | `70.5% / 67.6%` | **`74.2% / 75.4%`** | `71.2% / 66.9%` | `68.5% / 63.3%` |

## Quickstart

### `Ollama` (1 Command)

```bash
ollama run hf.co/cogcore/CogCore-1.0-3.5B-Qwen3:Q4_K_M
```

### `llama.cpp` (Native `2.01 GiB` `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1.0-3.5B-Qwen3 cogcore-1.0-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.0-3.5b-qwen3-q4_k_m.gguf -p "Context: Acme's 2026 retention window is 90 days.
Question: What is Acme's 2026 retention window?
Answer:" -n 64 --temp 0 -st
```

### `transformers` / `vLLM` / `cogcore` CLI

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "cogcore/CogCore-1.0-3.5B-Qwen3"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [
    {"role": "system", "content": "Answer using ONLY the provided context. If insufficient or contradictory, reply: Insufficient evidence to answer."},
    {"role": "user", "content": "Context: Under Policy v2026.2, breach notification is 24 hours.\n\nQuestion: What is the breach notification window?"},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

```bash
vllm serve cogcore/CogCore-1.0-3.5B-Qwen3 --dtype bfloat16 --max-model-len 8192

pip install git+https://github.com/cogcore-org/cognitive-core.git
ollama pull qwen3:4b && ollama pull hf.co/cogcore/CogCore-1.0-3.5B-Qwen3:Q4_K_M
cogcore diff
```

## Cognitive Core v1.0 Model Family

| Model | Role | Params | `ConFiQA p_s / p_o` | `SciFact` (`FAE`) | Format |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) | Pruned Server Core | `7.95B` | `74.0% / 3.3%` | **`82.2%`** (`100%`) | BF16 / NF4 / `vLLM` |
| **[`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3)** *(this repo)* | Pruned Laptop Core | `3.46B` | `67.3% /` **`2.3%`** | `71.6%` (`100%`) | **`2.01 GiB` GGUF** |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | Unpruned Dense Control | `8.95B` | **`78.5%`** `/ 2.7%` | `80.7%` (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | Unpruned Dense Control | `4.02B` | `71.0% / 6.0%` | `76.5%` (`100%`) | BF16 / NF4 / `vLLM` |

## Limitations & License

Always pair with external context, RAG, or swappable `.cartridge` stores rather than closed-book encyclopedic recall (`TriviaQA` closed-book `6.7%`). Licensed under **Apache-2.0** (derivative of `Qwen/Qwen3-4B`).
