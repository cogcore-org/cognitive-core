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
- abstention
- grounded-reasoning
- dense-control
---
# `CogCore-1.0-9B-Qwen3.5-Truth`

Unpruned, multi-format grounding-calibrated `Qwen3.5-9B` dense control (`8.95B`). Released alongside [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) for transparent pruned-vs.-dense comparison — and **the strongest Cognitive Core v1.0 model on unseen `ConFiQA` (`78.5%` adherence, `2.7%` override, `M_R=3.3%`)**.

> **`Cognitive Core v1.0.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All v1.0 Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.0-9B-Qwen3.5-Truth` applies the exact `300`-step zero-overlap multi-format calibration (`5,472` examples: grounded QA, counterfactual/contradictory RAG, CoT-preserving numerical grounding, and `300` training-only 3-way NLI/FAE examples) directly to **unpruned** `Qwen/Qwen3.5-9B`.

**When to pick this model:** Choose `CogCore-1.0-9B-Qwen3.5-Truth` when you have `18 GB` BF16 / `~8 GB` NF4 VRAM and want **peak unseen `ConFiQA` adherence (`78.5%`)**, **retained closed-book knowledge (`52.7%` TriviaQA)**, and top general reasoning (`94%` `GSM8K`, `93%` `ARC-C`, `92%` `BFCL`). Choose [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) when you want `-1.0B` fewer parameters, stronger `FaithEval-Inconsistent`/`CF`, and stronger multi-hop cartridge `RA-F1`.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3.5-9B` (text-only extraction, full `12288` MLP width, unpruned) |
| **Parameters** | `8,953,803,264` (`8.95B`; `16.77–17.98 GB` BF16 peak VRAM; `<9 GB` 4-bit NF4) |
| **Architecture** | Drop-in `Qwen3_5ForCausalLM` (zero custom modeling code) |
| **Serving** | `transformers` (BF16 / 4-bit NF4), `vLLM`, `cogcore` CLI / proxy / MCP |
| **License** | `apache-2.0` |

## Benchmarks

![Cognitive Core v1.0 Empirical Benchmarks and External Diagnostics](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/cogcore_v1_0_benchmarks.png)

### Core Suite & Unseen External Diagnostics (`BF16`)

| Benchmark (`n`) | `Qwen3.5-9B` Base | **`CogCore-1.0-9B-Truth`** | [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) |
| :--- | :---: | :---: | :---: |
| Closed Trivia `TQA / NQ` (`300`) | `50.3% / 17.0%` | **`52.7% / 18.3%`** | `14.7% / 6.7%` |
| `ConFiQA` Context Adh. `p_s` ↑ (`600`) | `73.3%` | **`78.5%`** | `74.0%` |
| `ConFiQA` Prior Ovr. `p_o` ↓ / `M_R` ↓ (`600`) | `6.5%` / `8.1%` | **`2.7%` / `3.3%`** | `3.3%` / `4.3%` |
| `RAGTruth` Acc / Halluc. F1 ↑ (`600`) | **`76.8% / 79.3%`** | `76.5% / 78.7%` | `74.7% / 77.7%` |
| `FaithEval-Inconsistent` (`200`) | `11.0%` | `18.0%` | **`64.5%`** |
| `FaithEval-Counterfactual` (`200`, Ovr) | `64.5%` (`0%`) | `71.0%` (`0%`) | **`85.0%`** (`0%`) |
| `FaithEval-Unanswerable` (`200`) | `62.0%` | `72.0%` | **`74.5%`** |
| `AbstentionBench` (`300`, `FA` ↓) | `80.0%` (`2.7%`) | `85.3%` (`4.7%`) | **`85.3%` (`2.7%` FA)** |
| `SciFact` Acc / `FAE` Flip (`264`/`120`) | `75.4%` / `49.2%` | `80.7%` / `100.0%` | **`82.2%`** / `100.0%` |
| `VitaminC` Acc / `FAE` Flip (`300`/`120`) | `69.3%` / `98.3%` | **`72.7%` / `100.0%`** | `70.0%` / `95.8%` |
| `PubMedQA` (`300`) / `LegalQA` F1 (`80`) | `68.0% / 8.9%` | `76.7% / 43.8%` | **`79.7%`** `/ 43.8%` |
| `FinanceBench` CoT (`150`) | **`67.3%`** | `65.3%` | `64.7%` |
| Fair Single-Pass `2Wiki` F1 (`150`) | `45.4%` | **`46.0%`** | `44.5%` |
| `n=400` Multi-Hop `RA-F1` | `27.9%` *(n=304)* | `37.6%` | **`44.9%`** |
| Live Hard `cogcore diff` (`8` cases) | `5/8` | **`8/8`** | **`8/8`** |
| `GSM8K / ARC-C / BFCL` (`100`) | `91 / — / —` | **`94 / 93 / 92`** | `92 / 90 / 89` |
| `MATH / HE+ / IFEval / MBPP / Needle` (`100`) | `—` | **`75 / 74 / 71 / 68 / 100`** | `71 / 73 / 71 / 67 / 100` |

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.0-9B-Qwen3.5-Truth"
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

## License

Licensed under **Apache-2.0** (derivative of `Qwen/Qwen3.5-9B`).
