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
- rag
- fact-checking
- abstention
- grounded-reasoning
- dense-control
---
# `CogCore-1.0-4B-Qwen3-Truth`

Unpruned, multi-format grounding-calibrated `Qwen3-4B` dense control (`4.02B`). Released alongside [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) for transparent pruned-vs.-dense comparison — leading the `4B` family on **`ConFiQA` adherence (`71.0%`)**, **`FaithEval-CF` (`73.5%`)**, **`SciFact` (`76.5%`, `100%` `FAE`)**, **`LegalQA` F1 (`47.5%`)**, and **fair single-pass `2Wiki` F1 (`41.0%`)**.

> **`Cognitive Core v1.0.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All v1.0 Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.0-4B-Qwen3-Truth` applies the exact `300`-step zero-overlap multi-format calibration directly to untouched `Qwen/Qwen3-4B`.

**When to pick this model:** Choose `CogCore-1.0-4B-Qwen3-Truth` if you want retained parametric knowledge (`33.3%` TriviaQA), strong `LegalQA` (`47.5%`), and top `4B` `2Wiki` / `ConFiQA` adherence (`71.0%`). Choose [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) for a ready-to-run `2.01 GiB` `Q4_K_M` GGUF with `3×` lower `ConFiQA` prior override (`2.3%` vs. `6.0%`), higher `FaithEval-Inc` (`41.5%` vs. `16.5%`), and `8/8` live `cogcore diff`.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (full `9728` MLP width, unpruned) |
| **Parameters** | `4,022,468,096` (`4.02B`; `7.61 GB` BF16 peak VRAM) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (zero custom modeling code) |
| **Serving** | `transformers` (BF16 / 4-bit NF4), `vLLM` |
| **License** | `apache-2.0` |

## Benchmarks

![Format-Invariant Evidence Grounding and Context-DPO Comparison](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0/docs/figures/cogcore_v1_0_format_and_dpo.png)

### Core Suite & Unseen External Diagnostics (`BF16`)

| Benchmark (`n`) | `Qwen3-4B` Base | `Context-DPO 4B` | **`CogCore-1.0-4B-Truth`** | [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) |
| :--- | :---: | :---: | :---: | :---: |
| Closed Trivia `TQA / NQ` (`300`) | `30.3% / 10.0%` | `30.3% / 10.0%` | **`33.3% / 12.7%`** | `6.7% / 2.7%` |
| `ConFiQA` Context Adh. `p_s` ↑ (`600`) | `67.3%` | `69.7%` | **`71.0%`** | `67.3%` |
| `ConFiQA` Prior Ovr. `p_o` ↓ / `M_R` ↓ (`600`) | `9.8%` / `12.7%` | `7.3%` / `9.5%` | `6.0%` / `7.8%` | **`2.3%` / `3.4%`** |
| `RAGTruth` Acc / Halluc. F1 ↑ (`600`) | `70.5% / 67.6%` | **`74.2% / 75.4%`** | `71.2% / 66.9%` | `68.5% / 63.3%` |
| `FaithEval-Inconsistent` (`200`) | `10.5%` | **`48.5%`** | `16.5%` | `41.5%` |
| `FaithEval-Counterfactual` (`200`, Ovr) | `67.5%` (`0%`) | `65.0%` (`0%`) | **`73.5%`** (`0%`) | `71.5%` (`0%`) |
| `AbstentionBench` (`300`, `FA` ↓) | `64.7%` (`0.7%`) | `81.7%` (**`17.3%` FA**) | `74.0%` (**`3.3%` FA**) | `75.0%` (`6.7%` FA) |
| `SciFact` Acc / `FAE` Flip (`264`/`120`) | `75.4%` / `99.2%` | `72.4%` / `100.0%` | **`76.5%` / `100.0%`** | `71.6%` / `100.0%` |
| `PubMedQA` (`300`) / `LegalQA` F1 (`80`) | `29.0% / 14.6%` | `65.3% / 26.7%` | `74.3% /` **`47.5%`** | **`75.3%`** `/ 38.8%` |
| `FinanceBench` CoT (`150`) | **`66.7%`** | **`66.7%`** | `64.0%` | `60.0%` |
| Fair Single-Pass `2Wiki` F1 (`150`) | `19.4%` | `27.7%` | **`41.0%`** | `32.1%` |
| `n=400` Multi-Hop `RA-F1` | `30.0%` | `—` | **`44.6%`** | `43.3%` |
| `GSM8K / MBPP / IFEval` (`100`) | `89 / 67 / 66` | `90 /` **`40`** `/ 64` | **`89 / 65 / 67`** | `83 / 61 /` **`71`** |

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "cogcore/CogCore-1.0-4B-Qwen3-Truth"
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

## License

Licensed under **Apache-2.0** (derivative of `Qwen/Qwen3-4B`).
