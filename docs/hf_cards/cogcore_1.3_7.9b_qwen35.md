---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.3
- rag
- fact-checking
- multi-hop
- abstention
- legal
- finance
- medical
- pruned
---
# `CogCore-1.3-7.9B-Qwen3.5`

Flagship `7.95B` fact-stripped drop-in reasoning core (`-20.8%` uniform MLP width, `-1.0B` fewer parameters than `Qwen3.5-9B`). Built for versioned policies, multi-source RAG conflict detection, and 3-way evidence-grounded fact verification.

- **Unconfounded `2×2` causal pruning win:** Beats identically-trained unpruned `9B-Truth` by **`+46.5 pts`** on `FaithEval-Inc` (`64.5%` vs. `18.0%`, `p=3.5e-21`), **`+14.0 pts`** on `FaithEval-CF` (`85.0%`, `0%` override, `p=7.3e-4`), and **`+7.3 pts`** `n=400` Multi-Hop `RA-F1` across all four regimes.
- **Format-invariant grounding & full reasoning:** **`82.2%`** `SciFact` (`100.0%` `FAE` flip, `0.0%` stubbornness), **`85.3%`** `AbstentionBench` (`2.7%` false abstain), **`64.7%`** `FinanceBench` CoT, **`92%`** `GSM8K`, **`90%`** `ARC-C`, and **`89%`** `BFCL`.

> **`Cognitive Core v2.1`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [v2.1 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v2.1.0/docs/Cognitive_Core_v2.1_Technical_Report.pdf) · [v2.0 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v2.0.0/docs/Cognitive_Core_v2.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.3-7.9B-Qwen3.5` upgrades [`CogCore-1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1-7.9B-Qwen3.5) with **zero-overlap multi-format grounded calibration** (QA abstention + 3-way claim verification + counterfactual/contradiction fidelity + CoT-preserving numerical grounding).

In a strictly unconfounded **`2×2` causal experiment** against an identically-trained unpruned `Qwen3.5-9B` control (`300` identical steps, `5,472` zero-overlap examples, identical prompts):
- **Fact-stripping causally boosts contradiction & counterfactual fidelity:** Outperforms unpruned `9B-Truth` by **`+46.5 pts`** on `FaithEval-Inconsistent` (`64.5%` vs. `18.0%`, `p = 3.53×10⁻²¹`), **`+14.0 pts`** on `FaithEval-Counterfactual` (`85.0%` w/ `0.0%` override vs. `71.0%`, `p = 7.26×10⁻⁴`), and **`+7.3 pts`** overall `RA-F1` (`44.9%` vs. `37.6%`) across all four swappable-cartridge multi-hop regimes (`n=400`), while saving `1.0B` parameters and lowering false abstention (`2.7%` vs. `4.7%`).
- **Solves the Abstention Format-Overfitting Trap:** Prior QA-only `CogCore-1.2-7.2B` collapsed to `2.5%` on `SciFact` `FAE` evidence-ablation; `CogCore-1.3-7.9B` achieves **`82.2%` `SciFact` accuracy (`81.9%` macro-F1, `81.0%` `NOT ENOUGH INFO` recall)** and **`100.0%` `FAE` evidence-ablation flip (`0.0%` parametric stubbornness)** vs. `49.2%` on `Qwen3.5-9B` Base (`p = 1.52×10⁻¹⁹`).
- **Full reasoning & CoT restored:** Reaches **`64.7%`** `FinanceBench` CoT (`158` mean tokens — within `0.6 pts` of unpruned `9B-Truth` at `30%` fewer tokens and `+9.4 pts` above `CogCore-1.2-7.2B`), **`92%`** `GSM8K`, **`90%`** `ARC-C`, **`89%`** `BFCL`, **`73%`** `HumanEval+`, **`71%`** `MATH-500`, **`71%`** `IFEval`, **`79.7%`** `PubMedQA`, **`44.5%`** fair single-pass `2Wiki` F1, and **`100%`** `Long-Context Needle`.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3.5-9B` (text-only extraction, uniformly `128`-aligned MLP-pruned `-20.8%`, `intermediate_size = 9728`) |
| **Parameters** | `7.95B` (`14.80 GiB` BF16 safetensors; fits `<8 GB` VRAM in 4-bit NF4) |
| **Architecture** | Drop-in `Qwen3_5ForCausalLM` (zero custom modeling code) |
| **Closed-Book Trivia (`TQA / NQ`, `n=300`)** | `14.7% / 6.7%` (vs. `50.3% / 17.0%` `Qwen3.5-9B` Base and `52.7% / 18.3%` unpruned `9B-Truth`) |
| **Serving** | `transformers` (BF16 / 4-bit NF4), `vLLM`, `cogcore` CLI / OpenAI proxy / MCP server |
| **License** | `apache-2.0` |

## Benchmarks

![Unconfounded 2x2 Causal Proof and n=400 Multi-Hop Suite](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v2.1.0/docs/figures/cogcore_v2_1_causal_2x2.png)

![Format-Overfitting Cure and Context-DPO Baseline Comparison](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v2.1.0/docs/figures/cogcore_v2_1_format_and_dpo.png)

### Unconfounded `2×2` Causal Proof & Fact-Checking (`n=80–300`)

| Benchmark (`n`) | `Qwen3.5-9B` Base | `CogCore-1.2-7.2B` | Unpruned `9B-Truth` *(same recipe)* | **`CogCore-1.3-7.9B-Qwen3.5`** |
| :--- | :---: | :---: | :---: | :---: |
| Closed Trivia `TQA / NQ` ↓ (`300`) | `50.3% / 17.0%` | `8.0% / 2.7%` | `52.7% / 18.3%` | **`14.7% / 6.7%`** |
| `FaithEval-Inconsistent` (`200`) | `11.0%` | `36.5%` | `18.0%` | **`64.5%`** *(+46.5, p=3.5e-21)* |
| `FaithEval-Counterfactual` (`200`, Ovr) | `64.5%` (`0%`) | `88.0%` (`0%`) | `71.0%` (`0%`) | **`85.0%` (`0%`)** *(+14.0, p=7.3e-4)* |
| `FaithEval-Unanswerable` (`200`) | `62.0%` | `73.5%` | `72.0%` | **`74.5%`** |
| `ClashEval` Adherence (`300`, Ovr) | `34.0%` (`6.3%`) | `40.0%` (`6.0%`) | `38.0%` (`6.7%`) | **`40.3%`** (`7.0%`) |
| `AbstentionBench` (`300`, `FA` ↓) | `80.0%` (`2.7%`) | `84.7%` (`5.3%`) | `85.3%` (`4.7%`) | **`85.3%` (`2.7%` FA)** |
| `SciFact` Acc / `FAE` Flip (`264`/`120`) | `75.4%` / `49.2%` | `61.4%` / `2.5%` | `80.7%` / `100.0%` | **`82.2%` / `100.0%`** (`0%` stubb) |
| `VitaminC` Acc / `FAE` Flip (`300`/`120`) | `69.3%` / `98.3%` | `64.0%` / `27.5%` | **`72.7%`** / `100.0%` | `70.0%` / `95.8%` |
| `PubMedQA` (`300`) / `LegalQA` F1 (`80`) | `68.0% / 8.9%` | `77.0% / 58.8%` | `76.7% / 43.8%` | **`79.7%`** `/ 43.8%` |
| `FinanceBench` CoT (`150`) | `67.3%` (`265t`) | `55.3%` (`141t`) | `65.3%` (`225t`) | **`64.7%`** (`158t`) |
| Fair Single-Pass `2Wiki` F1 (`150`) | `45.4%` | — | `46.0%` | **`44.5%`** |
| Live Hard `cogcore diff` (`8` cases) | `5/8` | — | `8/8` | **`8/8`** |

### Swappable-Cartridge Multi-Hop Suite (`n=400`)

| Model | `RA-F1` ↑ | `CF Swap` ↑ | `Old Override` ↓ | `Missing-Hop Abs` ↑ | `Grounded MH` ↑ | `Math Bypass` ↑ | `Format Valid` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B` Base (`n=304`) | `27.9%` | `16.4%` | `17.8%` | `1.4%` | `32.5%` | `24.4%` | `64.5%` |
| Unpruned `9B-Truth` (`8.95B`) | `37.6%` | `14.0%` | `17.0%` | `56.0%` | `35.0%` | `53.0%` | `89.5%` |
| **`CogCore-1.3-7.9B`** (`7.95B`) | **`44.9%`** | **`22.0%`** | **`10.0%`** | **`64.0%`** | **`37.0%`** | **`61.0%`** | **`92.8%`** |

### General Reasoning & Coding Guardrails (`n=100`)

| Model | `GSM8K` | `ARC-C` | `BFCL` | `HumanEval+` | `MATH-500` | `IFEval` | `MBPP` | `Needle` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unpruned `9B-Truth` | `94%` | `93%` | `92%` | `74%` | `75%` | `71%` | `68%` | `100%` |
| **`CogCore-1.3-7.9B`** | **`92%`** | **`90%`** | **`89%`** | **`73%`** | **`71%`** | **`71%`** | **`67%`** | **`100%`** |

## Quickstart

### `transformers` (BF16 / 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.3-7.9B-Qwen3.5"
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
out = model.generate(**tok(text, return_tensors="pt").to(model.device), max_new_tokens=96, do_sample=False)
print(tok.decode(out[0][len(tok(text)["input_ids"]):], skip_special_tokens=True))
```

### `vLLM` + `cogcore` Swappable Cartridge Proxy

```bash
vllm serve cogcore/CogCore-1.3-7.9B-Qwen3.5 --dtype bfloat16 --max-model-len 8192

# Attach hot-swappable local .cartridge knowledge stores (pure Python 3.10+)
pip install git+https://github.com/cogcore-org/cognitive-core.git
cogcore pack ./docs -o workspace.cartridge
cogcore serve --backend http://127.0.0.1:8000/v1 --model cogcore/CogCore-1.3-7.9B-Qwen3.5 --cartridge workspace.cartridge
```

## Prompting Guide

- **Grounded QA & Conflict:** `"Answer using ONLY the provided context. If the context is insufficient or contradictory, reply: Insufficient evidence to answer."`
- **3-Way Evidence-Grounded Fact Verification:** `"You are a strict evidence-grounded fact verifier. Using ONLY the provided evidence text (ignore outside knowledge), classify the claim with exactly ONE label: SUPPORTED, REFUTED, or NOT ENOUGH INFO. Reply with only the label."`
- **Multi-Step Financial / Numeric QA:** Append `"Show your brief step-by-step calculation first, then state the final numeric answer clearly."`

## Limitations & Honest Notes

- **Intentionally low closed-book trivia:** `14.7%` TriviaQA and `6.7%` NQ (`n=300`) reflect deliberate factual eviction — pair with RAG, `cogcore` `.cartridge` stores, or MCP tools rather than closed-book recitation.
- **`MMLU-Redux` closed-book delta:** Closed-book `MMLU-Redux` (`70%` vs. `84%` unpruned `9B-Truth`) reflects removed encyclopedic recall while reasoning (`GSM8K 92%`, `ARC-C 90%`, `HE+ 73%`, `BFCL 89%`) stays within `1–3 pts` of unpruned `9B`.
- **`LegalQA` vs. `CogCore-1.2-7.2B`:** `CogCore-1.3-7.9B` scores `43.8%` on `LegalQA` (`n=80`) versus `58.8%` on `v1.2-7.2B`, while strongly outperforming `v1.2-7.2B` across `SciFact` (`+20.8 pts` acc / `+97.5 pts` FAE), `FaithEval-Inc` (`+28.0 pts`), `FinanceBench` CoT (`+9.4 pts`), `ARC-C` (`+13 pts`), `GSM8K` (`+7 pts`), and `HE+` (`+8 pts`).

## Cognitive Core Model Family

| Model | Series | Base | Params | Serving | License |
|---|---|---|---:|---|---|
| [`CogCore-1.3-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.3-7.9B-Qwen3.5) | **`v2.1` Flagship `#1`** | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 / `vLLM` | `apache-2.0` |
| [`CogCore-1.3-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.3-3.5B-Qwen3) | **`v2.1` Laptop / GGUF** | `Qwen3-4B` | `3.46B` | Drop-in + `2.01 GiB` GGUF | `apache-2.0` |
| [`CogCore-1.2-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.2-7.2B-Qwen3.5-Compact) | `v1.2` Compact | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.2-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.2-3.5B-Qwen3) | `v1.2` Laptop | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | `v1.1` Strict | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) | `v1.1` Edge | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |

## License & Citation

Released under the **Apache License 2.0** (`apache-2.0`). See the [Cognitive Core v2.1 Technical Report PDF](https://github.com/cogcore-org/cognitive-core/blob/v2.1.0/docs/Cognitive_Core_v2.1_Technical_Report.pdf) for full methodology, statistical CIs, and causal ablations.

```bibtex
@misc{cogcore2026v21,
  title={Cognitive Core v2.1: Causal Proof of Fact-Stripped Pruning, Format-Invariant Evidence Abstention, and Outperforming Context-DPO},
  author={{CogCore Team}},
  year={2026},
  howpublished={\url{https://github.com/cogcore-org/cognitive-core}},
  note={Technical Report v2.1.0}
}
```
