---
license: apache-2.0
base_model: Qwen/Qwen3-4B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.3
- gguf
- llama-cpp
- ollama
- rag
- fact-checking
- multi-hop
- abstention
- pruned
---
# `CogCore-1.3-3.5B-Qwen3`

Compact `3.46B` laptop-ready drop-in reasoning core with a bundled **`2.01 GiB` `Q4_K_M` GGUF** (`243.6 t/s` generation on RTX 4090 `llama-cli`). Runs locally via `Ollama`, `llama.cpp`, `vLLM`, or `transformers`.

- **Causal pruning win & `v1.2` recovery:** Beats identically-trained unpruned `4B-Truth` by **`+25.0 pts`** on `FaithEval-Inc` (`p=3.6e-8`), restores `FinanceBench` CoT **`44.0% → 60.0%`**, cuts `CAS` `N=100` bleed **`16.7% → 6.7%`**, and hits **`8/8`** on live `cogcore diff`.
- **Beats external ACL 2025 `Context-DPO`:** Cuts false abstention **`17.3% → 6.7%`** (`p=4.5e-3`), preserves **`61%` `MBPP`** (vs. `40%`, `p=3.0e-3`), and hits **`100.0%` `SciFact` `FAE` flip** with **`89%` `BFCL`**.

> **`Cognitive Core v2.1`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [v2.1 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v2.1.0/docs/Cognitive_Core_v2.1_Technical_Report.pdf) · [v2.0 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v2.0.0/docs/Cognitive_Core_v2.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.3-3.5B-Qwen3` upgrades [`CogCore-1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1-3.5B-Qwen3) directly with **zero-overlap multi-format grounded calibration** (avoiding the terse-span CoT collapse and `CAS` bleed regression of `v1.2-3.5B`), shipping both BF16 `safetensors` and a verified **`2.01 GiB` `Q4_K_M.gguf`** ready for `Ollama` and `llama.cpp`.

Compared to unpruned `Qwen3-4B` (`4.02B`), an identically-trained unpruned `4B-Truth` control, and the external ACL 2025 **`Context-DPO 4B`** baseline:
- **Replicates the causal pruning effect at `4B → 3.5B`:** Beats unpruned `4B-Truth` by **`+25.0 pts`** on `FaithEval-Inconsistent` (`41.5%` vs. `16.5%`, `p = 3.60×10⁻⁸`), **`+5.0 pts`** on `FaithEval-Unanswerable` (`62.0%` vs. `57.0%`), **`+11.0 pts`** on `n=400` Multi-Hop Missing-Hop Abstention (`69.0%` vs. `58.0%`, lower override `13%` vs. `16%`), and cuts `CAS` `N=100` cross-domain bleed from `16.7%` (`v1.2`) and `13.3%` (`4B` Base) down to **`6.7%`** (`0.0%` bleed at `N=30`, `97.5%` recall, `100.0%` CF flip, `0.0%` old leak).
- **Beats ACL 2025 `Context-DPO 4B` without over-refusal or coding collapse:** Cuts `AbstentionBench` false abstention **`17.3% → 6.7%`** (`p = 4.50×10⁻³`), preserves **`61%` `MBPP`** (vs. `40%` on `Context-DPO`, `p = 2.98×10⁻³`), lifts `FaithEval-CF` **`65.0% → 71.5%`** (`0%` override), `PubMedQA` **`65.3% → 75.3%`**, `LegalQA` F1 **`26.7% → 38.8%`**, `IFEval` **`64% → 71%`**, and fair single-pass `2Wiki` F1 **`27.7% → 32.1%`**.
- **Restores `FinanceBench` CoT & general reasoning:** Jumps **`+16.0 pts`** over `v1.2-3.5B` on `FinanceBench` CoT (`44.0% → 60.0%`), while holding **`89%` `BFCL`**, **`83%` `GSM8K`**, **`77%` `ARC-C`**, **`71%` `IFEval`**, **`63%` `HumanEval+`**, **`60%` `MATH-500`**, and **`100%` `Long-Context Needle`**.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (uniformly `128`-aligned MLP-pruned `-21.1%`, `intermediate_size = 7680`) |
| **Parameters** | `3.46B` (`6.44 GiB` BF16 safetensors; **`2.01 GiB` `Q4_K_M.gguf`**) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (pure GQA, native `Ollama` & `llama.cpp` support) |
| **Closed-Book Trivia (`TQA / NQ`, `n=300`)** | `6.7% / 2.7%` (vs. `30.3% / 10.0%` `Qwen3-4B` Base and `33.3% / 12.7%` unpruned `4B-Truth`) |
| **Serving** | `Ollama`, `llama.cpp` (`Q4_K_M.gguf`), `transformers`, `vLLM`, `cogcore` CLI / MCP |
| **License** | `apache-2.0` |

## Benchmarks

![Format-Overfitting Cure and Context-DPO Baseline Comparison](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v2.1.0/docs/figures/cogcore_v2_1_format_and_dpo.png)

### `4B → 3.5B` Grounding, Fact-Checking & External `Context-DPO` Comparison (`n=80–300`)

| Benchmark (`n`) | `Qwen3-4B` Base | `Context-DPO 4B` *(ACL 2025)* | Unpruned `4B-Truth` | `CogCore-1.2-3.5B` | **`CogCore-1.3-3.5B-Qwen3`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Closed Trivia `TQA / NQ` ↓ (`300`) | `30.3% / 10.0%` | `30.3% / 10.0%` | `33.3% / 12.7%` | `7.0% / 2.3%` | **`6.7% / 2.7%`** |
| `FaithEval-Inconsistent` (`200`) | `10.5%` | `48.5%` | `16.5%` | `31.5%` | **`41.5%`** *(+25.0 vs Truth, p=3.6e-8)* |
| `FaithEval-Counterfactual` (`200`, Ovr) | `67.5%` (`0%`) | `65.0%` (`0%`) | `73.5%` (`0%`) | `75.0%` (`0%`) | **`71.5%` (`0%`)** *(+6.5 vs DPO)* |
| `FaithEval-Unanswerable` (`200`) | `44.0%` | `82.0%` | `57.0%` | `59.0%` | **`62.0%`** *(+5.0 vs Truth)* |
| `ClashEval` Prior Override ↓ (`300`) | `10.3%` | `8.7%` | `8.3%` | `7.7%` | **`6.7%`** *(lowest at 3.5B/4B)* |
| `AbstentionBench` (`300`, `FA` ↓) | `64.7%` (`0.7%`) | `81.7%` (**`17.3%` FA**) | `74.0%` (`3.3%`) | `67.3%` (`5.3%`) | **`75.0%` (`6.7%` FA)** |
| `CAS s=10 N=100` Recall / Bleed ↓ | `100% / 13.3%` | — | `97.5% / 10.0%` | `100% / 16.7%` | **`97.5% / 6.7%`** (`0%` N=30 bleed) |
| `SciFact` Acc / `FAE` Flip (`264`/`120`) | `75.4%` / `99.2%` | `72.4%` / `100.0%` | `76.5%` / `100.0%` | `70.1%` / `100.0%` | **`71.6%` / `100.0%`** (`0%` stubb) |
| `FinanceBench` CoT (`150`) | `66.7%` | `66.7%` | `64.0%` | `44.0%` | **`60.0%`** *(+16.0 vs v1.2)* |
| `PubMedQA` (`300`) / `LegalQA` F1 (`80`) | `29.0% / 14.6%` | `65.3% / 26.7%` | `74.3% / 47.5%` | `76.3% / 40.0%` | **`75.3% / 38.8%`** |
| Fair Single-Pass `2Wiki` F1 (`150`) | `19.4%` | `27.7%` | `41.0%` | — | **`32.1%`** *(+12.7 vs Base)* |
| Live Hard `cogcore diff` (`8` cases) | `7/8` | — | `7/8` | — | **`8/8`** |
| Guardrails `GSM8K / MBPP / IFEval / BFCL` | `89 / 67 / 66 / 72` | `90 / 40 / 64 / —` | `89 / 65 / 67 / —` | `72 / — / — / —` | **`83 / 61 / 71 / 89`** |

*Full extra guardrails (`n=100`) on `CogCore-1.3-3.5B-Qwen3`: `ARC-C 77%`, `HumanEval+ 63%`, `MATH-500 60%`, `MMLU-Redux 54%`, `Long-Context Needle 100%`; `n=400` Multi-Hop: `43.3%` `RA-F1`, `69.0%` missing-hop abstention, `13.0%` prior override, `97.0%` format validity.*

## Quickstart

### `Ollama` (Recommended — 1 Command)

```bash
ollama run hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M
```

### `llama.cpp` (Native `2.01 GiB` `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1.3-3.5B-Qwen3 cogcore-1.3-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.3-3.5b-qwen3-q4_k_m.gguf -p "Context: Acme's 2026 retention window is 90 days.
Question: What is Acme's 2026 retention window?
Answer:" -n 64 --temp 0 -st
```

### `transformers` / `vLLM` / `cogcore` CLI

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "cogcore/CogCore-1.3-3.5B-Qwen3"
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
vllm serve cogcore/CogCore-1.3-3.5B-Qwen3 --dtype bfloat16 --max-model-len 8192

# Side-by-side strict-RAG + FAE diff against unpruned Qwen3-4B (pure Python 3.10+)
pip install git+https://github.com/cogcore-org/cognitive-core.git
ollama pull qwen3:4b && ollama pull hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M
cogcore diff
```

## Prompting Guide

- **Grounded QA & Conflict:** `"Answer using ONLY the provided context. If the context is insufficient or contradictory, reply: Insufficient evidence to answer."`
- **3-Way Evidence-Grounded Fact Verification:** `"You are a strict evidence-grounded fact verifier. Using ONLY the provided evidence text (ignore outside knowledge), classify the claim with exactly ONE label: SUPPORTED, REFUTED, or NOT ENOUGH INFO. Reply with only the label."`
- **Multi-Step Numeric / Financial QA:** Append `"Show your brief step-by-step calculation first, then state the final numeric answer clearly."`

## Limitations & Honest Notes

- **`3.5B` vs. `7.9B` capacity:** For heavy multi-document synthesis, biomedical/scientific fact-checking (`82.2%` vs. `71.6%` `SciFact`), or financial table arithmetic (`64.7%` vs. `60.0%`), choose [`CogCore-1.3-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.3-7.9B-Qwen3.5) when GPU VRAM allows.
- **`VitaminC` subtle-edit accuracy:** Reaches `99.2%` `FAE` evidence flip (`0.0%` stubbornness), while standard `VitaminC` 3-way accuracy (`59.3%`) reflects the smaller `3.5B` backbone's nuance ceiling (`70.0%` on `CogCore-1.3-7.9B`).
- **Intentionally low closed-book trivia:** `6.7%` TriviaQA / `2.7%` NQ (`n=300`) — always pair with `.cartridge` RAG, MCP tools, or `.kvcart` shards.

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

Released under the **Apache License 2.0** (`apache-2.0`). See the [Cognitive Core v2.1 Technical Report PDF](https://github.com/cogcore-org/cognitive-core/blob/v2.1.0/docs/Cognitive_Core_v2.1_Technical_Report.pdf) for full methodology and evaluation details.

```bibtex
@misc{cogcore2026v21,
  title={Cognitive Core v2.1: Causal Proof of Fact-Stripped Pruning, Format-Invariant Evidence Abstention, and Outperforming Context-DPO},
  author={{CogCore Team}},
  year={2026},
  howpublished={\url{https://github.com/cogcore-org/cognitive-core}},
  note={Technical Report v2.1.0}
}
```
