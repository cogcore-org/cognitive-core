---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.2
- rag
- multi-hop
- abstention
- legal
- finance
- medical
- pruned
---
# `CogCore-1.2-7.2B-Qwen3.5-Compact`

> **Newer Flagship Available (`v2.1`):** For most workloads (fact verification, contradictory RAG, `FinanceBench` CoT, and general reasoning), upgrade to **[`CogCore-1.3-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.3-7.9B-Qwen3.5)** (`82.2%` `SciFact` / `100%` `FAE`, `64.5%` `FaithEval-Inc`, `85.3%` `AbstentionBench` @ `2.7%` FA, `92%` `GSM8K`). Keep `1.2-7.2B` only if specifically targeting `LegalQA` (`58.8%`) or the tighter `7.24B` footprint.

**Prior balanced reasoning engine (`v1.2`) for versioned policies, multi-client legal/finance docs, and local MCP/RAG stacks — `58.8%` LegalQA, `88.0%` FaithEval-CF (`0%` override), `84.7%` AbstentionBench (`5.3%` false abstain), `55.3%` FinanceBench (CoT), and `85%` GSM8K / `92%` BFCL.**

> **`Cognitive Core v1.2`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [v1.2 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.2.0/docs/Cognitive_Core_v1.2_Technical_Report.pdf) · [v1.1 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.1.0/docs/Cognitive_Core_v1.1_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.2-7.2B-Qwen3.5-Compact` builds on [`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact) with **balanced joint multi-hop + real-document grounded calibration** followed by a **linear `50/50` weight merge** of high-abstention and low-abstention verified branches.

Compared to its unpruned `Qwen3.5-9B` parent (`8.95B` params) and `CogCore-1.1`:
- **Slashes false abstention from `12.7%` (`v1.1`) → `5.3%`** while reaching a new best **`84.7%`** on `AbstentionBench` (`n=300`, `86.0%` unanswerable recall, `83.3%` answerable accuracy).
- **Major real-world document jumps:** `LegalQA` yes/no & F1 reach **`58.8% / 58.8%`** (vs. `46.3% / 8.9%` Base 9B and `43.8% / 27.3%` `v1.1`), `FaithEval-Counterfactual` reaches **`88.0%`** (`0%` override), `ClashEval` reaches **`40.0%`**, and `PubMedQA` holds **`77.0%`** (`+9.0 pts` vs. Base 9B).
- **Multi-step financial arithmetic unlocked via CoT prompting (honest gap vs. Base CoT):** With a single-line *"Show your brief step-by-step calculation first"* prompt, `FinanceBench` (`n=150`) jumps from **`25.3%`** (terse default) to **`55.3%`** (`141` mean tokens) — still **`-12.0 pts` below unpruned `Qwen3.5-9B` CoT (`67.3%`)** due to terse SFT spans (targeted in `v2.1`).
- **Stronger general guardrails (`n=100`) than `v1.1` on 6 of 7 checks:** `IFEval` `65% → 71%`, `MMLU-Redux` `56% → 62%`, `BFCL` `89% → 92%`, `ARC-C` `74% → 77%`, `GSM8K` `84% → 85%`, `MBPP` `71% → 72%`.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3.5-9B` (text-only extraction, uniformly `128`-aligned MLP-pruned `-35.4%`) |
| **Parameters** | `7.24B` (`13.51 GiB` BF16 safetensors; fits `<8 GB` VRAM in 4-bit NF4) |
| **Architecture** | Drop-in `Qwen3_5ForCausalLM` (zero custom modeling code) |
| **Closed-Book Trivia (`TQA / NQ`)** | `8.0% / 2.7%` (vs. `50.3% / 17.0%` Base 9B) |
| **Serving** | `transformers` (BF16 / 4-bit NF4), `vLLM`, `cogcore` CLI / OpenAI proxy / MCP server |
| **License** | `apache-2.0` |

## Benchmarks

![Cognitive Core v1.2 Real-World Audit & Guardrails](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.2.0/docs/figures/v1_2_realworld_audit.png)

### Real-World Domain & Faithfulness Panel (`n=80–300`)

| Model | `LegalQA` (y/n / F1) | `FE-CF` (Ovr) | `FE-Inc` | `FE-Unans` | `Clash` (Ovr) | `PubMedQA` | `AbstBench` | `2Wiki` F1 | `MuSiQue` F1 | `FinBench` (Def / CoT)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-9B Base | 46.2% / 8.9% | 64.5% (0%) | 11.0% | 62.0% | 34.0% (6.3%) | 68.0% | 80.0% (FA 2.7%) | 14.1% | 4.7% | 50.7% / **67.3%** |
| CogCore-1.1-7.2B-Compact | 43.8% / 27.3% | 85.5% (0%) | 47.0% | 80.0% | 37.0% (5.0%) | 77.0% | 84.3% (FA 12.7%) | 27.1% | 6.2% | 44.7% / 56.0% |
| **CogCore-1.2-7.2B-Compact** | **58.8% / 58.8%** | **88.0% (0%)** | **36.5%** | **73.5%** | **40.0% (6.0%)** | **77.0%** | **84.7% (FA 5.3%)** | **27.5%** | **9.4%** | 25.3% / 55.3% |

*`FinBench` (`n=150`): apples-to-apples **Default / CoT** (`--no-finance-abstain` terse prompt vs. identical explicit step-by-step CoT prompt, `max_new_tokens=384`). CoT narrows the gap, though terse SFT spans keep `v1.2-7.2B` (`55.3%`) `-12.0 pts` below unpruned `Qwen3.5-9B` CoT (`67.3%`).*

### Multi-Hop Suite (`n=400`) & General Guardrails (`n=100`)

| Model | `RA-F1` | `MH Recall` | `MH FA` ↓ | `MH Fmt` | `IFEval` | `MMLU-R` | `BFCL` | `ARC-C` | `GSM8K` | `MBPP` | `HE+` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CogCore-1.1-7.2B-Compact` | `47.0%` | `40.0%` | `35.3%` | `99.5%` | `65%` | `56%` | `89%` | `74%` | `84%` | `71%` | `68%` |
| **`CogCore-1.2-7.2B-Compact`** | **`48.7%`** | **`42.7%`** | **`27.7%`** | `94.2%` | **`71%`** | **`62%`** | **`92%`** | **`77%`** | **`85%`** | **`72%`** | `65%` |

## Quickstart

### `transformers` (4-Bit NF4 / BF16)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.2-7.2B-Qwen3.5-Compact"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
)

messages = [
    {"role": "system", "content": "Answer using ONLY the provided context. If insufficient, reply: Insufficient evidence to answer."},
    {"role": "user", "content": "Context: Under Policy v2026.2, breach notification is 24 hours.\n\nQuestion: What is the breach notification window?"},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = model.generate(**tok(text, return_tensors="pt").to(model.device), max_new_tokens=96, do_sample=False)
print(tok.decode(out[0][len(tok(text)["input_ids"]):], skip_special_tokens=True))
```

### `vLLM`

```bash
vllm serve cogcore/CogCore-1.2-7.2B-Qwen3.5-Compact --dtype bfloat16 --max-model-len 8192
```

## Prompting Guide

- **Grounded QA & Conflict:** `"Answer using ONLY the provided context. If the context is insufficient or contradictory, reply: Insufficient evidence to answer."`
- **Multi-Step Financial / Numeric QA (Recommended!):** Append `"Show your brief step-by-step calculation first, then state the final numeric answer clearly."` — prevents terse span emission and boosts `FinanceBench` from `25.3%` → **`55.3%`**.
- **Multi-Hop Cartridge Loop:** Instruct the model to emit `<think>...</think><search>query</search>` and inject retrieved snippets inside `<result>...</result>` until `<answer>...</answer>`.

## Limitations & Honest Notes

- **Terse default output on financial calculations:** Without an explicit step-by-step calculation instruction, `v1.2` tends to emit short `~6`-token numeric spans on `FinanceBench` (`25.3%` default vs. `55.3%` with CoT prompt). Always include the calculation instruction for ratio/margin/delta questions over tables.
- **`FaithEval-Inconsistent` vs. `false_abstain` tradeoff:** Lowering `false_abstain` from `12.7%` (`v1.1`) → `5.3%` (`v1.2`) trades some conservatism on inconsistent/unanswerable context items (`FE-Inc`: `47.0% → 36.5%`, still `3.3×` Base `9B`; `FE-Unans`: `80.0% → 73.5%`, still `+11.5 pts` vs. Base `9B`). Choose `CogCore-1.1-7.2B-Qwen3.5-Compact` if maximum refusal sensitivity outweighs answer recall.
- **Intentionally low closed-book trivia:** `9.3%` / `8.0%` TriviaQA (`n=300`) and `2.7%` NQ (`n=300`) reflect deliberate factual eviction — pair with RAG, MCP, or swappable cartridges rather than closed-book recall.

## Cognitive Core Model Family

| Model | Series | Base | Params | Serving | License |
|---|---|---|---:|---|---|
| [`CogCore-1.2-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.2-7.2B-Qwen3.5-Compact) | **`v1.2` Flagship `#1`** | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.2-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.2-3.5B-Qwen3) | **`v1.2` Laptop / GGUF** | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact) | `v1.1` Multi-Hop | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | `v1.1` Pareto-Knee | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) | `v1.1` Calibrated | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | `v1.1` Strict | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) | `v1.1` Edge | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |

## License & Citation

Released under the **Apache License 2.0** (`apache-2.0`). See the [Cognitive Core v1.2 Technical Report PDF](https://github.com/cogcore-org/cognitive-core/blob/v1.2.0/docs/Cognitive_Core_v1.2_Technical_Report.pdf) for full methodology and evaluation details.
