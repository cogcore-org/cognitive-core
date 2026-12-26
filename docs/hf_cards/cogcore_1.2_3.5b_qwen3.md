---
license: apache-2.0
base_model: Qwen/Qwen3-4B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.2
- gguf
- llama-cpp
- rag
- multi-hop
- abstention
- legal
- medical
- pruned
---
# `CogCore-1.2-3.5B-Qwen3`

> **Newer Flagship Available (`v2.1`):** Upgrade to **[`CogCore-1.3-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.3-3.5B-Qwen3)** (`2.01 GiB` GGUF) for `+16.0 pts` higher `FinanceBench` CoT (`60.0%`), `2.5×` lower `CAS` `N=100` bleed (`6.7%` vs `16.7%`), `75.0%` `AbstentionBench`, `89%` `BFCL`, and `8/8` live `cogcore diff`.

**Prior compact `3.46B` laptop-ready reasoning engine (`v1.2`) with bundled `2.01 GiB` `Q4_K_M` GGUF — `19.7%` `2Wiki` EM, `76.3%` `PubMedQA` (`+47.3 pts`), `75.0%` `FaithEval-CF` (`0%` override), `5.3%` false abstain, and `40.0%` `LegalQA` F1.**

> **`Cognitive Core v1.2`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [v1.2 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.2.0/docs/Cognitive_Core_v1.2_Technical_Report.pdf) · [v1.1 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.1.0/docs/Cognitive_Core_v1.1_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.2-3.5B-Qwen3` upgrades [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) via balanced joint multi-hop + real-document grounded calibration and linear `50/50` weight merging, shipping both BF16 `safetensors` and a verified **`2.01 GiB` `Q4_K_M.gguf`** (`107.8 t/s` prompt / `17.2 t/s` generation on CPU `llama-cli`).

Relative to unpruned `Qwen3-4B` (`4.02B`) and `CogCore-1.1-3.5B-Qwen3-Cal`:
- **Lifts grounded multi-hop & domain accuracy:** `2Wiki` rises `0.0% → 16.3% → 19.7%` EM (`21.5%` F1), `LegalQA` F1 rises `13.3% → 40.0%`, `ClashEval` rises `33.7% → 34.7% → 38.3%` (prior override down `10.3% → 7.7%`), and `PubMedQA` holds **`76.3%`** (`+47.3 pts` vs. Base 4B!).
- **Calibrated abstention:** Cuts `AbstentionBench` `false_abstain` from `9.3%` (`v1.1`) → **`5.3%`** and boosts answerable accuracy `72.0% → 80.0%`.
- **Stronger multi-hop loop:** `RA-F1` improves `44.0% → 46.0%` (`n=400`, balanced 4 regimes).

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (uniformly `128`-aligned MLP-pruned `-21.1%`) |
| **Parameters** | `3.46B` (`6.45 GiB` BF16 safetensors; **`2.01 GiB` `Q4_K_M.gguf`**) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (pure GQA, native `llama.cpp` & `Ollama` support) |
| **Closed-Book Trivia (`TQA / NQ`)** | `7.0% / 2.3%` (vs. `30.3% / 10.0%` Base 4B) |
| **Serving** | `llama.cpp` (`Q4_K_M.gguf`), `Ollama`, `transformers`, `vLLM`, `cogcore` CLI / MCP |
| **License** | `apache-2.0` |

## Benchmarks

![Disk-Paged CAS .kvcart Scaling & Real Long-Doc Benchmark](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.2.0/docs/figures/v1_2_cas_and_longdoc.png)

### Real-World Domain & Faithfulness Panel (`n=80–300`)

| Model | `LegalQA` (y/n / F1) | `FE-CF` (Ovr) | `FE-Inc` | `FE-Unans` | `Clash` (Ovr) | `PubMedQA` | `AbstBench` | `2Wiki` F1† | `MuSiQue` F1† | `FinBench` (Def / CoT)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-4B Base | 57.5% / 14.6% | 67.5% (0%) | 10.5% | 44.0% | 33.7% (10.3%) | 29.0% | 64.7% (FA 0.7%) | 0.0%† | 0.0%† | 58.0% / **66.7%** |
| CogCore-1.1-3.5B-Cal | 46.2% / 13.3% | 73.0% (0%) | 34.5% | 59.0% | 34.7% (9.0%) | 77.3% | 69.0% (FA 9.3%) | 17.9% | 8.7% | 48.0% / 61.3% |
| **CogCore-1.2-3.5B-Qwen3** | **40.0% / 40.0%** | **75.0% (0%)** | **31.5%** | **59.0%** | **38.3% (7.7%)** | **76.3%** | **67.3% (FA 5.3%)** | **21.5%** | **8.0%** | 25.3% / 44.0% |

*`FinBench` (`n=150`): apples-to-apples **Default / CoT** (`--no-finance-abstain` terse prompt vs. identical explicit step-by-step CoT prompt, `max_new_tokens=384`). Terse financial SFT spans regress `v1.2-3.5B` CoT to `44.0%` (`-22.7 pts` vs. Base `4B` CoT `66.7%`, targeted in `v2.1`).*
†*`2Wiki` / `MuSiQue` strict XML loop (`--multihop-2hop`): `0.0%` on un-adapted `Qwen3-4B Base` reflects XML `<search>/<answer>` protocol failure (`70–74` mean tokens of free prose without emitting `<answer>...</answer>` tags under the `36`-token turn cap), **not** zero single-pass QA capability.*

### Real Long-Document `.kvcart` Context (`3` SEC Filings, `~8,924` tok/book, `n=18` Qs)

Evaluated on the `3.5B-Cal` parent architecture against unpruned `Qwen3-4B`:
- **`CogCore-1.1-3.5B-Cal` `.kvcart` (`256` tok, `72 MB`):** **`50.0%`** accuracy at **`33.5 ms` TTFT (`22.1×` faster than full ICL)** and `16×` smaller memory than uncompressed Prefix KV (`1,146 MB`), vs. **`33.3%`** for unpruned `Qwen3-4B` `.kvcart` (`34.0 ms`). With prompt-aligned, strictly disjoint missing-clause replay, OOD abstention measured **`100.0%`** (vs. `100%` on ICL/Text RAG).

## Quickstart

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1.2-3.5B-Qwen3 cogcore-1.2-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.2-3.5b-qwen3-q4_k_m.gguf -p "Context: Acme's 2026 retention window is 90 days.
Question: What is Acme's 2026 retention window?
Answer:" -n 64 --temp 0 -st
```

### `transformers` / `vLLM`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "cogcore/CogCore-1.2-3.5B-Qwen3"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
```

```bash
vllm serve cogcore/CogCore-1.2-3.5B-Qwen3 --dtype bfloat16 --max-model-len 8192
```

## Prompting Guide

- **Grounded QA & Conflict:** `"Answer using ONLY the provided context. If the context is insufficient or contradictory, reply: Insufficient evidence to answer."`
- **Multi-Step Numeric / Financial QA:** Add `"Show your brief step-by-step calculation first, then state the final numeric answer clearly."`
- **Multi-Hop Cartridge Loop:** Request `<think>...</think><search>query</search>` and return snippets inside `<result>...</result>` until `<answer>...</answer>`.

## Limitations & Honest Notes

- **Default terse `FinanceBench` spans:** Scores `25.3%` with the terse default `--no-finance-abstain` prompt (`~9.5` tokens avg); use an explicit CoT instruction for multi-step calculations, or `CogCore-1.2-7.2B-Qwen3.5-Compact` (`55.3%` CoT) for heavier table reasoning.
- **`.kvcart` scope:** Compressed `.kvcart` modules are self-studied per filing manual and excel at exact fact updates (`N=300`, `100%` recall / `100%` CF flip under `96 MB` cap). For zero-preprocessing ad-hoc questions over unseen long PDFs, pair with Text RAG via `cogcore serve` / `cogcore mcp`.
- **Intentionally low closed-book trivia:** Designed to retrieve external evidence rather than recite memorized trivia.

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
