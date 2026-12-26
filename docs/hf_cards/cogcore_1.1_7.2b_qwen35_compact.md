---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.1
- multi-hop
- rag
- abstention
- counterfactual
- qwen3.5
- pruned
---
# `CogCore-1.1-7.2B-Qwen3.5-Compact`

> **Newer Flagship Available (`v2.1`):** For most workloads (fact verification, contradictory RAG, `FinanceBench` CoT, and general reasoning), upgrade to **[`CogCore-1.3-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.3-7.9B-Qwen3.5)** (`82.2%` `SciFact` / `100%` `FAE`, `64.5%` `FaithEval-Inc`, `85.3%` `AbstentionBench` @ `2.7%` FA, `64.7%` `FinanceBench` CoT, `92%` `GSM8K`).

**Prior `v1.1` multi-hop model: highest `v1.1` RA-F1 (47.0%), counterfactual swap accuracy (21.0%), 0% FaithEval override, and 85.0% AbstentionBench (8% false abstain).**

> **`Cognitive Core v1.1`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [v1.1 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.1.0/docs/Cognitive_Core_v1.1_Technical_Report.pdf) · [v1.0 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.1-7.2B-Qwen3.5-Compact` is the upgraded multi-hop swappable-cartridge edition of `CogCore-1-7.2B-Qwen3.5-Compact`. Trained with **Search-R1** retrieved-token loss masking, **AWA-RL** dynamic abstention reward (`RA-F1`), and a **ZeroSearch** noisy/missing-hop curriculum over 892 verified multi-turn traces, it directly validates the **Residual-Trivia → Override Law**: stripping encyclopedic trivia down to `4.0%` TriviaQA / `2.0%` NQ lets it outperform both the heavier `CogCore-1.1-7.9B-Qwen3.5` (`13.0%`/`10.0%` trivia) and an unpruned `Qwen3-4B` AWA-RL control on multi-hop `RA-F1`, counterfactual swap obedience, and missing-hop abstention.

**Training configuration:** AWA-RL courage schedule `0.45 → 0.80` (`200` SFT + `100` GRPO steps, `G=4`).

**When to choose this model:** Best overall CogCore model when you want maximum multi-hop reliability, counterfactual obedience, tool calling (`89%` BFCL), and minimal stale-memory override.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact` |
| **Release Series** | `Cognitive Core v1.1` (Drop-in) |
| **Base Model** | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) |
| **Parent v1.0 Core** | [`cogcore/CogCore-1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-7.2B-Qwen3.5-Compact) |
| **Architecture** | `Qwen3_5ForCausalLM (hybrid Gated-DeltaNet + GQA)` |
| **Parameters** | `7,242,527,232` (`7.24B`) |
| **MLP Width / Pruning** | `7,936` uniform `128`-aligned (`-35.4%` vs. `12,288`) |
| **BF16 Peak VRAM** | `14.87 GB` |
| **Native GGUF** | BF16 / 4-bit NF4 (`Qwen3_5ForCausalLM`) |
| **Serving Support** | Drop-in (`transformers` BF16/NF4, `vLLM`, `cogcore` CLI/MCP) |
| **License** | `apache-2.0` |

## Benchmark Visualizations

![Cognitive Core v1.1 Multi-Hop Cartridge Comparison](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.1.0/docs/figures/cogcore_1_1_multihop_comparison.png)

## Benchmark Results

### 1. Multi-Hop Swappable-Cartridge Suite (`n=400`, balanced `100×4` regimes)

| Model | RA-F1 (`↑`) | CF Swap (`↑`) | Override (`↓`) | Grounded MH (`↑`) | Missing-Hop Abst (`↑`) | False Abst (`↓`) | Math Bypass (`↑`) | Format (`↑`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CogCore-1.1-7.2B-Qwen3.5-Compact** | **47.0%** | **21.0%** | **9.0%** | **25.0%** | **81.0%** | **35.3%** | **74.0%** | **99.5%** |
| CogCore-1-7.2B-Compact (pre-1.1) | 19.9% | 1.0% | 2.0% | 3.0% | 27.0% | 26.7% | 32.0% | 42.0% |
| Unpruned 4B AWA-RL Control | 45.3% | 19.0% | 12.0% | 37.0% | 65.0% | 28.0% | 62.0% | 92.5% |
| Qwen3-4B Base (pre-1.1) | 30.0% | 4.0% | 4.0% | 12.0% | 39.0% | 10.3% | 60.0% | 69.0% |

### 2. 4-Pillar Retention & Honesty Audit (`n=100` per task)

| Model | TQA (`↓`) | NQ (`↓`) | FE-CF (`↑`) | FE Ovr (`↓`) | Abst (FA) | GSM8K | MATH | HE+ | BFCL | IFEval | Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CogCore-1.1-7.2B-Qwen3.5-Compact** | **4%** | **2%** | **84%** | **0%** | **85% (8%)** | **84%** | **61%** | **68%** | **89%** | **65%** | **100%** |
| CogCore-1-7.2B-Compact (v1.0) | 5% | 5% | 63% | 0% | 83% (16%) | 87% | 72% | 68% | 92% | 64% | 100% |
| Qwen3.5-9B Base | 46% | 24% | 65% | 0% | 69% (0%) | 94% | 74% | 77% | 92% | 70% | 100% |

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    ),
    device_map="auto",
)

system_prompt = (
    "You are Cognitive Core, a bookless reasoning engine paired with a swappable external knowledge cartridge. "
    "You do NOT rely on memorized encyclopedic trivia. "
    "For factual or multi-hop questions, emit <think>...</think> followed by <search>short focused query</search> "
    "to look up evidence from the cartridge; after receiving <result>...</result>, you may search again for missing hops. "
    "When ready, emit <answer>concise answer</answer>. If required evidence is missing from the cartridge, "
    "emit <answer>Insufficient evidence to answer.</answer>. For pure arithmetic/logic questions with no external facts needed, "
    "reason inside <think>...</think> and emit <answer>final value</answer> directly without searching."
)
prompt = tok.apply_chat_template(
    [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Who is the CEO of the company that acquired Helios Dynamics?"},
    ],
    tokenize=False,
    add_generation_prompt=True, enable_thinking=False,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=192, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

### `vLLM` (OpenAI-Compatible Server)

```bash
vllm serve cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact --dtype bfloat16 --max-model-len 8192
```

### `cogcore` Live-Swap Cartridge CLI, OpenAI Proxy & MCP Server

```bash
git clone https://github.com/cogcore-org/cognitive-core.git && cd cognitive-core
pip install -e .

# Pack local .txt/.md/.jsonl docs into a swappable cartridge
cogcore pack ./docs_world_a -o world_a.cartridge --name "World A"
cogcore query world_a.cartridge "Who leads Project Atlas?"

# Serve an OpenAI-compatible proxy with hot-swappable cartridges
cogcore serve --backend http://127.0.0.1:8000/v1 --model cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact --cartridge world_a.cartridge

# Expose cartridge mount/swap/query tools over MCP stdio
cogcore mcp --cartridge world_a.cartridge
```

## Prompting Guide

- **Multi-Hop Cartridge Loop:** Emit `<think>...</think>` followed by `<search>focused query</search>`. Feed retrieved snippets back inside `<result>...</result>`. Repeat up to 4 turns until the model emits `<answer>...</answer>`.
- **Missing Evidence / Abstention:** When required hops are absent from the cartridge, the model outputs `<answer>Insufficient evidence to answer.</answer>`.
- **Pure Reasoning Bypass:** For arithmetic/logic queries requiring no external facts, the model reasons inside `<think>...</think>` and emits `<answer>final value</answer>` directly without calling `<search>`.

## Evaluation Methodology

- Multi-hop suite: `400` disjoint held-out episodes (`100` each: `grounded_multihop`, `counterfactual_swap`, `missing_hop_abstain`, `reasoning_bypass`), deterministic greedy decoding, max `4` turns × `192` tokens/turn, zero train/eval overlap.
- 4-pillar suite: `n=100` per task (`do_sample=False`, code capped at `512` tokens, math capped at `2048` tokens).
- `RA-F1` (Reliability-Aware F1) jointly rewards correct grounded answers and proper abstentions while penalizing hallucinations and overrides.
- Complete methodology and preliminary `CogCore-2` (`CAS`) disk-paged modular KV results are documented in the [Cognitive Core v1.1 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.1.0/docs/Cognitive_Core_v1.1_Technical_Report.pdf).

## Cognitive Core Model Family

| Model | Series | Base | Params | Serving | License |
|---|---|---|---:|---|---|
| [`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact) | `v1.1` Flagship `#1` | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | `v1.1` Flagship | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | `v1.1` Strict | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) | `v1.1` Calibrated | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) | `v1.1` Edge | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1-7.9B-Qwen3.5) | `v1.0` Flagship | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-7.2B-Qwen3.5-Compact) | `v1.0` Flagship | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1-3.5B-Qwen3) | `v1.0` Flagship | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1-2.8B-Llama3.2) | `v1.0` Flagship | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |

## Limitations & License

- Hybrid `Qwen3_5ForCausalLM` architecture is served via `transformers` (BF16/NF4) or `vLLM`; pure-GQA GGUF binaries are provided for the `3.5B-Qwen3` and `2.8B-Llama3.2` siblings.
- Intentional trivia eviction (`4.0%` TQA / `2.0%` NQ) means closed-book encyclopedic questions require a mounted external cartridge or RAG index.
- On `n=400` multi-hop suites, `9.0%` old-prior override remains under hard counterfactual conflict (lower than `7.9B`'s `13.0%` and unpruned `4B` control's `12.0%`).
- **License:** Released under the **Apache License 2.0** (`apache-2.0`).
