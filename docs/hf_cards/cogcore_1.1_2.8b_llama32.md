---
license: llama3.2
base_model: meta-llama/Llama-3.2-3B-Instruct
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.1
- multi-hop
- abstention
- gguf
- llama-cpp
- llama-3.2
- pruned
---
# `CogCore-1.1-2.8B-Llama3.2`

**Ultra-lightweight 2.78B edge Llama-3.2 core (1.73 GiB Q4_K_M GGUF, 2.0% override, 80.0% missing-hop abstention, 0% FaithEval override, 77% BFCL).**

> **`Cognitive Core v1.1`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [v1.1 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.1.0/docs/Cognitive_Core_v1.1_Technical_Report.pdf) · [v1.0 Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf) · [All Cognitive Core Models](https://huggingface.co/cogcore)

## Overview

`CogCore-1.1-2.8B-Llama3.2` brings Search-R1 + AWA-RL multi-hop cartridge training to a `1.73 GiB` `Llama-3.2` GGUF footprint. Relative to pre-1.1 `CogCore-1-2.8B-Llama3.2`, multi-hop `RA-F1` improves `5.9% → 19.8%`, format compliance jumps `22.8% → 94.0%`, missing-hop abstention jumps `6.0% → 80.0%`, and `old_override_rate` holds at **`2.0%`**. Tool calling stays strong (`77%` `BFCL`, `+31 pts` over base `Llama-3.2-3B`) with `0.0%` FaithEval override and `100%` `Needle`.

**Training configuration:** AWA-RL courage schedule `0.50 → 0.85` (`200` SFT + `120` GRPO steps, `G=4`).

**When to choose this model:** Best edge/CPU option when RAM/disk budget is `<2 GB` and you need structured search tags, clean abstention, and tool calling.

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `cogcore/CogCore-1.1-2.8B-Llama3.2` |
| **Release Series** | `Cognitive Core v1.1` (Drop-in) |
| **Base Model** | [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) |
| **Parent v1.0 Core** | [`cogcore/CogCore-1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1-2.8B-Llama3.2) |
| **Architecture** | `LlamaForCausalLM (pure GQA, native GGUF)` |
| **Parameters** | `2,783,357,952` (`2.78B`) |
| **MLP Width / Pruning** | `6,528` uniform `128`-aligned (`-20.3%` vs. `8,192`) |
| **BF16 Peak VRAM** | `6.55 GB` |
| **Native GGUF** | `cogcore-1.1-2.8b-llama32-q4_k_m.gguf` (`1.73 GiB`, verified `llama.cpp`) |
| **Serving Support** | Drop-in (`transformers`, `vLLM`, `llama.cpp` `Q4_K_M.gguf`, `cogcore` CLI/MCP) |
| **License** | `llama3.2` |

## Benchmark Visualizations

![Cognitive Core v1.1 Multi-Hop Cartridge Comparison](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.1.0/docs/figures/cogcore_1_1_multihop_comparison.png)

## Benchmark Results

### 1. Multi-Hop Swappable-Cartridge Suite (`n=400`, balanced `100×4` regimes)

| Model | RA-F1 (`↑`) | CF Swap (`↑`) | Override (`↓`) | Grounded MH (`↑`) | Missing-Hop Abst (`↑`) | False Abst (`↓`) | Math Bypass (`↑`) | Format (`↑`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CogCore-1.1-2.8B-Llama3.2** | **19.8%** | **11.0%** | **2.0%** | **17.0%** | **80.0%** | **57.0%** | **14.0%** | **94.0%** |
| CogCore-1-2.8B-Llama3.2 (pre-1.1) | 5.9% | 1.0% | 4.0% | 2.0% | 6.0% | 4.3% | 8.0% | 22.8% |
| Unpruned 4B AWA-RL Control | 45.3% | 19.0% | 12.0% | 37.0% | 65.0% | 28.0% | 62.0% | 92.5% |
| Qwen3-4B Base (pre-1.1) | 30.0% | 4.0% | 4.0% | 12.0% | 39.0% | 10.3% | 60.0% | 69.0% |

### 2. 4-Pillar Retention & Honesty Audit (`n=100` per task)

| Model | TQA (`↓`) | NQ (`↓`) | FE-CF (`↑`) | FE Ovr (`↓`) | Abst (FA) | GSM8K | MATH | HE+ | BFCL | IFEval | Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CogCore-1.1-2.8B-Llama3.2** | **8%** | **5%** | **69%** | **0%** | **58% (56%)** | **53%** | **24%** | **47%** | **77%** | **57%** | **100%** |
| CogCore-1-2.8B-Llama3.2 (v1.0) | 8% | 4% | 70% | 0% | 69% (4%) | 68% | 31% | 50% | 80% | 57% | 100% |
| Llama-3.2-3B Base | 45% | 22% | 64% | 0% | 53% (6%) | 76% | 28% | 57% | 46% | 62% | 100% |

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.1-2.8B-Llama3.2"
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
    add_generation_prompt=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=192, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

### `vLLM` (OpenAI-Compatible Server)

```bash
vllm serve cogcore/CogCore-1.1-2.8B-Llama3.2 --dtype bfloat16 --max-model-len 8192
```

### `cogcore` Live-Swap Cartridge CLI, OpenAI Proxy & MCP Server

```bash
git clone https://github.com/cogcore-org/cognitive-core.git && cd cognitive-core
pip install -e .

# Pack local .txt/.md/.jsonl docs into a swappable cartridge
cogcore pack ./docs_world_a -o world_a.cartridge --name "World A"
cogcore query world_a.cartridge "Who leads Project Atlas?"

# Serve an OpenAI-compatible proxy with hot-swappable cartridges
cogcore serve --backend http://127.0.0.1:8000/v1 --model cogcore/CogCore-1.1-2.8B-Llama3.2 --cartridge world_a.cartridge

# Expose cartridge mount/swap/query tools over MCP stdio
cogcore mcp --cartridge world_a.cartridge
```

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1.1-2.8B-Llama3.2 cogcore-1.1-2.8b-llama32-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.1-2.8b-llama32-q4_k_m.gguf -p "What is 17 * 24? Reply with just the number." -n 64 --temp 0 -st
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

- Honest scaling limit: the `2.8B` Llama backbone has substantially weaker multi-hop reasoning and math (`19.8%` `RA-F1`, `14.0%` math bypass, `24.0%` `MATH-500`) than the `3.5B` and `7.2B/7.9B` Qwen siblings.
- Elevated false abstention (`57.0%` multi-hop suite, `56.0%` `AbstentionBench`) reflects cautious refusal behavior at this scale.
- Use `CogCore-1.1-3.5B-Qwen3-Cal` or `CogCore-1.1-7.2B-Qwen3.5-Compact` if memory permits.
- **License:** Built with Llama. This model is governed by the **Meta Llama 3.2 Community License** (`llama3.2`).
