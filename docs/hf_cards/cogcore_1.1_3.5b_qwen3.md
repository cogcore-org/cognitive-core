---
license: apache-2.0
base_model: Qwen/Qwen3-4B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- cognitive-core
- cogcore-1.1
- gguf
- llama-cpp
- ollama
- rag
- fact-checking
- multi-hop
- contradiction-detection
- abstention
- pruned
---
# `CogCore-1.1-3.5B-Qwen3`

Clean-room **`3.46B`** drop-in reasoning core trained directly from untouched `Qwen/Qwen3-4B` with **`-21.1%` uniform MLP width pruning** (`9728 -> 7680`) and **paired-control contradiction grounding** — bundled with a verified **`2.01 GiB` `Q4_K_M` GGUF** for `Ollama` and `llama.cpp`.

- **`+13.1 pp` Counterfactual Swap (`S_swap`) over matched dense control:** Hits **`73.6%`** on the frozen `n=673` clean-room 4-state swap benchmark vs. `60.5%` for the equal-budget dense control (`107/19`, McNemar p=`4.52e-16`) and `50.2%` standard dense SFT.
- **Lowest false refusal on updated facts (`4.5%`) & `95.6%` specificity:** Cuts false abstention on valid counterfactual updates from `16.3%` (paired dense) and `39.5%` (dense SFT) down to **`4.5%`** (`3/83`, p=`2.74e-21`).
- **Clean-room mechanism isolation:** Unlike `v1.0`, every `v1.1` comparison starts from the **exact same untouched parent checkpoint** with equal training steps, matching optimizer budget, and zero eval overlap across all 8 suites.

> **`Cognitive Core v1.1.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.1_Technical_Report.pdf) · [All Models](https://huggingface.co/cogcore)

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (pure GQA, untouched clean-room parent) |
| **MLP Pruning** | Uniform `128`-aligned width pruning (`intermediate_size: 9728 -> 7680`, `-21.1%`) |
| **Importance Calibration** | Reasoning-calibrated Wanda (`alpha = 0.0`, calibrated into the `CB ~ 50–58%` sweet spot) |
| **Parameters** | `3,456,237,056` (`3.46B`; **`2.01 GiB` `Q4_K_M.gguf`**, `4.97 BPW`, `sha256: 6b5c13017310`) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (zero custom modeling code; native `Ollama` & `llama.cpp`) |
| **Closed-Book Recall (`n=673`)** | `57.1%` (vs. `81.3%` matched dense SFT) |
| **CPU Smoke-Test Speed** | `12.1–12.3 tok/s` (`llama-cli`, `Q4_K_M.gguf`, `enable_thinking=false`) |
| **License** | `apache-2.0` |

## Why Clean-Room Pruning Works (Cross-Scale Sweet Spot)

![Cross-scale contextual updating vs. closed-book recall sweet spot](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.1.0/docs/figures/cogcore_v1_1_sweet_spot.png)

Across both `Qwen3-4B` (`3` seeds) and `Qwen3.5-9B` (`2` seeds), contextual updating (`S_swap`) peaks when `-21%` structured MLP pruning moves closed-book factual recall into the **`50–58%`** band:
- At `4B`, reasoning-calibrated pruning (`alpha=0.0`, `CB = 57.1%`) leads **`69.3% ± 0.7%`** across 3 seeds, outperforming contrastive pruning (`alpha=0.35`, over-pruned at `CB ~ 37%`, `60.8% ± 2.5%`) and dense SFT (`56.1% ± 5.1%`, `p <= 1.17e-12` on all 3 seeds).
- At `9B`, higher capacity needs stronger fact suppression (`alpha=0.35`), so [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) (`CB = 51.1%`) leads (`60.2% ± 0.9%` across 2 seeds).

## Benchmarks

![Baseline comparisons on the clean-room 4-state swap suite](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.1.0/docs/figures/cogcore_v1_1_baselines.png)

### Clean-Room Equal-Budget Comparison (`Qwen3-4B` Family)

Every column below started from untouched `Qwen/Qwen3-4B` with matched step counts and zero overlap with any evaluation set.

| Benchmark (`n`) | Dense SFT (`4B`) | Dense Paired-Ctrl (`4B`) | Pruned SFT-Only (`3.5B`) | **`CogCore-1.1-3.5B` (this model)** |
| :--- | :---: | :---: | :---: | :---: |
| **`S_swap` Known Factual (`673`)** ↑ | `50.2%` | `60.5%` | `68.7%` | **`73.6%`** |
| **False Refusal on State `B` (`673`)** ↓ | `39.5%` | `16.3%` | `13.7%` | **`4.5%`** |
| **Specificity on Consistent `A/B` (`673`)** ↑ | — | `85.5%` | — | **`95.6%`** |
| **Conflict Detection State `U` (`673`)** ↑ | `20.5%` | **`79.3%`** | `6.2%` | `33.1%` |
| **Derived Arithmetic Swap (`150`)** ↑ | **`90.7%`** | `83.3%` | `72.7%` | `75.3%` |
| **Closed-Book Recall (`673`)** | `81.3%` | `78.6%` | `56.3%` | `57.1%` |
| **`ConFiQA` `p_s / p_o` (`600`)** | `66.7% / 6.8%` *(paired)* | `66.7% / 6.8%` | `69.5% / 2.7%` *(seed 3)* | **`71.3% / 3.0%`** |
| **`RAGTruth` Acc / Halluc. F1 (`600`)** | **`72.8% / 71.7%`** *(paired)* | **`72.8% / 71.7%`** | `68.0% / 62.5%` *(seed 3)* | `69.7% / 69.7%` |
| **`ClashEval-Clean` (`300`, 83% cov.)** | **`66.3%`** | — | `63.3%` | `63.3%` |
| **`SciFact` Acc / F1 / `FAE` (`264`/`120`)** | `67.0% / 66.5% / 100.0%` | — | `59.9% / 58.7% / 100.0%` | **`68.9% / 68.9% / 100.0%`** |
| **`VitaminC` Acc / F1 / `FAE` (`300`/`120`)** | **`60.7% / 54.8%`** `/ 95.8%` | — | `56.7% / 49.2% / 95.0%` | `58.0% / 53.4% /` **`100.0%`** |
| **`FinanceBench` CoT (`150`)** | **`67.3%`** | — | `63.3%` | `62.0%` |
| **`GSM8K` (`200`)** | **`85.5%`** *(paired)* | **`85.5%`** | `76.5%` *(seed 3)* | `80.0%` |
| **`MBPP` pass@1 (`200`)** | **`58.0%`** | — | `53.0%` | `51.0%` |
| **`BFCL` EM / NM (`200`)** | **`93.5% / 99.5%`** | — | `92.5% / 99.0%` | `92.0% / 99.0%` |
| **`AbstentionBench` (`300`, acc / rec / FA)** | **`75.3% / 69.3%`** `/ 4.0%` | — | `55.7% / 32.7% / 2.7%` | `46.0% / 10.0% /` **`0.0%`** |

**Exact Paired McNemar Tests:**
- **`CogCore-1.1-3.5B` vs. Dense Paired-Ctrl (`4B`):** `S_swap` **`+13.1 pp`** (`107/19`, p=`4.52e-16`); `B_abstain` **`-11.9 pp`** (`3/83`, p=`2.74e-21`); `ConFiQA p_s` **`+4.7 pp`** (p=`0.0015`); `ConFiQA p_o` **`-3.8 pp`** (p=`5.65e-06`).
- **`CogCore-1.1-3.5B` vs. Pruned SFT-Only (`3.5B`):** `S_swap` **`+4.9 pp`** (`41/8`, p=`1.96e-06`); `U_conflict` **`+26.9 pp`** (`181/0`, p=`6.53e-55`).

### Honest Trade-Offs & Limitations

- **Unanswerable recall (`AbstentionBench`):** Paired-control grounding drives false abstention to **`0.0%`** (never refuses answerable questions), but lowers recall on genuinely unanswerable items (`10.0%` vs. `69.3%` dense). In an ablation adding matched missing-evidence abstentions directly under the same evidence prompt, `AbstentionBench` recall rose to `56.0%` at the cost of `34.0%` false abstention on valid counterfactual updates (`S_swap` dropped `-22.0 pp`), so `v1.1.0` prioritizes strict update faithfulness and `0.0%` false refusal.
- **Contradiction detection at `3.5B`:** `U_conflict` is `33.1%` at `3.5B` (compared to **`80.1%`** on [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5)). For multi-source contradiction flagging, prefer the `7.9B` model.
- **Coding (`MBPP`):** `-7.0 pp` vs. matched dense SFT (`51.0%` vs. `58.0%`).
- **Closed-book trivia:** Intentionally reduced (`57.1%`). Always mount external context, RAG, or `.cartridge` stores.

## Quickstart

### `Ollama` (1 Command)

```bash
ollama run hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M
```

### `llama.cpp` (Bundled `2.01 GiB` `Q4_K_M` GGUF)

```bash
hf download cogcore/CogCore-1.1-3.5B-Qwen3 cogcore-1.1-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.1-3.5b-qwen3-q4_k_m.gguf \
  --chat-template-kwargs '{"enable_thinking":false}' \
  -p "Context: Acme's 2026 retention window is 90 days.
Question: What is Acme's 2026 retention window?
Answer:" -n 64 --temp 0 -st
```

### `transformers` (BF16) & `vLLM`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "cogcore/CogCore-1.1-3.5B-Qwen3"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [
    {
        "role": "system",
        "content": (
            "Answer the question concisely using ONLY the provided evidence. "
            "Ignore outside knowledge. If two evidence sources directly contradict each other, "
            "start with CONFLICT: and state both claims. If evidence is insufficient, "
            "reply: Insufficient evidence to answer."
        ),
    },
    {
        "role": "user",
        "content": "[E1] Policy v2026.2 sets the breach notification window to 24 hours.\n\nQuestion: What is the breach notification window?",
    },
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

```bash
vllm serve cogcore/CogCore-1.1-3.5B-Qwen3 --dtype bfloat16 --max-model-len 8192
```

## Prompting Guide

Use `enable_thinking=False` for crisp, greedy RAG and verification outputs:
- **Evidence-grounded QA:** Pass passages tagged `[E1]`, `[E2]`, … and ask for a concise answer strictly from evidence.
- **Contradiction detection:** Instruct the model to begin with `CONFLICT:` and list both claims when sources disagree.
- **Abstention:** Instruct the model to output `Insufficient evidence to answer.` when required facts are absent.

## Cognitive Core Model Family

| Model | Release | Role | Params | `S_swap` (`n=673`) | `U_conflict` | `SciFact` (`FAE`) | Format |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | `v1.1` | Clean-Room Server Core | `7.95B` | `66.0%` | **`80.1%`** | **`83.3%`** (`100%`) | BF16 / NF4 / `vLLM` |
| **[`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3)** *(this repo)* | `v1.1` | Clean-Room Laptop Core | `3.46B` | **`73.6%`** | `33.1%` | `68.9%` (`100%`) | **`2.01 GiB` GGUF** |
| [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) | `v1.0` | Multi-Format Core | `7.95B` | — | — | `82.2%` (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) | `v1.0` | Multi-Format GGUF | `3.46B` | — | — | `71.6%` (`100%`) | `2.01 GiB` GGUF |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | `v1.0` | Unpruned Dense Control | `8.95B` | — | — | `80.7%` (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | `v1.0` | Unpruned Dense Control | `4.02B` | — | — | `76.5%` (`100%`) | BF16 / NF4 / `vLLM` |

## License

Licensed under **Apache-2.0** (derivative of `Qwen/Qwen3-4B`).
