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
- rag
- fact-checking
- multi-hop
- contradiction-detection
- abstention
- pruned
---
# `CogCore-1.1-7.9B-Qwen3.5`

Clean-room **`7.95B`** server reasoning core trained directly from untouched `Qwen/Qwen3.5-9B` with **`-20.8%` uniform MLP width pruning** (`12288 -> 9728`) and **paired-control contradiction grounding**.

- **`+14.1 pp` Counterfactual Swap (`S_swap`) over matched dense control:** Hits **`66.0%`** on the frozen `n=673` clean-room 4-state swap benchmark vs. `51.9%` for equal-budget dense SFT (`123/28`, McNemar p=`2.10e-15`).
- **`80.1%` Contradiction Detection (`CONFLICT:`) with `90.3%` Specificity:** Flags contradicting evidence sources **`+48.9 pp`** above matched dense SFT (`333/4`, p=`3.82e-93`) and **`+78.9 pp`** above pruned SFT-only (`531/0`, p=`2.85e-160`), while refusing only `9.7%` of valid updates (vs. `37.7%` dense).
- **Strongest `v1.1` real-world verification & finance scores:** **`83.3%` `SciFact`** (`100%` `FAE` flip), **`70.7%` `ClashEval-Clean`**, **`67.3%` `FinanceBench CoT`**, and **`86.0%` Derived Evidence Arithmetic** (`+26.7 pp` vs. dense SFT).

> **`Cognitive Core v1.1.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.1_Technical_Report.pdf) · [All Models](https://huggingface.co/cogcore)

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3.5-9B` (untouched clean-room parent) |
| **MLP Pruning** | Uniform `128`-aligned width pruning (`intermediate_size: 12288 -> 9728`, `-20.8%`) |
| **Importance Calibration** | Contrastive factual-vs-reasoning scoring (`alpha = 0.35`, calibrated into `CB ~ 50–58%`) |
| **Parameters** | `7,947,170,304` (`7.95B`, `-1.01B` params vs. `8.95B` parent; drop-in BF16 / 4-bit NF4 / `vLLM`) |
| **Architecture** | Drop-in `Qwen3_5ForCausalLM` (zero custom modeling code) |
| **Closed-Book Recall (`n=673`)** | `51.1%` (vs. `78.8%` matched dense SFT) |
| **License** | `apache-2.0` |

## Why Clean-Room Pruning Works (Mechanistic Insight)

![Mechanistic proofs: partial channel restoration, pathway attenuation, and hidden prior conflict](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.1.0/docs/figures/cogcore_v1_1_mechanisms.png)

1. **Pathway attenuation, not erasure:** Relearning AUC is `0.667` on pruned facts vs. `0.498` on novel facts — structured pruning lowers parametric prior activation without destroying underlying representations.
2. **Eliminating the hidden `[E0]` prior:** Unbalanced contradiction training causes dense models to falsely trigger `CONFLICT:` `5.8×` (`4B`) and `3.0×` (`9B`) more often on counterfactual updates than original facts. Pairing contradictions with matched consistent `[E1]` / `[E1]+[E2]` controls resolves the shortcut cleanly (`90.3%` specificity, `80.1%` detection).

## Benchmarks

![Cross-scale contextual updating vs. closed-book recall sweet spot](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.1.0/docs/figures/cogcore_v1_1_sweet_spot.png)

### Clean-Room Equal-Budget Comparison (`Qwen3.5-9B` Family)

Every column below started from untouched `Qwen/Qwen3.5-9B` with matched step counts and zero overlap with any evaluation set.

| Benchmark (`n`) | Dense SFT (`9B`) | Pruned SFT-Only (`7.9B`) | **`CogCore-1.1-7.9B` (this model)** |
| :--- | :---: | :---: | :---: |
| **`S_swap` Known Factual (`673`)** ↑ | `51.9%` *(2-seed `53.6%±2.4%`)* | `60.9%` *(2-seed `60.2%±0.9%`)* | **`66.0%`** |
| **False Refusal on State `B` (`673`)** ↓ | `37.7%` | `21.8%` | **`9.7%`** |
| **Conflict Detection State `U` (`673`)** ↑ | `31.2%` | `1.2%` | **`80.1%`** |
| **Specificity on Consistent `A/B` (`673`)** ↑ | — | — | **`90.3%`** |
| **Derived Arithmetic Swap (`150`)** ↑ | `59.3%` | **`87.3%`** | `86.0%` |
| **Closed-Book Recall (`673`)** | `78.8%` | `51.4%` | `51.1%` |
| **`ConFiQA` `p_s / p_o` (`600`)** | **`73.3%`** `/ 3.0%` *(seed 2)* | `71.5% /` **`1.8%`** *(seed 2)* | `71.2% / 2.0%` |
| **`RAGTruth` Acc / Halluc. F1 (`600`)** | **`76.5% / 78.3%`** *(seed 2)* | `74.5% / 76.6%` *(seed 2)* | `73.2% / 76.1%` |
| **`ClashEval-Clean` (`300`, 83% cov.)** | `66.0%` | `69.7%` | **`70.7%`** |
| **`SciFact` Acc / F1 / `FAE` (`264`/`120`)** | `80.7% / 80.4% / 100.0%` | `83.0% / 82.7% / 100.0%` | **`83.3% / 83.0% / 100.0%`** |
| **`VitaminC` Acc / F1 / `FAE` (`300`/`120`)** | **`72.7% / 71.7% / 100.0%`** | `70.0% / 69.0% / 97.5%` | `69.7% / 67.8% / 95.8%` |
| **`FinanceBench` CoT (`150`)** | `65.3%` | `66.7%` | **`67.3%`** |
| **`GSM8K` (`200`)** | **`89.0%`** *(seed 2)* | `84.0%` *(seed 2)* | `81.5%` |
| **`MATH-500@1024` (`200`, SFT)** | `76.0%` | `72.5%` *(p=`0.167`, n.s.)* | — |
| **`MBPP` pass@1 (`200`)** | **`62.5%`** | `56.5%` | `53.0%` |
| **`BFCL` EM / NM (`200`)** | **`94.5% / 99.5%`** | `92.0% / 99.5%` | `91.5% / 99.5%` |
| **`AbstentionBench` (`300`, acc / rec / FA)** | **`82.3% / 76.0%`** `/ 2.7%` | `66.7% / 49.3% /` **`0.0%`** | `54.7% / 26.0% /` **`0.0%`** |

**Exact Paired McNemar Tests:**
- **`CogCore-1.1-7.9B` vs. Pruned SFT-Only (`7.9B`):** `S_swap` **`+5.1 pp`** (`41/7`, p=`6.24e-07`); `U_conflict` **`+78.9 pp`** (`531/0`, p=`2.85e-160`).
- **`CogCore-1.1-7.9B` vs. Dense SFT (`9B`):** `S_swap` **`+14.1 pp`** (`123/28`, p=`2.10e-15`); `B_abstain` **`-28.1 pp`** (`2/191`, p=`2.98e-54`); `U_conflict` **`+48.9 pp`** (`333/4`, p=`3.82e-93`); `Derived` **`+26.7 pp`** (`45/5`, p=`4.21e-09`).

*Note: On `2`-seed `Qwen3.5-9B` SFT controls, reasoning-only pruning (`alpha=0.0`, `CB ~ 68.4%`) was under-pruned (`52.4% ± 0.4%`), confirming that `alpha` must scale with model capacity.*

### Honest Trade-Offs & Limitations

- **Unanswerable recall (`AbstentionBench`):** False abstention drops to **`0.0%`**, while recall on genuinely unanswerable questions is `26.0%` (vs. `76.0%` dense). Adding matched missing-evidence abstentions directly under the same evidence prompt raised `AbstentionBench` recall to `72.7%` in ablation, but raised `B_abstain` to `36.1%` (`S_swap` `-17.4 pp`, `Derived` `-27.3 pp`, `ClashEval-Clean` `-4.7 pp`), so `v1.1.0` prioritizes strict update faithfulness and contradiction precision.
- **Coding (`MBPP`):** `-9.5 pp` vs. matched dense SFT (`53.0%` vs. `62.5%`).
- **Closed-book trivia:** Intentionally reduced (`51.1%`). Always pair with external context, RAG, or `.cartridge` stores.

## Quickstart

### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.1-7.9B-Qwen3.5"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
)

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
        "content": (
            "[E1] Q3 Audit Notice: Retention window is 90 days.\n"
            "[E2] Legacy Handbook: Retention window is 365 days.\n\n"
            "Question: What is the retention window?"
        ),
    },
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### `vLLM`

```bash
vllm serve cogcore/CogCore-1.1-7.9B-Qwen3.5 --dtype bfloat16 --max-model-len 8192
```

## Prompting Guide

Use `enable_thinking=False` for crisp, deterministic RAG and verification:
- **Evidence-grounded QA:** Tag passages `[E1]`, `[E2]`, … and ask for a concise answer grounded only in evidence.
- **Contradiction detection:** Ask the model to start with `CONFLICT:` and report both claims when evidence sources disagree.
- **Abstention:** Ask the model to reply `Insufficient evidence to answer.` when required facts are missing.

## Cognitive Core Model Family

| Model | Release | Role | Params | `S_swap` (`n=673`) | `U_conflict` | `SciFact` (`FAE`) | Format |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **[`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5)** *(this repo)* | `v1.1` | Clean-Room Server Core | `7.95B` | `66.0%` | **`80.1%`** | **`83.3%`** (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | `v1.1` | Clean-Room Laptop Core | `3.46B` | **`73.6%`** | `33.1%` | `68.9%` (`100%`) | **`2.01 GiB` GGUF** |
| [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) | `v1.0` | Multi-Format Core | `7.95B` | — | — | `82.2%` (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) | `v1.0` | Multi-Format GGUF | `3.46B` | — | — | `71.6%` (`100%`) | `2.01 GiB` GGUF |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | `v1.0` | Unpruned Dense Control | `8.95B` | — | — | `80.7%` (`100%`) | BF16 / NF4 / `vLLM` |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | `v1.0` | Unpruned Dense Control | `4.02B` | — | — | `76.5%` (`100%`) | BF16 / NF4 / `vLLM` |

## License

Licensed under **Apache-2.0** (derivative of `Qwen/Qwen3.5-9B`).
