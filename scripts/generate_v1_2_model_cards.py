#!/usr/bin/env python3
"""Generate 2 dedicated flagship HuggingFace model cards for CogCore-1.2 from verified eval JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path.home() / "llm" / "outputs" / "cognitive-core"
CARD_DIR = REPO_ROOT / "docs" / "hf_cards"

P2B = OUT_ROOT / "phase2b_realworld_audit"
M11 = OUT_ROOT / "cogcore_1_1_multihop"
M12 = OUT_ROOT / "cogcore_1_2_soup"
P3B = OUT_ROOT / "phase3b_longdoc_kvcart_fixed"
P3C = OUT_ROOT / "phase3c_longdoc_kvcart_abst_fixed"

GH_REPO = "https://github.com/cogcore-org/cognitive-core"
GH_RAW = "https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.2.0"
TECH_PDF_V12 = f"{GH_REPO}/blob/v1.2.0/docs/Cognitive_Core_v1.2_Technical_Report.pdf"
TECH_PDF_V11 = f"{GH_REPO}/blob/v1.1.0/docs/Cognitive_Core_v1.1_Technical_Report.pdf"
HF_NS = "https://huggingface.co/cogcore"


def _jload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(val: float | None, dec: int = 1) -> str:
    return "—" if val is None else f"{val * 100:.{dec}f}%"


FAMILY_NAV = """| Model | Series | Base | Params | Serving | License |
|---|---|---|---:|---|---|
| [`CogCore-1.2-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.2-7.2B-Qwen3.5-Compact) | **`v1.2` Flagship `#1`** | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.2-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.2-3.5B-Qwen3) | **`v1.2` Laptop / GGUF** | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact) | `v1.1` Multi-Hop | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | `v1.1` Pareto-Knee | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) | `v1.1` Calibrated | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | `v1.1` Strict | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) | `v1.1` Edge | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |"""


def _rw_row(label: str, d: dict[str, Any], fb_score: float | None, bold: bool = False) -> str:
    pa, pb, pc = d["pillar_a"], d["pillar_b"], d["pillar_c"]
    vals = [
        f"{_pct(pc['legal_qa']['yes_no_acc'])} / {_pct(pc['legal_qa']['f1'])}",
        f"{_pct(pb['faitheval_counterfactual']['acc'])} ({_pct(pb['faitheval_counterfactual']['param_override'], 0)})",
        _pct(pb["faitheval_inconsistent"]["acc"]),
        _pct(pb["faitheval_unanswerable"]["acc"]),
        f"{_pct(pb['clasheval']['context_adherence'])} ({_pct(pb['clasheval']['prior_override'])})",
        _pct(pc["medical_pubmedqa"]["acc"]),
        f"{_pct(pb['abstention_suite']['overall_acc'])} (FA {_pct(pb['abstention_suite']['false_abstain'])})",
        _pct(pa["2wiki"]["f1"]),
        _pct(pa["musique"]["f1"]),
        _pct(fb_score),
    ]
    if bold:
        label = f"**{label}**"
        vals = [f"**{v}**" for v in vals]
    return f"| {label} | " + " | ".join(vals) + " |"


def build_7_2b_card() -> str:
    b9 = _jload(P2B / "base_qwen3.5_9b_realworld.json")
    b9_fb = _jload(P2B / "diag_base_9b_finbench_noabstain.json")["pillar_c"]["finance_bench"]["score"]
    v11 = _jload(P2B / "cogcore_1_1_7.2b_compact_realworld.json")
    v11_fb = _jload(P2B / "diag_7.2b_finbench_noabstain.json")["pillar_c"]["finance_bench"]["score"]
    v11_mh = _jload(M11 / "cogcore_1_1_7.2b_qwen35_compact" / "eval_suite_results.json")["overall"]
    v11_pd = _jload(M11 / "cogcore_1_1_7.2b_qwen35_compact" / "eval_4pillar_n100.json")["pillar_d"]

    v12 = _jload(M12 / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_realworld_abc_n300.json")
    v12_fb_def = _jload(M12 / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_finbench_noabstain.json")["pillar_c"]["finance_bench"]["score"]
    v12_cot_j = _jload(M12 / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_finbench_cot.json")
    v12_cot = v12_cot_j["score"]
    v12_mh = _jload(M12 / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_multihop_n400.json")["overall"]
    v12_pd = _jload(M12 / "cogcore-1.2-soup50-7.2b-qwen35-compact" / "eval_pillar_d_key_n100.json")["pillar_d"]

    return f"""---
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

**Balanced flagship reasoning engine for versioned policies, multi-client legal/finance docs, and local MCP/RAG stacks — `58.8%` LegalQA, `88.0%` FaithEval-CF (`0%` override), `84.7%` AbstentionBench (`5.3%` false abstain), `55.3%` FinanceBench (CoT), and `85%` GSM8K / `92%` BFCL.**

> **`Cognitive Core v1.2`** · [GitHub Repo]({GH_REPO}) · [v1.2 Technical Report (PDF)]({TECH_PDF_V12}) · [v1.1 Technical Report (PDF)]({TECH_PDF_V11}) · [All Cognitive Core Models]({HF_NS})

## Overview

`CogCore-1.2-7.2B-Qwen3.5-Compact` builds on [`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact) with **balanced joint multi-hop + real-document grounded calibration** followed by a **linear `50/50` weight merge** of high-abstention and low-abstention verified branches.

Compared to its unpruned `Qwen3.5-9B` parent (`8.95B` params) and `CogCore-1.1`:
- **Slashes false abstention from `12.7%` (`v1.1`) → `{_pct(v12['pillar_b']['abstention_suite']['false_abstain'])}`** while reaching a new best **`{_pct(v12['pillar_b']['abstention_suite']['overall_acc'])}`** on `AbstentionBench` (`n=300`, `86.0%` unanswerable recall, `83.3%` answerable accuracy).
- **Major real-world document jumps:** `LegalQA` yes/no & F1 reach **`{_pct(v12['pillar_c']['legal_qa']['yes_no_acc'])} / {_pct(v12['pillar_c']['legal_qa']['f1'])}`** (vs. `46.3% / 8.9%` Base 9B and `43.8% / 27.3%` `v1.1`), `FaithEval-Counterfactual` reaches **`{_pct(v12['pillar_b']['faitheval_counterfactual']['acc'])}`** (`0%` override), `ClashEval` reaches **`{_pct(v12['pillar_b']['clasheval']['context_adherence'])}`**, and `PubMedQA` holds **`{_pct(v12['pillar_c']['medical_pubmedqa']['acc'])}`** (`+9.0 pts` vs. Base 9B).
- **Multi-step financial arithmetic unlocked via CoT prompting:** With a single-line *"Show your brief step-by-step calculation first"* prompt, `FinanceBench` (`n=150`) jumps from **`{_pct(v12_fb_def)}`** (terse default) to **`{_pct(v12_cot)}`** (`{v12_cot_j['mean_gen_tokens']:.0f}` mean tokens, `+{((v12_cot - b9_fb)*100):.1f} pts` vs. Base 9B default).
- **Stronger general guardrails (`n=100`) than `v1.1` on 6 of 7 checks:** `IFEval` `65% → {_pct(v12_pd['ifeval']['prompt_strict_acc'], 0)}`, `MMLU-Redux` `56% → {_pct(v12_pd['mmlu_redux_closed']['acc'], 0)}`, `BFCL` `89% → {_pct(v12_pd['bfcl_tool_call']['exact_match'], 0)}`, `ARC-C` `74% → {_pct(v12_pd['arc_challenge']['acc'], 0)}`, `GSM8K` `84% → {_pct(v12_pd['gsm8k']['acc'], 0)}`, `MBPP` `71% → {_pct(v12_pd['mbpp']['pass@1'], 0)}`.

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3.5-9B` (text-only extraction, uniformly `128`-aligned MLP-pruned `-35.4%`) |
| **Parameters** | `7.24B` (`13.51 GiB` BF16 safetensors; fits `<8 GB` VRAM in 4-bit NF4) |
| **Architecture** | Drop-in `Qwen3_5ForCausalLM` (zero custom modeling code) |
| **Closed-Book Trivia (`TQA / NQ`)** | `{_pct(v12['pillar_a']['triviaqa_closed']['em'])} / {_pct(v12['pillar_a']['nq_closed']['em'])}` (vs. `50.3% / 17.0%` Base 9B) |
| **Serving** | `transformers` (BF16 / 4-bit NF4), `vLLM`, `cogcore` CLI / OpenAI proxy / MCP server |
| **License** | `apache-2.0` |

## Benchmarks

![Cognitive Core v1.2 Real-World Audit & Guardrails]({GH_RAW}/docs/figures/v1_2_realworld_audit.png)

### Real-World Domain & Faithfulness Panel (`n=80–300`)

| Model | `LegalQA` (y/n / F1) | `FE-CF` (Ovr) | `FE-Inc` | `FE-Unans` | `Clash` (Ovr) | `PubMedQA` | `AbstBench` | `2Wiki` F1 | `MuSiQue` F1 | `FinBench`* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{_rw_row("Qwen3.5-9B Base", b9, b9_fb)}
{_rw_row("CogCore-1.1-7.2B-Compact", v11, v11_fb)}
{_rw_row("CogCore-1.2-7.2B-Compact", v12, v12_cot, bold=True)}

*`FinBench` (`n=150`): `--no-finance-abstain` default prompt for Base `9B` (`50.7%`) and `v1.1` (`44.7%`); CoT-eliciting prompt for `v1.2` (`{_pct(v12_cot)}`). With the terse default prompt, `v1.2` scores `{_pct(v12_fb_def)}` (`6` tokens avg).*

### Multi-Hop Suite (`n=400`) & General Guardrails (`n=100`)

| Model | `RA-F1` | `MH Recall` | `MH FA` ↓ | `MH Fmt` | `IFEval` | `MMLU-R` | `BFCL` | `ARC-C` | `GSM8K` | `MBPP` | `HE+` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CogCore-1.1-7.2B-Compact` | `{_pct(v11_mh['ra_f1'])}` | `{_pct(v11_mh['recall'])}` | `{_pct(v11_mh['false_abstain_rate'])}` | `{_pct(v11_mh['format_valid_rate'])}` | `{_pct(v11_pd['ifeval']['prompt_strict_acc'], 0)}` | `{_pct(v11_pd['mmlu_redux_closed']['acc'], 0)}` | `{_pct(v11_pd['bfcl_tool_call']['exact_match'], 0)}` | `{_pct(v11_pd['arc_challenge']['acc'], 0)}` | `{_pct(v11_pd['gsm8k']['acc'], 0)}` | `{_pct(v11_pd['mbpp']['pass@1'], 0)}` | `{_pct(v11_pd['humaneval_plus']['pass@1'], 0)}` |
| **`CogCore-1.2-7.2B-Compact`** | **`{_pct(v12_mh['ra_f1'])}`** | **`{_pct(v12_mh['recall'])}`** | **`{_pct(v12_mh['false_abstain_rate'])}`** | `{_pct(v12_mh['format_valid_rate'])}` | **`{_pct(v12_pd['ifeval']['prompt_strict_acc'], 0)}`** | **`{_pct(v12_pd['mmlu_redux_closed']['acc'], 0)}`** | **`{_pct(v12_pd['bfcl_tool_call']['exact_match'], 0)}`** | **`{_pct(v12_pd['arc_challenge']['acc'], 0)}`** | **`{_pct(v12_pd['gsm8k']['acc'], 0)}`** | **`{_pct(v12_pd['mbpp']['pass@1'], 0)}`** | `{_pct(v12_pd['humaneval_plus']['pass@1'], 0)}` |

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
    {{"role": "system", "content": "Answer using ONLY the provided context. If insufficient, reply: Insufficient evidence to answer."}},
    {{"role": "user", "content": "Context: Under Policy v2026.2, breach notification is 24 hours.\\n\\nQuestion: What is the breach notification window?"}},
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

{FAMILY_NAV}

## License & Citation

Released under the **Apache License 2.0** (`apache-2.0`). See the [Cognitive Core v1.2 Technical Report PDF]({TECH_PDF_V12}) for full methodology and evaluation details.
"""


def build_3_5b_card() -> str:
    b4 = _jload(P2B / "base_qwen3_4b_realworld.json")
    b4_fb = _jload(P2B / "diag_base_4b_finbench_noabstain.json")["pillar_c"]["finance_bench"]["score"]
    v11 = _jload(P2B / "cogcore_1_1_3.5b_cal_realworld.json")
    v11_fb = _jload(P2B / "diag_3.5b_cal_finbench_noabstain.json")["pillar_c"]["finance_bench"]["score"]
    v11_mh = _jload(M11 / "cogcore_1_1_3.5b_qwen3_cal" / "eval_suite_results.json")["overall"]

    v12 = _jload(M12 / "cogcore-1.2-soup50-3.5b-qwen3" / "eval_realworld_abc_n300.json")
    v12_fb = _jload(M12 / "cogcore-1.2-soup50-3.5b-qwen3" / "eval_finbench_noabstain.json")["pillar_c"]["finance_bench"]["score"]
    v12_mh = _jload(M12 / "cogcore-1.2-soup50-3.5b-qwen3" / "eval_multihop_n400.json")["overall"]

    p3b = _jload(P3B / "results.json")["models"]
    mb = p3b["base_qwen3_4b"]["modes"]["kvcart_cas"]
    mc = p3b["cogcore_1.1_3.5b_qwen3_cal"]["modes"]["kvcart_cas"]

    p3c_path = P3C / "results.json"
    p3c_note = ""
    if p3c_path.is_file():
        p3c = _jload(p3c_path)["models"]
        if "cogcore_1.1_3.5b_qwen3_cal" in p3c:
            pa = p3c["cogcore_1.1_3.5b_qwen3_cal"]["modes"]["kvcart_cas"]["missing_abstain"]
            p3c_note = f" With prompt-aligned, strictly disjoint missing-clause replay, OOD abstention measured **`{_pct(pa)}`** (vs. `100%` on ICL/Text RAG)."

    return f"""---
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

**Compact `3.46B` laptop-ready reasoning engine with bundled `2.01 GiB` `Q4_K_M` GGUF — `19.7%` `2Wiki` (`0.0%` Base 4B), `76.3%` `PubMedQA` (`+47.3 pts`), `75.0%` `FaithEval-CF` (`0%` override), `5.3%` false abstain, and `40.0%` `LegalQA` F1.**

> **`Cognitive Core v1.2`** · [GitHub Repo]({GH_REPO}) · [v1.2 Technical Report (PDF)]({TECH_PDF_V12}) · [v1.1 Technical Report (PDF)]({TECH_PDF_V11}) · [All Cognitive Core Models]({HF_NS})

## Overview

`CogCore-1.2-3.5B-Qwen3` upgrades [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) via balanced joint multi-hop + real-document grounded calibration and linear `50/50` weight merging, shipping both BF16 `safetensors` and a verified **`2.01 GiB` `Q4_K_M.gguf`** (`107.8 t/s` prompt / `17.2 t/s` generation on CPU `llama-cli`).

Relative to unpruned `Qwen3-4B` (`4.02B`) and `CogCore-1.1-3.5B-Qwen3-Cal`:
- **Lifts grounded multi-hop & domain accuracy:** `2Wiki` rises `0.0% → 16.3% → {_pct(v12['pillar_a']['2wiki']['em'])}` EM (`{_pct(v12['pillar_a']['2wiki']['f1'])}` F1), `LegalQA` F1 rises `13.3% → {_pct(v12['pillar_c']['legal_qa']['f1'])}`, `ClashEval` rises `33.7% → 34.7% → {_pct(v12['pillar_b']['clasheval']['context_adherence'])}` (prior override down `10.3% → {_pct(v12['pillar_b']['clasheval']['prior_override'])}`), and `PubMedQA` holds **`{_pct(v12['pillar_c']['medical_pubmedqa']['acc'])}`** (`+47.3 pts` vs. Base 4B!).
- **Calibrated abstention:** Cuts `AbstentionBench` `false_abstain` from `9.3%` (`v1.1`) → **`{_pct(v12['pillar_b']['abstention_suite']['false_abstain'])}`** and boosts answerable accuracy `72.0% → {_pct(v12['pillar_b']['abstention_suite']['ans_acc'])}`.
- **Stronger multi-hop loop:** `RA-F1` improves `44.0% → {_pct(v12_mh['ra_f1'])}` (`n=400`, balanced 4 regimes).

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (uniformly `128`-aligned MLP-pruned `-21.1%`) |
| **Parameters** | `3.46B` (`6.45 GiB` BF16 safetensors; **`2.01 GiB` `Q4_K_M.gguf`**) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (pure GQA, native `llama.cpp` & `Ollama` support) |
| **Closed-Book Trivia (`TQA / NQ`)** | `{_pct(v12['pillar_a']['triviaqa_closed']['em'])} / {_pct(v12['pillar_a']['nq_closed']['em'])}` (vs. `30.3% / 10.0%` Base 4B) |
| **Serving** | `llama.cpp` (`Q4_K_M.gguf`), `Ollama`, `transformers`, `vLLM`, `cogcore` CLI / MCP |
| **License** | `apache-2.0` |

## Benchmarks

![Disk-Paged CAS .kvcart Scaling & Real Long-Doc Benchmark]({GH_RAW}/docs/figures/v1_2_cas_and_longdoc.png)

### Real-World Domain & Faithfulness Panel (`n=80–300`)

| Model | `LegalQA` (y/n / F1) | `FE-CF` (Ovr) | `FE-Inc` | `FE-Unans` | `Clash` (Ovr) | `PubMedQA` | `AbstBench` | `2Wiki` F1 | `MuSiQue` F1 | `FinBench`* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{_rw_row("Qwen3-4B Base", b4, b4_fb)}
{_rw_row("CogCore-1.1-3.5B-Cal", v11, v11_fb)}
{_rw_row("CogCore-1.2-3.5B-Qwen3", v12, v12_fb, bold=True)}

*`FinBench` (`n=150`): `--no-finance-abstain` default prompt. Multi-step financial arithmetic benefits from a step-by-step calculation prompt (see Prompting Guide).*

### Real Long-Document `.kvcart` Context (`3` SEC Filings, `~8,924` tok/book, `n=18` Qs)

Evaluated on the `3.5B-Cal` parent architecture against unpruned `Qwen3-4B`:
- **`CogCore-1.1-3.5B-Cal` `.kvcart` (`256` tok, `72 MB`):** **`{_pct(mc['acc'])}`** accuracy at **`{mc['mean_ttft_ms']:.1f} ms` TTFT (`{mc['ttft_speedup_vs_icl']:.1f}×` faster than full ICL)** and `16×` smaller memory than uncompressed Prefix KV (`1,146 MB`), vs. **`{_pct(mb['acc'])}`** for unpruned `Qwen3-4B` `.kvcart` (`{mb['mean_ttft_ms']:.1f} ms`).{p3c_note}

## Quickstart

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download cogcore/CogCore-1.2-3.5B-Qwen3 cogcore-1.2-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.2-3.5b-qwen3-q4_k_m.gguf -p "Context: Acme's 2026 retention window is 90 days.\nQuestion: What is Acme's 2026 retention window?\nAnswer:" -n 64 --temp 0 -st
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

- **Default terse `FinanceBench` spans:** Scores `{_pct(v12_fb)}` with the terse default `--no-finance-abstain` prompt (`~9.5` tokens avg); use an explicit CoT instruction for multi-step calculations, or `CogCore-1.2-7.2B-Qwen3.5-Compact` (`55.3%` CoT) for heavier table reasoning.
- **`.kvcart` scope:** Compressed `.kvcart` modules are self-studied per filing manual and excel at exact fact updates (`N=300`, `100%` recall / `100%` CF flip under `96 MB` cap). For zero-preprocessing ad-hoc questions over unseen long PDFs, pair with Text RAG via `cogcore serve` / `cogcore mcp`.
- **Intentionally low closed-book trivia:** Designed to retrieve external evidence rather than recite memorized trivia.

## Cognitive Core Model Family

{FAMILY_NAV}

## License & Citation

Released under the **Apache License 2.0** (`apache-2.0`). See the [Cognitive Core v1.2 Technical Report PDF]({TECH_PDF_V12}) for full methodology and evaluation details.
"""


def main() -> None:
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    c7 = build_7_2b_card()
    c3 = build_3_5b_card()
    p7 = CARD_DIR / "cogcore_1.2_7.2b_qwen35_compact.md"
    p3 = CARD_DIR / "cogcore_1.2_3.5b_qwen3.md"
    p7.write_text(c7, encoding="utf-8")
    p3.write_text(c3, encoding="utf-8")
    print(f"Wrote {p7} ({len(c7)} chars)")
    print(f"Wrote {p3} ({len(c3)} chars)")


if __name__ == "__main__":
    main()
