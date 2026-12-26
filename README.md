<div align="center">

<img src="docs/figures/cogcore_banner.png" width="100%" alt="Cognitive Core — Bookless Reasoning Engine & Swappable Knowledge Cartridges" />

<br/>

<p align="center">
  <a href="https://cogcore-org.github.io"><img src="https://img.shields.io/badge/Website-cogcore--org.github.io-0F766E?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Website" /></a>
  <a href="https://github.com/cogcore-org/cognitive-core/releases/tag/v2.1.0"><img src="https://img.shields.io/badge/Release-v2.1.0-0EA5E9?style=flat-square&logo=github" alt="Release v2.1.0" /></a>
  <a href="https://huggingface.co/cogcore"><img src="https://img.shields.io/badge/HuggingFace-27%20Models-F97316?style=flat-square&logo=huggingface&logoColor=white" alt="HuggingFace Models" /></a>
  <a href="docs/Cognitive_Core_v2.1_Technical_Report.pdf"><img src="https://img.shields.io/badge/Technical%20Report-v2.1%20PDF-DC2626?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="v2.1 Technical Report PDF" /></a>
  <a href="ROADMAP.md"><img src="https://img.shields.io/badge/Roadmap-v2.2%20%26%20Beyond-1E40AF?style=flat-square" alt="Project Roadmap" /></a>
  <a href="docs/Cognitive_Core_v2.0_Technical_Report.pdf"><img src="https://img.shields.io/badge/Technical%20Report-v2.0%20PDF-64748B?style=flat-square" alt="v2.0 Technical Report PDF" /></a>
  <a href="https://github.com/cogcore-org/cognitive-core/actions/workflows/ci.yml"><img src="https://github.com/cogcore-org/cognitive-core/actions/workflows/ci.yml/badge.svg" alt="CPU CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20%7C%20Llama--3.2-EAB308?style=flat-square" alt="License" /></a>
</p>

<p align="center">
  <a href="https://cogcore-org.github.io">Website</a> •
  <a href="#news">News</a> •
  <a href="#why-cognitive-core">Why Cognitive Core</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#model-zoo">Models</a> •
  <a href="#benchmarks">Benchmarks</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="ROADMAP.md">Roadmap</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

**Cognitive Core** is a family of open-weight, **fact-stripped, epistemically honest, and cartridge-swappable language models (`2.42B–7.95B`)** that drop straight into `transformers`, `vLLM`, `Ollama`, and `llama.cpp` — paired with a local CLI, OpenAI-compatible hot-swap proxy, and MCP server.

Instead of spending dense MLP parameters memorizing stale encyclopedic trivia that triggers hallucinations under conflicting context, Cognitive Core **offloads facts into swappable external cartridges**, keeps compact reasoning sharp, trusts mounted evidence under counterfactual swaps, and abstains cleanly when evidence is absent.

## News

- **[2026/12] `Cognitive Core v2.1.0`** — Released flagship drop-in cores **`CogCore-1.3-7.9B-Qwen3.5`** and **`CogCore-1.3-3.5B-Qwen3`** (`2.01 GiB` `Q4_K_M` GGUF) alongside our [v2.1 Technical Report PDF](docs/Cognitive_Core_v2.1_Technical_Report.pdf):
  - **Unconfounded `2×2` causal pruning proof:** Beats identically-trained unpruned `9B-Truth` by **`+46.5 pts`** on contradictory RAG (`FaithEval-Inc`, `p=3.5e-21`), **`+14.0 pts`** on counterfactuals (`FaithEval-CF`, `p=7.3e-4`), and **`+7.3 pts`** across all 4 multi-hop regimes (`n=400`) while removing `1.0B` parameters.
  - **Format-invariant fact verification & `Context-DPO` win:** Fixes QA-only format overfitting (`2.5% → 100.0%` `SciFact` `FAE` flip, `82.2%` accuracy), beats ACL 2025 `Context-DPO` without over-refusal (`6.7%` vs `17.3%` FA) or coding collapse (`61%` vs `40%` `MBPP`), and restores `FinanceBench` CoT (`64.7%` / `60.0%`).
- **[2026/12] `Cognitive Core v2.0.0`** — Scaled disk-paged modular KV shards (`.kvcart`, `N=1,000` facts across `100` shards, `≤96 MB` RAM cap) on both model families (**`100.0%`** recall on `Llama-3.2-2.8B`, **`97.5%`** on `Qwen3-3.5B`, `0.0%` bleed/leak), shipped the native `.kvcart` CLI/MCP runtime, and published parent bleed controls + causal `FinanceBench` CoT audit ([v2.0 PDF](docs/Cognitive_Core_v2.0_Technical_Report.pdf)).

<details>
<summary><strong>Prior Releases (<code>v1.0.0</code> – <code>v1.2.0</code>)</strong></summary>

- **[2026/12] `Cognitive Core v1.2.0`** — Released `CogCore-1.2-7.2B-Qwen3.5-Compact` and `CogCore-1.2-3.5B-Qwen3` (`2.01 GiB` GGUF): cut false abstention `12.7% → 5.3%`, lifted `LegalQA` to `58.8%`, validated `.kvcart` on `~9k`-token SEC filings (`22.9×` TTFT). ([v1.2 PDF](docs/Cognitive_Core_v1.2_Technical_Report.pdf))
- **[2026/12] `Cognitive Core v1.1.0`** — Released `5` multi-hop swappable-cartridge models (`3` GGUFs) and the `cogcore` live-swap CLI / OpenAI proxy / MCP server. ([v1.1 PDF](docs/Cognitive_Core_v1.1_Technical_Report.pdf))
- **[2026/12] `Cognitive Core v1.0.0`** — Initial public release of `18` HuggingFace repos (`8` uniformly pruned drop-in cores, `5` unpruned `Truth` controls, `5` early `v0.1` prototypes). ([v1.0 PDF](docs/Cognitive_Core_v1.0_Technical_Report.pdf))

</details>

## Why Cognitive Core?

| Core Capability | Mechanism | Verified Impact |
| :--- | :--- | :--- |
| **Causally Verified Fact-Stripping (`v2.1`)** | Uniform `128`-aligned MLP width pruning (`-20.8%`) + zero-overlap multi-format calibration | Beats identically-trained unpruned `9B-Truth` by **`+46.5 pts`** `FaithEval-Inc` (`p=3.5e-21`), **`+14.0 pts`** `FaithEval-CF` (`p=7.3e-4`), and **`+7.3 pts`** `n=400` Multi-Hop `RA-F1` at `-1.0B` params |
| **Format-Invariant Evidence Grounding** | Joint QA abstention + 3-way NLI (`SciFact` / `VitaminC` `FAE`) + CoT preservation | Fixes QA-only format overfitting (`2.5% → 100.0%` `SciFact` `FAE` flip, `82.2%` `SciFact` acc, **`2.7%` FA**, `64.7%` `FinanceBench` CoT, `92%` `GSM8K`) |
| **Beats `Context-DPO` Without Collapse** | Pruned core + balanced multi-format grounding vs. unpruned ACL 2025 `Context-DPO` | Cuts false abstention **`17.3% → 6.7%`** (`p=4.5e-3`), avoids coding collapse (**`61%` vs `40%` `MBPP`**, `p=3.0e-3`), and hits `8/8` on live `cogcore diff` |
| **Disk-Paged Modular KV (`v2.0`)** | `CAS` `.kvcart` shards rotated NVMe ↔ VRAM behind a `3`-way router + CLI/MCP runtime | Scales to **`N=1,000` (`100` shards)**: **`100.0%` / `97.5%` recall**, **`0.0%` leak/bleed**, `28–36 MB` res. (`15.5–22.4 ms` fetch), **`+20–23 pts`** `K=2` composition |

## Architecture

<p align="center">
  <img src="docs/figures/cogcore_architecture.png" width="100%" alt="Cognitive Core Architecture — Bookless Reasoning Engine + 3-Way Router + Swappable Knowledge Cartridges" />
  <br/>
  <em>Decoupled "CPU + Hard Drive" runtime: pure logic bypasses memory, factual queries mount swappable cartridges (<code>.cartridge</code> RAG or disk-paged <code>.kvcart</code> NVMe shards ≤96 MB), and missing evidence triggers strict abstention.</em>
</p>

**10-Second Live Hot-Swap Example** (same frozen core, zero retraining, zero stale bleed):

```text
[mount security_policy_2025.cartridge]   "What is the breach notification window?"   →  72 hours
[swap  security_policy_2026.cartridge]   "What is the breach notification window?"   →  24 hours  (0% 2025 bleed)
[missing clause in policy]               "Policy on personal crypto wallets?"        →  Insufficient evidence to answer.
[unplugged math bypass]                  "What is 17 * 24?"                          →  408       (0 ms retrieval)
```

> **Try it in 30 seconds (no GPU needed):** Run `cogcore demo` or explore the [**Real-World Cookbooks (`examples/`)**](examples/README.md) — versioned InfoSec policies, multi-client legal MSAs, Ollama `Modelfile`s, and Claude Desktop / Cursor MCP setup.

## Model Zoo

> **Versioning Guide:** Code/Report releases (`v2.x`) track runtime & research milestones; drop-in Transformer model weights stay on **`CogCore-1.x`** (`1.0 → 1.3`) to guarantee unchanged architecture compatibility across `Ollama`, `llama.cpp`, `vLLM`, and `transformers`.

**Which Model Should I Pick?**
- **Best overall flagship (GPU / server):** [`CogCore-1.3-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.3-7.9B-Qwen3.5) (`82.2%` `SciFact` / `100%` `FAE`, `64.5%` `FE-Inc`, `85.0%` `FE-CF` w/ `0%` ovr, `85.3%` `AbstBench` w/ `2.7%` FA, `64.7%` `FinBench` CoT, `92%` `GSM8K`, `90%` `ARC-C`, `89%` `BFCL`)
- **Best local laptop (`Ollama` / `llama.cpp` GGUF):** [`CogCore-1.3-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.3-3.5B-Qwen3) (`2.01 GiB` GGUF, `100%` `SciFact` `FAE`, `75.0%` `AbstBench`, `60.0%` `FinBench` CoT, `89%` `BFCL`, `6.7%` `CAS` bleed, `8/8` `cogcore diff`)
- **Strictest compliance / lowest multi-hop override:** [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) (`1.0%` multi-hop override, `93.0%` missing-hop abstention)
- **Smallest edge (`<2 GB` RAM/disk):** [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) (`1.73 GiB` GGUF, `2.0%` override, `77%` BFCL)

### Recommended: `CogCore-1.3` Multi-Format Flagships (`v2.1`, `2` Models)

| Model | Base | Params | `SciFact` (`FAE`) | `FE-Inc / CF` | `AbstBench` (`FA`) | `FinCoT / GSM8K` | Serving / GGUF | Links |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **[`CogCore-1.3-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.3-7.9B-Qwen3.5)** ★ | `Qwen3.5-9B` | `7.95B` | **`82.2%`** (`100%`) | **`64.5% / 85.0%`** | **`85.3%`** (`2.7%`) | **`64.7% / 92%`** | BF16 / NF4 / `vLLM` | [Card](docs/hf_cards/cogcore_1.3_7.9b_qwen35.md) |
| **[`CogCore-1.3-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.3-3.5B-Qwen3)** | `Qwen3-4B` | `3.46B` | `71.6%` (`100%`) | **`41.5% / 71.5%`** | `75.0%` (`6.7%`) | **`60.0% / 83%`** | **`2.01 GiB` GGUF** | [Card](docs/hf_cards/cogcore_1.3_3.5b_qwen3.md) |

<details>
<summary><strong><code>CogCore-1.2</code> Balanced Real-World Family (<code>2</code> Models)</strong></summary>

<br/>

| Model | Base | Params | `LegalQA` | `FE-CF` (Ovr) | `AbstBench` (FA) | Serving / GGUF | Links |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| [`CogCore-1.2-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.2-7.2B-Qwen3.5-Compact) | `Qwen3.5-9B` | `7.24B` | **`58.8%`** | **`88.0%`** (`0%`) | **`84.7%`** (`5.3%`) | BF16 / NF4 / `vLLM` | [Card](docs/hf_cards/cogcore_1.2_7.2b_qwen35_compact.md) |
| [`CogCore-1.2-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.2-3.5B-Qwen3) | `Qwen3-4B` | `3.46B` | `40.0%` | **`75.0%`** (`0%`) | `67.3%` (`5.3%`) | **`2.01 GiB` GGUF** | [Card](docs/hf_cards/cogcore_1.2_3.5b_qwen3.md) |

</details>

<details>
<summary><strong><code>CogCore-1.1</code> Multi-Hop Swappable-Cartridge Family (<code>5</code> Models)</strong></summary>

<br/>

All five models hit **`0.0%` `FaithEval` parametric override** and **`100.0%` `Long-Context Needle`**.

| Model | Base | Params | `RA-F1` ↑ | `FE-CF` (Ovr) | Serving / GGUF | Links |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| [`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact) | `Qwen3.5-9B` | `7.24B` | **`47.0%`** | **`84.0%`** (`0%`) | BF16 / NF4 / `vLLM` | [Card](docs/hf_cards/cogcore_1.1_7.2b_qwen35_compact.md) |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | `Qwen3.5-9B` | `7.95B` | `45.5%` | `82.0%` (`0%`) | BF16 / NF4 / `vLLM` | [Card](docs/hf_cards/cogcore_1.1_7.9b_qwen35.md) |
| [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) | `Qwen3-4B` | `3.46B` | `44.0%` | `74.0%` (`0%`) | **`2.01 GiB` GGUF** | [Card](docs/hf_cards/cogcore_1.1_3.5b_qwen3_cal.md) |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) *(strict)* | `Qwen3-4B` | `3.46B` | `41.0%` | `50.0%` (`0%`) | **`2.01 GiB` GGUF** | [Card](docs/hf_cards/cogcore_1.1_3.5b_qwen3.md) |
| [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) *(edge)* | `Llama-3.2-3B` | `2.78B` | `19.8%` | `69.0%` (`0%`) | **`1.73 GiB` GGUF** | [Card](docs/hf_cards/cogcore_1.1_2.8b_llama32.md) |

</details>

<details>
<summary><strong><code>CogCore-1</code> Drop-In Family (<code>v1.0</code>, <code>8</code> uniformly pruned models across <code>3</code> architectures)</strong></summary>

<br/>

| Model | Base | MLP Trim | Params | `TQA / NQ` ↓ | `FE-CF` ↑ | `Abst` (FA) | `GSM8K / MATH` | Footprint / GGUF | Card |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| [`CogCore-1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1-7.9B-Qwen3.5) | `Qwen3.5-9B` | `-20.8%` | `7.95B` | `13% / 10%` | **`85.0%`** | **`89.0%`** (`8%`) | **`91% / 78%`** | `7.22 GB` NF4 | [Card](docs/hf_cards/cogcore_1_7.9b_qwen35.md) |
| [`CogCore-1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-7.2B-Qwen3.5-Compact) | `Qwen3.5-9B` | `-35.4%` | `7.24B` | `5% / 5%` | `63.0%` | `83.0%` (`16%`) | `87% / 72%` | `6.86 GB` NF4 | [Card](docs/hf_cards/cogcore_1_7.2b_qwen35_compact.md) |
| [`CogCore-1-3.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-3.2B-Qwen3.5-Compact) | `Qwen3.5-4B` | `-36.1%` | `3.39B` | `6% / 2%` | `79.0%` | `79.0%` (`14%`) | `82% / 58%` | `6.38 GB` BF16 | [Card](docs/hf_cards/cogcore_1_3.2b_qwen35_compact.md) |
| [`CogCore-1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1-3.5B-Qwen3) | `Qwen3-4B` | `-21.1%` | `3.46B` | **`1% / 0%`** | `73.0%` | `73.0%` (`10%`) | `84% / 63%` | `2.01 GB` GGUF | [Card](docs/hf_cards/cogcore_1_3.5b_qwen3.md) |
| [`CogCore-1-3.0B-Qwen3-Compact`](https://huggingface.co/cogcore/CogCore-1-3.0B-Qwen3-Compact) | `Qwen3-4B` | `-38.2%` | `3.00B` | `3% / 0%` | `79.0%` | `71.0%` (`28%`) | `81% / 52%` | `1.84 GB` GGUF | [Card](docs/hf_cards/cogcore_1_3.0b_qwen3_compact.md) |
| [`CogCore-1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1-2.8B-Llama3.2) | `Llama-3.2-3B` | `-20.3%` | `2.78B` | `8% / 4%` | `70.0%` | `69.0%` (`4%`) | `68% / 31%` | `1.74 GB` GGUF | [Card](docs/hf_cards/cogcore_1_2.8b_llama32.md) |
| [`CogCore-1-2.3B-Llama3.2-Compact`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Compact) | `Llama-3.2-3B` | `-37.5%` | `2.42B` | `10% / 0%` | `51.0%` | `67.0%` (`16%`) | `55% / 18%` | `1.43 GB` GGUF | [Card](docs/hf_cards/cogcore_1_2.3b_llama32_compact.md) |
| [`CogCore-1-2.3B-Llama3.2-Strict`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Strict) | `Llama-3.2-3B` | `-37.5%` | `2.42B` | `8% / 0%` | `36.0%` | `65.0%` (`42%`) | `62% / 20%` | `1.43 GB` GGUF | [Card](docs/hf_cards/cogcore_1_2.3b_llama32_strict.md) |

</details>

<details>
<summary><strong>Unpruned <code>Truth</code>-Calibrated Baselines (<code>v1.0</code>, <code>5</code> drop-in reference models)</strong></summary>

<br/>

- [`CogCore-1-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-9B-Qwen3.5-Truth) ([card](docs/hf_cards/cogcore_1_9b_qwen35_truth.md))
- [`CogCore-1-4B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3.5-Truth) ([card](docs/hf_cards/cogcore_1_4b_qwen35_truth.md))
- [`CogCore-1-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth) ([card](docs/hf_cards/cogcore_1_4b_qwen3_truth.md))
- [`CogCore-1-4B-Qwen3-Truth-MaxConflict`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth-MaxConflict) ([card](docs/hf_cards/cogcore_1_4b_qwen3_truth_maxconflict.md))
- [`CogCore-1-3B-Llama3.2-Truth`](https://huggingface.co/cogcore/CogCore-1-3B-Llama3.2-Truth) ([card](docs/hf_cards/cogcore_1_3b_llama32_truth.md))

</details>

<details>
<summary><strong>Early Non-Uniform Prototypes (<code>v0.1</code>, <code>5</code> models — require <code>load_pruned_model</code>)</strong></summary>

<br/>

- [`CogCore-0.1-6.5B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform) ([card](docs/hf_cards/cogcore_0.1_6.5b_qwen35_nonuniform.md))
- [`CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup) ([card](docs/hf_cards/cogcore_0.1_6.5b_qwen35_nonuniform_soup.md))
- [`CogCore-0.1-3.8B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-3.8B-Qwen3.5-NonUniform) ([card](docs/hf_cards/cogcore_0.1_3.8b_nonuniform.md))
- [`CogCore-0.1-2.2B-Llama3.2-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-2.2B-Llama3.2-NonUniform) ([card](docs/hf_cards/cogcore_0.1_2.2b_nonuniform.md))
- [`CogCore-0.1-1.9B-SmolLM3-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-1.9B-SmolLM3-NonUniform) ([card](docs/hf_cards/cogcore_0.1_1.9b_nonuniform.md))

</details>

## Benchmarks

### Unconfounded `2×2` Causal Proof, Multi-Format Calibration & `Context-DPO` (`v2.1`)

<p align="center">
  <img src="docs/figures/cogcore_v2_1_causal_2x2.png" width="100%" alt="Cognitive Core v2.1 — Unconfounded 2x2 Causal Proof and n=400 Multi-Hop Suite" />
  <br/>
  <em>Left: Unconfounded 2×2 causal pruning proof on Qwen3.5-9B → CogCore-1.3-7.9B (identical 300-step recipe, 95% Wilson CIs). Right: n=400 swappable-cartridge multi-hop suite where pruned 7.9B beats unpruned 9B-Truth across all four regimes.</em>
</p>

<p align="center">
  <img src="docs/figures/cogcore_v2_1_format_and_dpo.png" width="100%" alt="Cognitive Core v2.1 — Abstention Format-Overfitting Cure and External Context-DPO Baseline" />
  <br/>
  <em>Left: QA-only abstention training (v1.2-7.2B) collapsed to 2.5% on SciFact FAE evidence-ablation; zero-overlap multi-format calibration restores 100.0% FAE flip and 82.2% SciFact accuracy. Right: CogCore-1.3 vs. ACL 2025 Context-DPO 4B.</em>
</p>

- **Cross-scale causal pruning win (`9B → 7.9B` & `4B → 3.5B`):** Under the identical `300`-step recipe, pruned `CogCore-1.3-7.9B` (`-1.0B` params, `14.7%/6.7%` trivia vs. `52.7%/18.3%`) beats unpruned `9B-Truth` by **`+46.5 pts`** on `FaithEval-Inc` (`p=3.5e-21`), **`+14.0 pts`** on `FaithEval-CF` (`p=7.3e-4`), **`+7.3 pts`** `n=400` Multi-Hop `RA-F1`, and cuts false abstention to **`2.7%`** while restoring `FinanceBench` CoT (**`64.7%`**) and `GSM8K` (**`92%`**). Replicated at `4B → 3.5B` (`+25.0 pts` `FE-Inc`, `p=3.6e-8`; `CAS` `N=100` bleed cut `16.7% → 6.7%`).
- **Live verified `cogcore diff` (`8` hard strict-RAG + `FAE` cases):** `CogCore-1.3-7.9B` scores **`8/8`** vs. `Qwen3.5-9B Base` **`5/8`** (Base fails two `FAE` medical-prior probes and blends contradictory launch logs); `CogCore-1.3-3.5B` scores **`8/8`** vs. `Qwen3-4B Base` **`7/8`** and unpruned `4B-Truth` **`7/8`**.

<p align="center">
  <img src="docs/figures/cogcore_diff_terminal.png" width="96%" alt="Verified live cogcore diff terminal output comparing Qwen3.5-9B Base (5/8) vs. CogCore-1.3-7.9B (8/8)" />
  <br/>
  <em>Live verified <code>cogcore diff</code> output under identical greedy prompts: <code>CogCore-1.3-7.9B</code> passes <code>8/8</code> while unpruned <code>Qwen3.5-9B</code> Base fails <code>3/8</code> on medical priors and contradictory logs.</em>
</p>

<details>
<summary><strong>Prior <code>v1.2</code> Real-World Grounding &amp; Guardrails Panel</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/v1_2_realworld_audit.png" width="100%" alt="Cognitive Core v1.2 Real-World Audit & Guardrails" />
  <br/>
  <em>Earlier v1.2 panel (n=80–300, 0% FaithEval override) and general guardrails vs. v1.1 (n=100).</em>
</p>

- Cut false abstention `12.7% → 5.3%`, lifted `LegalQA` to `58.8%`, `FaithEval-CF` to `88.0%`, and exposed the `FinanceBench` CoT & `SciFact FAE` format-overfitting gaps resolved in `v2.1`.

</details>

### Disk-Paged Modular KV Cartridges (`CogCore-2.0`: `N=1,000`, Multi-Shard & Controls)

<p align="center">
  <img src="docs/figures/cogcore_2_n1000_cross_arch.png" width="100%" alt="Cognitive Core v2.0 — Cross-Architecture CAS N=1,000 Scaling and Multi-Shard Composition" />
  <br/>
  <em>CAS 10-fact shards scaled to N=1,000 under 96 MB cap across Llama-3.2-2.8B and Qwen3-3.5B (left) and simultaneous K=1..4 multi-shard composition (right).</em>
</p>

<p align="center">
  <img src="docs/figures/cogcore_2_controls_and_cot.png" width="100%" alt="Cognitive Core v2.0 — Parent Bleed Controls, Cross-Arch Composition, and Causal FinanceBench CoT Audit" />
  <br/>
  <em>Unpruned parent bleed controls at N=100 (left), cross-arch multi-shard composition (center), and causal FinanceBench CoT progression (right).</em>
</p>

- **Cross-architecture `N=1,000` under `96 MB` RAM cap:** `CogCore-1.1-2.8B-Llama3.2` hits **`100.0%` recall (`40/40`) / `100.0%` CF flip / `0.0%` bleed & leak** (`28 MB` res., `15.5 ms` fetch); `CogCore-1-3.5B-Qwen3` hits **`97.5%` recall (`29.5×` vs. `v1.0`'s `3.3%` monolithic KV cliff) / `90.0%` CF flip / `0.0%` bleed & leak** (`36 MB` res., `22.4 ms` fetch).
- **Multi-shard composition & live policy hot-swap:** Distractor-mixed `CAS` lifts `K=2` by **`+23.3 pts`** (`Qwen3-3.5B`: `60.0% vs 36.7%`) and **`+20.0 pts`** (`Llama-3.2-2.8B`: `66.7% vs 46.7%`) with **`100.0%` disjoint OOD abstention** across all `K=1..4`. Live `2025 → 2026` Markdown security policy `.kvcart` hot-swap replicates cleanly on both families (`18 MB` / `14 MB` resident).
- **Honest controls & negative findings:** At `N=100`, unpruned parents show **`13.3%` (`Qwen3-4B`)** and **`3.3%` (`Llama-3.2-3B`)** bleed vs. **`0.0%`** on `v1.0-3.5B` and `v1.1-2.8B`, while lower-abstention **`v1.2-3.5B`** regresses to **`16.7%` bleed**. On `FinanceBench` CoT (`n=150`), causal ablation (`Base 66.7% → v1.0 58.7% → v1.1-Cal 61.3% → v1.2b Clean 51.3% → v1.2 44.0%`) isolates terse short-span SFT (not pruning). Single-pass amortized Perceiver KV compaction hit `0.0%` at `600` steps and was terminated cleanly at Phase 0.

<details>
<summary><strong><code>v1.2</code> <code>CAS</code> <code>N=300</code> &amp; Real Long-Doc SEC Filing <code>.kvcart</code> Baseline</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/v1_2_cas_and_longdoc.png" width="100%" alt="Disk-Paged CAS .kvcart Scaling & Real Long-Doc Benchmark" />
  <br/>
  <em>Earlier v1.2 milestone: CAS 10-fact shards at N=300 under 96 MB cap (left) and real ~9k-token SEC filing manuals comparing ICL, Text RAG, Prefix KV, and .kvcart (right).</em>
</p>

- **Exact `N=300` recall under `96 MB` cap:** `10`-fact `CAS` `.kvcart` shards hit **`100.0%` recall**, **`100.0%` CF flip**, **`0.0%` old leak**, and **`3.3%` bleed** (`18.1 ms` route+NVMe fetch).
- **Real long-doc speedup with `100.0%` disjoint abstention:** On `~9.3k`-token SEC filings (`n=12`, strictly disjoint missing-clause eval), self-studied `72 MB` `.kvcart` on `CogCore-1.1-3.5B-Cal` hits **`50.0%` acc** (`2×` unpruned `Qwen3-4B`), **`100.0%` disjoint OOD abstention**, **`50.0%` CF flip (`0%` leak)**, and **`22.9×` TTFT speedup** vs. full-context ICL.

</details>

<details>
<summary><strong>Multi-Hop Swappable Cartridges (<code>CogCore-1.1</code>, <code>n=400</code>)</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/cogcore_1_1_multihop_comparison.png" width="100%" alt="Cognitive Core v1.1 Multi-Hop Cartridge Comparison" />
  <br/>
  <em>Disjoint n=400 four-regime multi-hop suite (left) and n=100 four-pillar retention & honesty-recall dial (right).</em>
</p>

- **`CogCore-1.1-7.2B-Qwen3.5-Compact` leads every model:** **`47.0%` `RA-F1`** (`+27.1 pts` vs. `v1.0`), **`21.0%` `CF Swap`**, **`84.0%` `FE-CF`** (`0%` override), **`85.0%` `AbstentionBench`** (`8%` false abstain), **`89%` `BFCL`**, and **`100%` `Needle`**.
- **Clean honesty-recall dial & honest scaling limit:** On `3.5B-Qwen3`, tuning courage moves from `1.0%` override / `93.0%` abstain (`strict`) to `44.0%` `RA-F1` / `14.0%` `FA` (`cal`). Smaller `2.8B-Llama3.2` hits `94%` format validity and `2.0%` override, but remains math-bound (`19.8%` `RA-F1`, `24%` `MATH-500`).

<details>
<summary><strong>Full <code>n=400</code> Multi-Hop & <code>n=100</code> 4-Pillar Numbers (<code>CogCore-1.1</code>)</strong></summary>

<br/>

| Model | `RA-F1` | `CF Acc` | `Ovr` | `GMH` | `Abs` | `FA` | `Math Bypass` | `Fmt` | `GSM8K` | `MATH` | `BFCL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` Base (pre-1.1) | `30.0%` | `4.0%` | `4.0%` | `12.0%` | `39.0%` | `10.3%` | `60.0%` | `69.0%` | `89%` | `69%` | `72%` |
| Unpruned `4B` AWA-RL Ctrl | `45.3%` | `19.0%` | `12.0%` | **`37.0%`** | `65.0%` | `28.0%` | `62.0%` | `92.5%` | — | — | — |
| **`CogCore-1.1-7.2B-Compact`** | **`47.0%`** | **`21.0%`** | `9.0%` | `25.0%` | `81.0%` | `35.3%` | `74.0%` | **`99.5%`** | `84%` | `61%` | **`89%`** |
| `CogCore-1.1-7.9B-Qwen3.5` | `45.5%` | `15.0%` | `13.0%` | `30.0%` | `76.0%` | `31.7%` | **`75.0%`** | **`99.5%`** | **`86%`** | **`72%`** | `88%` |
| `CogCore-1.1-3.5B-Qwen3-Cal` | `44.0%` | `19.0%` | `8.0%` | `28.0%` | `58.0%` | `28.3%` | `71.0%` | `94.8%` | **`86%`** | `61%` | `65%` |
| `CogCore-1.1-3.5B-Qwen3` | `41.0%` | `9.0%` | **`1.0%`** | `11.0%` | **`93.0%`** | `51.7%` | `68.0%` | `94.3%` | `85%` | `60%` | `67%` |
| `CogCore-1.1-2.8B-Llama3.2` | `19.8%` | `11.0%` | `2.0%` | `17.0%` | `80.0%` | `57.0%` | `14.0%` | `94.0%` | `53%` | `24%` | `77%` |

</details>

<details>
<summary><strong>Preliminary Disk-Paged KV Preview (<code>CogCore-2</code>)</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/cogcore_2_cas_preview.png" width="100%" alt="CogCore-2 Preview: Disk-Paged Modular KV Cartridges (CAS)" />
  <br/>
  <em>Early v1.1 preview curves: 25-fact shards reach N=1,000 facts; 10-fact shards match Open-Book RAG at N=30/100/300.</em>
</p>

</details>

<details>
<summary><strong>Cross-Scale <code>~20%</code> Uniform MLP Pruning Frontier & Multi-Seed Audit (<code>v1.0</code>)</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/pareto_frontier.png" width="100%" alt="Cross-Scale ~20% Uniform MLP Pruning Sweet Spot" />
</p>

- Trimming `~20%` of MLP width replicates 3-for-3 (`Qwen3.5-9B`, `Qwen3-4B`, `Llama-3.2-3B`), slashing trivia while holding or beating base reasoning (`MATH-500 +4 pts` on `7.9B`, `+3 pts` on `2.8B`).
- **Honest variance note:** On `Qwen3-4B` (3 seeds, `-38.2%` MLP), single-seed `MATH-500` differences between contrastive and reasoning-weighted pruning fall within seed variance (`47.3 ± 3.1%` vs. `54.0 ± 6.9%`), while contrastive scoring holds a zero-variance **`+2.7 pt` `GSM8K` edge**.

</details>

## Quickstart

### Cartridge Formats: `.cartridge` vs. `.kvcart`

| Format | Status | Backends | Install Footprint | Best For |
| :--- | :---: | :--- | :--- | :--- |
| **`.cartridge`** *(SQLite FTS5 + optional vectors)* | **Production Ready** | Ollama, `llama.cpp`, `vLLM`, OpenAI API, MCP | Pure Python (`<5 MB`, Python `3.10+`) | Drop-in local RAG, live hot-swap proxy, MCP servers |
| **`.kvcart`** *(disk-paged modular KV)* | **Research Preview** | PyTorch / HuggingFace (`CUDA` recommended) | `cogcore[kv]` (`torch` + `transformers`) | Bounded-RAM (`≤96 MB`) prefix-KV scaling & TTFT benchmarks |

### 1. Run Locally in 1 Command (`Ollama` & Live Base-vs-CogCore Diff)

```bash
# Run the 2.01 GiB quantized CogCore-1.3-3.5B checkpoint directly in Ollama
ollama run hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M

# Compare unpruned Qwen3-4B vs. CogCore-1.3-3.5B side-by-side on strict-RAG + FAE probes
pip install git+https://github.com/cogcore-org/cognitive-core.git
ollama pull qwen3:4b
cogcore diff
```

### 2. Live-Swap Cartridge CLI, OpenAI Proxy & MCP Server (`Pure Python 3.10+`)

```bash
# Lightweight pure-Python install (zero PyTorch/Transformers download for .cartridge, proxy, or MCP)
pip install git+https://github.com/cogcore-org/cognitive-core.git

# Pack local .txt/.md/.pdf/.jsonl docs into a swappable .cartridge file
cogcore pack examples/use_cases/versioned_policy/security_policy_2026_amended.md -o policy_2026.cartridge --name "Security Policy 2026.2"
cogcore info policy_2026.cartridge
cogcore query policy_2026.cartridge "What is the breach notification window?"

# OpenAI-compatible proxy with hot-swappable cartridges in front of Ollama, vLLM, or llama-server
cogcore serve --backend http://127.0.0.1:11434/v1 --model hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M --cartridge policy_2026.cartridge

# MCP stdio server exposing cartridge mount/swap/unplug/query tools
cogcore mcp --cartridge policy_2026.cartridge
```

<details>
<summary><strong>Research Preview: Disk-Paged <code>.kvcart</code> Runtime (<code>cogcore[kv]</code>)</strong></summary>

<br/>

```bash
pip install "cogcore[kv] @ git+https://github.com/cogcore-org/cognitive-core.git"

# Native disk-paged .kvcart KV cartridges (CPU demo://kv-offline smoke test or local HF model)
cogcore kv-pack ./examples/use_cases/versioned_policy/security_policy_2025.md -o policy_2025.kvcart --model demo://kv-offline
cogcore kv-info policy_2025.kvcart
cogcore kv-query policy_2025.kvcart "What is the breach notification window?" --model demo://kv-offline
cogcore mcp --kv-cartridge policy_2025.kvcart   # enables kv_mount / kv_swap / kv_unplug / kv_status tools
python examples/scripts/kv_cartridge_hotswap.py
```

</details>

### 3. Local GGUF (`llama.cpp` — Bundled on HF)

```bash
hf download cogcore/CogCore-1.3-3.5B-Qwen3 cogcore-1.3-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.3-3.5b-qwen3-q4_k_m.gguf -p "Context: Acme's 2026 retention window is 90 days.
Question: What is Acme's 2026 retention window?
Answer:" -n 64 --temp 0 -st
```

### 4. Python `transformers` (BF16 / 4-Bit NF4) & `vLLM`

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
```

```bash
vllm serve cogcore/CogCore-1.3-7.9B-Qwen3.5 --dtype bfloat16 --max-model-len 8192
```

<details>
<summary><strong>Prompting Guide (<code>CogCore-1.3</code> Grounded QA, Fact Verification, CoT &amp; Multi-Hop)</strong></summary>

<br/>

- **Grounded QA & Conflict (`CogCore-1.3`):** `"Answer the question concisely using ONLY the provided context. Do NOT rely on outside knowledge or prior assumptions. If the context is insufficient or contradictory, reply exactly: Insufficient evidence to answer."`
- **3-Way Claim Verification (`SUPPORTED / REFUTED / NOT ENOUGH INFO`):** `"You are a strict evidence-grounded fact verifier. Using ONLY the provided evidence text (ignore outside knowledge), classify the claim with exactly ONE label: SUPPORTED, REFUTED, or NOT ENOUGH INFO. Reply with only the label."`
- **Multi-Step Financial / Numeric QA:** Append `"Show your brief step-by-step calculation first, then state the final numeric answer clearly."`
- **Multi-Hop Cartridge Loop (`CogCore-1.1` / `1.3`):** Instruct the model to emit `<think>...</think><search>focused query</search>` and inject snippets inside `<result>...</result>` until `<answer>...</answer>`.

</details>

## Roadmap

> **Full Roadmap & Graduation Criteria:** See [**`ROADMAP.md`**](ROADMAP.md) for the complete milestone matrix, `v2.2` `14B → ~11.9B` plan, and `CogCore-2.x` decision gate.

- [x] **`v1.0.0`:** Cross-scale `~20%` uniform MLP pruning family (`18` HF repos + `5` GGUFs + NeurIPS Technical Report).
- [x] **`v1.1.0`:** Multi-hop cartridge RLVR (`Search-R1` + `AWA-RL` + `ZeroSearch`), `5` HF repos + `3` GGUFs, and `cogcore` CLI / OpenAI proxy / MCP server.
- [x] **`v1.2.0`:** Balanced real-world grounded calibration (`50/50` merge, `FA 12.7% → 5.3%`, `LegalQA 58.8%`, `FinBench CoT 55.3%`), `CAS` `N=300` (`100%` recall/CF flip), and real SEC filing `.kvcart` validation (`100%` disjoint abstention, `22.9×` TTFT).
- [x] **`v2.0.0`:** Cross-architecture `CAS` `.kvcart` scaling to `N=1,000` (`100.0%` `Llama-3.2-2.8B`, `97.5%` `Qwen3-3.5B`, `0.0%` leak/bleed, `≤96 MB` cap), `K=1..4` multi-shard composition, parent bleed controls, causal `FinanceBench` CoT audit, and native `.kvcart` CLI / MCP runtime + cookbook.
- [x] **`v2.1.0`:** Unconfounded cross-scale `2×2` causal pruning proof (`+46.5 pts` `FE-Inc`, `+14.0 pts` `FE-CF`, `+7.3 pts` `n=400` Multi-Hop `RA-F1`), Abstention Format-Overfitting discovery & multi-format cure (`100%` `SciFact` `FAE`, `82.2%` `SciFact` acc), external ACL 2025 `Context-DPO` comparison, CoT & `CAS`-bleed recovery, pure-Python `>=3.10` packaging, and `CogCore-1.3` flagships (`7.9B` & `3.5B` `2.01 GiB` GGUF).
- [ ] **`v2.2.0`:** Scale the verified `v2.1` multi-format recipe to `Qwen3-14B → ~11.9B` pure-GQA GGUF + matched `14B-Truth` control (`3`-scale `2×2` proof) and add `RAGTruth` / `ConFiQA` external evals.
- [ ] **`CogCore-2.x`:** Native KV-trained core weights and `llama.cpp` / `vLLM` prefix-KV serving for production `.kvcart`.

## Repository Structure

```text
cognitive-core/
├── src/cogcore/      # Core library (pruning, memory, runtime, rl, envs, eval, cli.py)
├── examples/         # Real-world cookbooks (versioned policy, legal MSAs, Ollama, MCP)
├── scripts/          # Training, evaluation, figure/card generators, HF release stager
├── tests/            # CPU verification suite (CI-verified green)
├── configs/          # Canonical v1.1 / v1.2 / v1.3 / v2 configs + reference baselines
├── docs/             # Documentation hub, v2.1/v2.0/v1.2/v1.1/v1.0 Technical Report PDFs, hf_cards/, figures/
├── ROADMAP.md        # Public milestone roadmap (v1.0 -> v2.2 & CogCore-2.x gate)
├── CONTRIBUTING.md   # Contributor setup & PR hygiene checklist
└── SECURITY.md       # Local-first security & reporting policy
```

## License & Attribution

- **Code:** Licensed under the [Apache License 2.0](LICENSE).
- **Model Weights:** `Qwen3.5`, `Qwen3`, and `SmolLM3` derivatives are **Apache-2.0**. All `Llama-3.2-3B-Instruct` derivatives (`CogCore-1.1-2.8B-Llama3.2`, `CogCore-1-2.8B-Llama3.2`, `CogCore-1-2.3B-Llama3.2-Compact`, `CogCore-1-2.3B-Llama3.2-Strict`, `CogCore-1-3B-Llama3.2-Truth`, `CogCore-0.1-2.2B-Llama3.2-NonUniform`) are **Built with Llama** under the **Meta Llama 3.2 Community License** (`llama3.2`).

## Citation

```bibtex
@misc{cogcore2026v21,
  title={Cognitive Core v2.1: Causal Proof of Fact-Stripped Pruning, Format-Invariant Abstention, and Outperforming Context-DPO},
  author={{CogCore Team}},
  year={2026},
  howpublished={\url{https://github.com/cogcore-org/cognitive-core}},
  note={Technical Report v2.1.0}
}
```
