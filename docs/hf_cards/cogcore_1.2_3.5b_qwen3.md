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
- ollama
- rag
- fact-checking
- abstention
- linear-probes
- pruned
---
# `CogCore-1.2-3.5B-Qwen3`

Flagship **`3.60B`** (`3,597,794,816` params; repo ID preserved for compatibility) drop-in laptop/edge Apache-2.0 reasoning core built from untouched `Qwen/Qwen3-4B` with **code-protected uniform MLP width compaction** (`9728 -> 8192`, `-15.8%` MLP / `-10.56%` total), bundled with a verified **`2.08 GiB` `Q4_K_M` GGUF** (`1,483.2 tok/s` prefill / `234.9 tok/s` gen on `llama.cpp`) and **`<1 ms` portable linear probes** (`29 KB` `.npz`).

- **Strongest `3.5B` reasoning & code retention across 3 seeds:** **`83.83% ± 1.04%`** `GSM8K`, **`56.83% ± 0.58%`** `MBPP` (`+5.8 pp` vs. `v1.1`), **`92.00% ± 0.50%`** `BFCL`, and **`65.5%`** `MATH-500@1024` (statistically tied vs. Dense `4B`, `-5.0 pp`, CI `[-11.0, +1.0]`).
- **Lowest false refusal on updated facts:** **`72.56% ± 0.61%`** `S_swap`, **`3.96% ± 2.16%`** false refusal on State `B`, and **`95.42% ± 1.03%`** consistent-source specificity across 3 seeds.
- **Bundled `<1 ms` linear probes (`29 KB` each, zero weight change):** Recovers **`70.7%`** `AbstentionBench` recall at **`4.7%`** false abstention (**`AUROC 0.9126`**, swap B-vs-M **`0.9541`**), and achieves **`AUROC 1.000`** (**`50/50`** OOD) on explicit policy precedence plus **`AUROC 0.886`** zero-shot on zero-cue implicit authority (`1.000` implicit-trained).

> **`Cognitive Core v1.2.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.2_Technical_Report.pdf) · [Benchmarks](https://github.com/cogcore-org/cognitive-core/tree/main/benchmarks) · [All Models](https://huggingface.co/cogcore)

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-4B` (pure GQA, untouched parent checkpoint) |
| **MLP Compaction** | Uniform `128`-aligned SwiGLU width reduction (`9728 -> 8192`, `-15.8%`) |
| **Importance Scoring** | Code-protected reasoning-calibrated Wanda (`alpha = 0.0`, `4×` code weighting) |
| **Parameters / GGUF** | `3,597,794,816` (`3.60B`) · **`2.08 GiB` `cogcore-1.2-3.5b-qwen3-q4_k_m.gguf`** (`4.97 BPW`, `sha256: 8bcfe3200bb6`) |
| **Architecture** | Drop-in `Qwen3ForCausalLM` (native `Ollama`, `llama.cpp`, `transformers`, `vLLM`) |
| **Bundled Probes** | `probes/sufficiency_probe.npz` (`L25`), `probes/precedence_probe.npz` (`L22`, `tau=0.2812`), `probes/probe_manifest.json` |
| **Verified `llama.cpp` Speed** | `1,483.2 tok/s` prefill / `234.9 tok/s` generation (`Q4_K_M`, GPU smoke test) |
| **License** | `apache-2.0` |

## Benchmarks

![Cross-family generalization vs generic MLP pruning](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.2.0/docs/figures/cogcore_v1_2_cross_family_martra.png)

### 3-Seed Replication (`Seeds 42, 123, 777`, Frozen 4-State Swap & Capabilities)

| Metric (`n`) | **`CogCore-1.2-3.5B-Qwen3`** (mean ± SD) |
| :--- | :---: |
| **`S_swap` Strict (`673`)** ↑ | **`72.56% ± 0.61%`** |
| **`B_abstain` False Refusal (`673`)** ↓ | **`3.96% ± 2.16%`** |
| **`U_conflict` Detection (`673`)** ↑ | `40.61% ± 11.97%` |
| **Consistent Specificity (`673`)** ↑ | **`95.42% ± 1.03%`** |
| **Derived Arithmetic Swap (`150`)** ↑ | `84.22% ± 4.44%` |
| **`ConFiQA` `p_s / p_o` (`600`)** | `66.83% ± 0.17%` / `4.44% ± 0.20%` |
| **Closed-Book Recall (`673`)** | `58.00% ± 2.77%` |
| **`GSM8K` (`200`)** ↑ | **`83.83% ± 1.04%`** |
| **`MBPP` pass@1 (`200`)** ↑ | **`56.83% ± 0.58%`** |
| **`BFCL` Exact Match (`200`)** ↑ | **`92.00% ± 0.50%`** |
| **`AbstentionBench` Raw Recall (`300`)** | `9.11% ± 5.00%` *(**`70.7%`** w/ bundled probe)* |

### High-`n` Paired Bootstrap Suite (`10,000` Resamples)

| Benchmark (`n`) | Dense `4B` Paired | `CogCore-1.1-3.5B` | **`CogCore-1.2-3.5B` (this model)** | `v1.2 − Dense 4B` (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`ConFiQA` (`1,200`)** | `65.2%` | **`72.8%`** | `66.1%` | `+0.9 pp` `[-1.2, +3.1]` |
| **`ClashEval-Clean` (`300`)** | `63.0%` | `63.0%` | `62.3%` | `-0.7 pp` `[-3.7, +2.3]` |
| **`GSM8K` (`300`)** | **`85.3%`** | `78.7%` | `80.7%` | `-4.7 pp` `[-8.7, -0.7]` |
| **`MATH-500@1024` (`200`)** | `70.5%` | `64.0%` | `65.5%` | `-5.0 pp` `[-11.0, +1.0]` (n.s.) |
| **`SciFact` Acc / `FAE` (`264`/`120`)** | — | `68.9% / 100.0%` | **`71.2% / 100.0%`** | — |
| **`VitaminC` Acc / `FAE` (`300`/`120`)** | — | `58.0% / 100.0%` | **`60.7% / 96.7%`** | — |
| **`FinanceBench` CoT (`150`)** | — | `62.0%` | **`64.7%`** | — |
| **`RAGTruth` Acc / F1 (`600`)** | — | `69.7% / 69.7%` | `66.5% / 60.7%` | — |

### Decoupled `<1 ms` Linear Probes (Bundled in `probes/`)

![Decoupled linear probe Pareto curves and implicit authority AUROC](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.2.0/docs/figures/cogcore_v1_2_probe_pareto.png)

| Probe File | Layer | Evaluation | Verified Score |
| :--- | :---: | :--- | :--- |
| `probes/sufficiency_probe.npz` | `L25` | `AbstentionBench` (`n=300`) | **`AUROC 0.9126`**, **`70.7%`** recall @ `4.7%` FA |
| `probes/precedence_probe.npz` | `L22` | Explicit Policy-50 (`tau=0.2812`) | **`AUROC 1.000`**, **`100.0%`** (`50/50`) |
| `probes/precedence_probe.npz` | `L22` | Zero-Cue Implicit-OOD-80 | **`AUROC 0.886`** zero-shot (`70.0%` @ `tau`; implicit-trained: `1.000`) |

### Honest Limitations & Trade-Offs

- **`v1.2-3.5B` vs. `v1.1-3.5B` `ConFiQA` trade-off:** Protecting code/math raised `GSM8K`, `MATH-500`, `SciFact`, and `MBPP`, while lowering `ConFiQA` (`n=1,200`) from **`72.8%`** (`v1.1`) to **`66.1%`** (`v1.2`). Both versions remain published so you can pick by workload.
- **Dense `4B` `GSM8K` edge:** Equal-budget Dense `4B` retains a `-4.7 pp` edge on `GSM8K` (`n=300`).
- **Implicit-only probe caveat:** While the disjoint implicit-trained `L14` probe hits `1.000` on `Implicit-OOD-80`, it scored `0.665` on `Dev-Cal-40` explicit wording; the bundled `precedence_probe.npz` (`L22`) is calibrated on explicit wording and still passes `0.886` zero-shot on implicit authority.
- **Closed-book trivia:** Intentionally reduced (`58.00% ± 2.77%`). Always mount external context, RAG, or `.cartridge` stores.

## Quickstart

### `Ollama` / `llama.cpp` (`2.08 GiB` `Q4_K_M` GGUF)

```bash
# Ollama (zero setup)
ollama run hf.co/cogcore/CogCore-1.2-3.5B-Qwen3:Q4_K_M

# Download GGUF + run with llama-cli
hf download cogcore/CogCore-1.2-3.5B-Qwen3 cogcore-1.2-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.2-3.5b-qwen3-q4_k_m.gguf -st -p "Evidence: [E1] Breach window is 24 hours. Question: What is the window?"
```

### `transformers` + Bundled `<1 ms` Linear Probe

```python
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from cogcore.runtime.probes import LinearProbeArtifact, MidLayerProbeRunner, load_probe_manifest

repo = "cogcore/CogCore-1.2-3.5B-Qwen3"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto", device_map="auto")

manifest = load_probe_manifest(hf_hub_download(repo, "probes/probe_manifest.json"))
probe = LinearProbeArtifact.from_npz(hf_hub_download(repo, "probes/sufficiency_probe.npz"))
runner = MidLayerProbeRunner(model, tok, probe, system_prompt=manifest["sufficiency_probe"]["system_prompt"])

res = runner.score_text("Evidence:\n[E1] Breach notification window is 24 hours.\n\nQuestion: What is the window?\nAnswer:")
print(res)
```

### `vLLM` Serving

```bash
vllm serve cogcore/CogCore-1.2-3.5B-Qwen3 --dtype bfloat16 --max-model-len 8192
```

## Model Family

| Model | Series | Params | Best For |
| :--- | :---: | :---: | :--- |
| [`CogCore-1.2-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.2-7.9B-Qwen3.5) | v1.2 ★ | `7.95B` | Server core, MATH-500 tied w/ dense, +7.5 pp ConFiQA, <1 ms probes |
| **`CogCore-1.2-3.5B-Qwen3`** *(this model)* | v1.2 ★ | `3.60B` | Laptop/GGUF core (2.08 GiB Q4_K_M), GSM8K 83.8%, MBPP 56.8%, <1 ms probes |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | v1.1 | `7.95B` | Clean-room 80.1% CONFLICT:, 83.3% SciFact |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | v1.1 | `3.46B` | Clean-room 73.6% S_swap, 72.8% ConFiQA (n=1,200), 2.01 GiB GGUF |
| [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) | v1.0 | `7.95B` | Initial multi-format release |
| [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) | v1.0 | `3.46B` | Initial multi-format laptop GGUF |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | Control | `8.95B` | Unpruned dense control (94% GSM8K) |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | Control | `4.02B` | Unpruned dense control |

## License & Attribution

Released under **Apache 2.0**. Built on `Qwen/Qwen3-4B` (Apache 2.0). Full methodology, cross-family comparisons, and negative results are documented in the [**Cognitive Core v1.2 Technical Report (PDF)**](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.2_Technical_Report.pdf).
