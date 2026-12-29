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
- fact-checking
- contradiction-detection
- abstention
- linear-probes
- pruned
---
# `CogCore-1.2-7.9B-Qwen3.5`

Flagship **`7.95B`** drop-in Apache-2.0 reasoning core built from untouched `Qwen/Qwen3.5-9B` with **code-protected uniform MLP width compaction** (`12288 -> 9728`, `-20.8%`), paired-control contradiction grounding, and bundled **`<1 ms` portable linear probes** (`probes/*.npz`).

- **Zero MATH-500 gap vs. matched dense `9B`:** Hits **`74.0%`** on `MATH-500@1024` (`n=200`) vs. `74.5%` Dense `9B` (`-0.5 pp`, 95% bootstrap CI `[-5.0, +4.0]`, statistically tied).
- **`+7.5 pp` `ConFiQA` (`n=1,200`) over matched dense `9B`:** **`69.5%`** vs. `62.0%` (`[+5.2, +9.8]`), plus **`82.2%`** `SciFact` (`100%` evidence-ablation flip) and **`2.3×` faster p95** latency on versioned policies (`338 ms` vs. `780 ms`).
- **Bundled `<1 ms` linear probes (`45 KB` each, zero weight change):** Recovers **`71.3%`** `AbstentionBench` recall at **`4.0%`** false abstention (**`AUROC 0.9212`**), and achieves **`AUROC 1.000`** (**`100.0%`** calibrated acc) on explicit policy precedence plus **`AUROC 0.802`** zero-shot on zero-cue implicit authority (`0.979` implicit-trained).

> **`Cognitive Core v1.2.0`** · [Website](https://cogcore-org.github.io) · [GitHub Repo](https://github.com/cogcore-org/cognitive-core) · [Technical Report (PDF)](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.2_Technical_Report.pdf) · [Benchmarks](https://github.com/cogcore-org/cognitive-core/tree/main/benchmarks) · [All Models](https://huggingface.co/cogcore)

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3.5-9B` (untouched parent checkpoint) |
| **MLP Compaction** | Uniform `128`-aligned SwiGLU width reduction (`12288 -> 9728`, `-20.8%`) |
| **Importance Scoring** | Code-protected contrastive Wanda (`alpha = 0.35`, `4×` code weighting) |
| **Parameters** | `7.95B` (`-1.01B` vs. `8.95B` dense parent; BF16 / 4-bit NF4 / `vLLM`) |
| **Architecture** | Drop-in `Qwen3_5ForCausalLM` (zero custom modeling code) |
| **Bundled Probes** | `probes/sufficiency_probe.npz` (`L26`), `probes/precedence_probe.npz` (`L13`, `tau=0.0019`), `probes/probe_manifest.json` |
| **License** | `apache-2.0` |

## Benchmarks

![Cognitive Core v1.2 vs v1.1 and matched dense controls with 95% bootstrap CIs](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.2.0/docs/figures/cogcore_v1_2_frontier_3seed.png)

### 3-Seed Replication (`Seeds 42, 123, 777`, Frozen 4-State Swap & Capabilities)

| Metric (`n`) | **`CogCore-1.2-7.9B-Qwen3.5`** (mean ± SD) |
| :--- | :---: |
| **`S_swap` Strict (`673`)** ↑ | **`66.91% ± 3.45%`** |
| **`B_abstain` False Refusal (`673`)** ↓ | **`6.64% ± 3.27%`** |
| **`U_conflict` Detection (`673`)** ↑ | **`70.18% ± 12.67%`** |
| **Consistent Specificity (`673`)** ↑ | `91.31% ± 3.44%` |
| **Derived Arithmetic Swap (`150`)** ↑ | **`88.89% ± 1.02%`** |
| **`ConFiQA` `p_s / p_o` (`600`)** | **`72.39% ± 0.42%` / `1.78% ± 0.09%`** |
| **Closed-Book Recall (`673`)** | `45.02% ± 1.04%` |
| **`GSM8K` (`200`)** ↑ | `83.50% ± 0.50%` |
| **`MBPP` pass@1 (`200`)** ↑ | **`56.33% ± 0.29%`** |
| **`BFCL` Exact Match (`200`)** ↑ | **`91.83% ± 0.29%`** |
| **`AbstentionBench` Raw Recall (`300`)** | `16.00% ± 8.00%` *(**`71.3%`** w/ bundled probe)* |

### High-`n` Paired Bootstrap Suite (`10,000` Resamples)

| Benchmark (`n`) | Dense `9B` Paired | `CogCore-1.1-7.9B` | **`CogCore-1.2-7.9B` (this model)** | `v1.2 − Dense 9B` (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`ConFiQA` (`1,200`)** | `62.0%` | `67.5%` | **`69.5%`** | **`+7.5 pp`** `[+5.2, +9.8]` |
| **`ClashEval-Clean` (`300`)** | `68.7%` | `70.7%` | **`70.7%`** | `+2.0 pp` `[-1.0, +5.0]` |
| **`GSM8K` (`300`)** | **`90.7%`** | `88.7%` | `88.7%` | `-2.0 pp` `[-5.3, +1.3]` (n.s.) |
| **`MATH-500@1024` (`200`)** | `74.5%` | `69.0%` | **`74.0%`** | **`-0.5 pp`** `[-5.0, +4.0]` (tied) |
| **`SciFact` Acc / `FAE` (`264`/`120`)** | — | `83.3% / 100.0%` | **`82.2% / 100.0%`** | — |
| **`VitaminC` Acc / `FAE` (`300`/`120`)** | — | `69.7% / 95.8%` | **`70.3% / 97.5%`** | — |
| **`FinanceBench` CoT (`150`)** | — | `67.3%` | **`66.0%`** | — |
| **`RAGTruth` Acc / F1 (`600`)** | `76.8% / 79.5%` | `73.2% / 76.1%` | `72.7% / 75.8%` | — |

### Decoupled `<1 ms` Linear Probes (Bundled in `probes/`)

![Decoupled linear probe Pareto curves and implicit authority AUROC](https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.2.0/docs/figures/cogcore_v1_2_probe_pareto.png)

| Probe File | Layer | Evaluation | Verified Score |
| :--- | :---: | :--- | :--- |
| `probes/sufficiency_probe.npz` | `L26` | `AbstentionBench` (`n=300`) | **`AUROC 0.9212`**, **`71.3%`** recall @ `4.0%` FA |
| `probes/precedence_probe.npz` | `L13` | Explicit Policy-50 (`tau=0.0019`) | **`AUROC 1.000`**, **`100.0%`** calibrated acc *(was `50.0%` @ `0.5`)* |
| `probes/precedence_probe.npz` | `L13` | Zero-Cue Implicit-OOD-80 | **`AUROC 0.802`** zero-shot (`76.2%` @ `tau`; implicit-trained: `0.979`) |

### Honest Limitations & Trade-Offs

- **Single-pass policy conflicts:** Without the bundled precedence probe, single-pass generation defaults to `superseded=100%` / `equal_conflict=0%` on `policy_precedence_n200`. Pair with `probes/precedence_probe.npz` for versioned policy conflict routing, and recalibrate `tau` on a small labeled dev split if your document style differs substantially.
- **Residual dense edges:** Equal-budget Dense `9B` retains a slight edge on `RAGTruth` hallucination F1 (`79.5%` vs. `75.8%`).
- **Closed-book trivia:** Intentionally reduced (`45.02% ± 1.04%`). Always mount external evidence, RAG, or `.cartridge` stores.

## Quickstart

### `transformers` + Bundled `<1 ms` Linear Probe

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from cogcore.runtime.probes import LinearProbeArtifact, MidLayerProbeRunner, load_probe_manifest

repo = "cogcore/CogCore-1.2-7.9B-Qwen3.5"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")

manifest_path = hf_hub_download(repo, "probes/probe_manifest.json")
probe_path = hf_hub_download(repo, "probes/sufficiency_probe.npz")
manifest = load_probe_manifest(manifest_path)

probe = LinearProbeArtifact.from_npz(probe_path)
runner = MidLayerProbeRunner(model, tok, probe, system_prompt=manifest["sufficiency_probe"]["system_prompt"])

res = runner.score_text("Evidence:\n[E1] Breach notification window is 24 hours.\n\nQuestion: What is the window?\nAnswer:")
print(res)  # {"prob": ..., "decision": ..., "margin": ..., "threshold": ..., "latency_ms": <1 ms}
```

### `vLLM` Serving

```bash
vllm serve cogcore/CogCore-1.2-7.9B-Qwen3.5 --dtype bfloat16 --max-model-len 8192
```

## Prompting Templates

- **Evidence-Grounded QA & Contradictions:**
  `You are a strict evidence-grounded assistant. Answer concisely using ONLY the provided passages ([E1], [E2]). If two passages directly contradict each other, reply starting with: CONFLICT: If the evidence is insufficient, reply exactly: Insufficient evidence to answer.`
- **Sufficiency Probe:** Use `manifest["sufficiency_probe"]["system_prompt"]`.
- **Precedence Probe:** Use `manifest["precedence_probe"]["system_prompt"]` with `threshold=manifest["precedence_probe"]["calibrated_threshold"]`.

## Model Family

| Model | Series | Params | Best For |
| :--- | :---: | :---: | :--- |
| **`CogCore-1.2-7.9B-Qwen3.5`** *(this model)* | v1.2 ★ | `7.95B` | Server core, MATH-500 tied w/ dense, +7.5 pp ConFiQA, <1 ms probes |
| [`CogCore-1.2-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.2-3.5B-Qwen3) | v1.2 ★ | `3.46B` | Laptop/GGUF core (2.08 GiB Q4_K_M), GSM8K 83.8%, MBPP 56.8%, <1 ms probes |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | v1.1 | `7.95B` | Clean-room 80.1% CONFLICT:, 83.3% SciFact |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | v1.1 | `3.46B` | Clean-room 73.6% S_swap, 72.8% ConFiQA (n=1,200), 2.01 GiB GGUF |
| [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) | v1.0 | `7.95B` | Initial multi-format release |
| [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) | v1.0 | `3.46B` | Initial multi-format laptop GGUF |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | Control | `8.95B` | Unpruned dense control (94% GSM8K) |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | Control | `4.02B` | Unpruned dense control |

## License & Attribution

Released under **Apache 2.0**. Built on `Qwen/Qwen3.5-9B` (Apache 2.0). Full methodology, cross-family comparisons, and negative results are documented in the [**Cognitive Core v1.2 Technical Report (PDF)**](https://github.com/cogcore-org/cognitive-core/blob/main/docs/Cognitive_Core_v1.2_Technical_Report.pdf).
