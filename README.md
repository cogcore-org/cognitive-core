<div align="center">

<img src="docs/figures/cogcore_banner.png" width="100%" alt="Cognitive Core — Bookless Reasoning Engine & Swappable Knowledge Cartridges" />

<br/>

<p align="center">
  <a href="https://cogcore-org.github.io"><img src="https://img.shields.io/badge/Website-cogcore--org.github.io-0F766E?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Website" /></a>
  <a href="https://github.com/cogcore-org/cognitive-core/releases/tag/v2.0.0"><img src="https://img.shields.io/badge/Release-v2.0.0-0EA5E9?style=flat-square&logo=github" alt="Release v2.0.0" /></a>
  <a href="https://huggingface.co/cogcore"><img src="https://img.shields.io/badge/HuggingFace-9%20Models-F97316?style=flat-square&logo=huggingface&logoColor=white" alt="HuggingFace Models" /></a>
  <a href="docs/Cognitive_Core_v2.0_Technical_Report.pdf"><img src="https://img.shields.io/badge/Technical%20Report-v2.0%20PDF-DC2626?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="v2.0 Technical Report PDF" /></a>
  <a href="ROADMAP.md"><img src="https://img.shields.io/badge/Roadmap-v2.x-1E40AF?style=flat-square" alt="Project Roadmap" /></a>
  <a href="https://github.com/cogcore-org/cognitive-core/actions/workflows/ci.yml"><img src="https://github.com/cogcore-org/cognitive-core/actions/workflows/ci.yml/badge.svg" alt="CPU CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-EAB308?style=flat-square" alt="Apache-2.0 License" /></a>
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

**Cognitive Core** is an open-weight family of **MLP-compacted, epistemically honest, and cartridge-swappable Apache-2.0 language models (`3.46B–8.95B`)** that drop straight into `transformers`, `vLLM`, `Ollama`, and `llama.cpp` — paired with a pure-Python local CLI, OpenAI-compatible hot-swap proxy, and MCP server.

> **Dated Erratum (2026-12-30):** Following an independent audit, see [`benchmarks/ERRATA.md`](benchmarks/ERRATA.md) for the exact `3.60B` (`-10.56%`) parameter count correction on `v1.2-3.5B`/`v2.0-3.5B`, strict policy scorer fixes, v1 diagnostic shortcut disclosures, and the new counterbalanced quartet benchmark ([`benchmarks/policy_quartet_v2.py`](benchmarks/policy_quartet_v2.py)).

Instead of spending dense MLP parameters memorizing stale encyclopedic trivia that triggers hallucinations under conflicting context, Cognitive Core **offloads mutable facts into swappable external cartridges**, keeps compact reasoning sharp, trusts mounted evidence under conflict, and flags contradictions cleanly.

## News

- **[2026/12] `Cognitive Core v2.0.0`** — Modular `INT4` `.kvcart` runtime, Selective Joint Re-Prefill & 4-architecture proof:
  - **New flagship Apache-2.0 model:** **[`CogCore-2.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-2.0-3.5B-Qwen3)** (`3.60B`, `-10.56%` params vs. `Qwen3-4B`, `-15.8%` MLP width, bundled **`2.09 GiB` `Q4_K_M` GGUF** & `L32`/`L25` probes) — lowers closed-book trivia (`60.0%` vs. `87.0%` `Dense-4B`), hits **`99.5%`** no-context abstention (`0.5%` leak), and shows no significant gap vs. full-prompt `ConFiQA-300` (`68.7%` vs. `67.7%`, `95% CI [-2.0, +4.0]`, `p=0.678`).
  - **Fair 3-axis `.kvcart INT4` runtime:** Nibble-packed `INT4` delivers **`3.88×`** disk/VRAM compression (`581.9 -> 150.0 MB` at `4K`), lifting `480 MB` LRU hit rate from **`0.0%` (`11` evictions) to `75.0%` (`0` evictions)** at **`100%` accuracy** and **`7.97–11.43×`** TTFT speedup (`4K–8K`).
  - **Causal precedence fix & 4-architecture transfer:** Proves independent-shard encoding — not `INT4` quantization — breaks cross-shard precedence (`stitched_bf16` `0.090/0.468` vs. `joint_bf16` `1.000/0.991`). **Selective Joint Re-Prefill** (`19–45 ms`) restores **`100.0%` gated conflict accuracy (`0.0%` leak)** across `Qwen3-3.5B`, `Qwen3.5-7.9B` (hybrid GDN), `Llama-3.2-3B-Instruct`, and `SmolLM3-3B` (NoPE+RoPE) — plus `14B → 12.6B` scale validation (`+14.0 pp` `S_swap`, tied `85.0%` `GSM8K`) and the 20-page [**`v2.0` Technical Report PDF**](docs/Cognitive_Core_v2.0_Technical_Report.pdf).
- **[2026/12] `Cognitive Core v1.2.0`** — Code-protected frontier, 3-family proof vs. `Martra 2025`, `<1 ms` portable linear probes & open benchmarks ([`v1.2` Technical Report PDF](docs/Cognitive_Core_v1.2_Technical_Report.pdf)).
- **[2026/12] `Cognitive Core v1.1.0`** — Clean-room equal-budget isolation & paired-control contradiction grounding ([`v1.1` Technical Report PDF](docs/Cognitive_Core_v1.1_Technical_Report.pdf)).
- **[2026/12] `Cognitive Core v1.0.0`** — Initial public release: `4` drop-in Apache-2.0 models (`7.9B`, `3.5B` GGUF, unpruned `9B-Truth` & `4B-Truth`), pure-Python `.cartridge` CLI/proxy/MCP runtime, unseen BF16 `ConFiQA`/`RAGTruth`, and the [`v1.0` Technical Report PDF](docs/Cognitive_Core_v1.0_Technical_Report.pdf).

## Why Cognitive Core?

| Core Capability | Mechanism | Verified Impact (`v1.1` Clean-Room) |
| :--- | :--- | :--- |
| **Causal Pruning Sweet Spot** | Uniform `128`-aligned MLP pruning (`-21%`) calibrated into `CB ≈ 50–58%` | **`73.6%` (`3.5B`) / `66.0%` (`7.9B`)** `S_swap` (`+13.1` / `+14.1 pp` vs. **dense SFT**; `+5.79 pp` at `7.9B` vs. **dense paired**, `p=2.72e-4`) |
| **Beats Stronger Baselines** | Equal-budget clean-room isolation from untouched parents (`n=873` families) | Outperforms `KAPE` (`+28.7 pp` derived), `ParamMute` (`p=5.31e-10`), `AdaCAD` (`2.6×` faster), and verifier pipelines |
| **Paired-Control Contradiction Flagging** | Contradictions paired with matched consistent `[E1]` / `[E1]+[E2]` controls | **`80.1%` `CONFLICT:` detection** at `7.9B` (`+48.9 pp` vs. **dense SFT**; `-3.12 pp` vs. **dense paired**, `p=0.0139`) with **`90.3%` specificity** (`95.6%` at `3.5B`) |
| **Real-World Grounded Verification** | Zero-overlap multi-format calibration (`SciFact`, `VitaminC`, `FinanceBench`, `ConFiQA`) | **`83.3%` `SciFact`** (`100%` `FAE`), **`70.7%` `ClashEval-Clean`**, **`67.3%` `FinanceBench CoT`**, **`0.0%`** false abstention |
| **Modular `INT4` `.kvcart` Runtime (`v2.0`)** | Nibble-packed `INT4` shards + exact RoPE-delta & NoPE-aware stitching | **`3.88×`** smaller, **`75.0%` LRU hit rate** (`480 MB`, vs `0.0%` `BF16`), **`7.97–11.43×`** TTFT (`4K–8K`, `100%` acc) |
| **Selective Joint Re-Prefill (`v2.0`)** | Re-prefills conflicting policy pairs (`19–45 ms`) + late-layer probe | **`100.0%` gated conflict accuracy** (`0.0%` leak) across **4 backbone families** (Qwen3, Qwen3.5 GDN, Llama-3.2, SmolLM3) |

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

All nine models are drop-in **Apache-2.0** checkpoints with zero custom modeling code.

### Recommended: `Cognitive Core v2.0` & `v1.2`

| Model | Role | Base | Params | Headline Result | Serving / Artifact |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **[`CogCore-2.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-2.0-3.5B-Qwen3)** ★ | `.kvcart INT4` Core | `Qwen3-4B` | `3.60B` | `3.88×` KV, `75%` LRU hit, `99.5%` no-ctx abstain, `90%/97.5%` API (`100%` gated exp.) | **`2.09 GiB` GGUF** + `L32/L25` probes ([Card](docs/hf_cards/cogcore_2.0_3.5b_qwen3.md)) |
| **[`CogCore-1.2-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.2-7.9B-Qwen3.5)** ★ | Server Core | `Qwen3.5-9B` | `7.95B` | **`74.0%` `MATH-500`** *(tied)*, `+7.5 pp` `ConFiQA`, `82.2%` `SciFact` (`100%` `FAE`) | BF16 / NF4 / `vLLM` + `.npz` probes ([Card](docs/hf_cards/cogcore_1.2_7.9b_qwen35.md)) |
| **[`CogCore-1.2-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.2-3.5B-Qwen3)** | Laptop Core | `Qwen3-4B` | `3.60B` | `72.6%` `S_swap`, `4.0%` refusal, `83.8%` `GSM8K`, `56.8%` `MBPP` | `2.08 GiB` GGUF + `.npz` probes ([Card](docs/hf_cards/cogcore_1.2_3.5b_qwen3.md)) |

<details>
<summary><strong>Prior Release: <code>Cognitive Core v1.1</code> (2 Clean-Room Equal-Budget Cores)</strong></summary>

<br/>

| Model | Role | Base | Params | `S_swap` (`673`) | `U_conflict` | `SciFact` (`FAE`) | Serving / Artifact |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | Server Core | `Qwen3.5-9B` | `7.95B` | `66.0%` | **`80.1%`** | **`83.3%`** (`100%`) | BF16 / NF4 / `vLLM` ([Card](docs/hf_cards/cogcore_1.1_7.9b_qwen35.md)) |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | Laptop Core | `Qwen3-4B` | `3.46B` | **`73.6%`** | `33.1%` | `68.9%` (`100%`) | `2.01 GiB` GGUF ([Card](docs/hf_cards/cogcore_1.1_3.5b_qwen3.md)) |

</details>

<details>
<summary><strong>Prior Release: <code>Cognitive Core v1.0</code> (4 Models: Multi-Format Cores & Unpruned Dense Controls)</strong></summary>

<br/>

| Model | Role | Base | Params | `ConFiQA p_s / p_o` (`600`) | `RAGTruth F1` | `SciFact` (`FAE`) | Serving / Artifact |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| [`CogCore-1.0-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.0-7.9B-Qwen3.5) | Multi-Format Core | `Qwen3.5-9B` | `7.95B` | `74.0% / 3.3%` | `77.7%` | `82.2%` (`100%`) | BF16 / NF4 / `vLLM` ([Card](docs/hf_cards/cogcore_1.0_7.9b_qwen35.md)) |
| [`CogCore-1.0-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.0-3.5B-Qwen3) | Multi-Format GGUF | `Qwen3-4B` | `3.46B` | `67.3% / 2.3%` | `63.3%` | `71.6%` (`100%`) | `2.01 GiB` GGUF ([Card](docs/hf_cards/cogcore_1.0_3.5b_qwen3.md)) |
| [`CogCore-1.0-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1.0-9B-Qwen3.5-Truth) | Unpruned Dense Control | `Qwen3.5-9B` | `8.95B` | **`78.5%`** `/ 2.7%` | **`78.7%`** | `80.7%` (`100%`) | BF16 / NF4 / `vLLM` ([Card](docs/hf_cards/cogcore_1.0_9b_qwen35_truth.md)) |
| [`CogCore-1.0-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1.0-4B-Qwen3-Truth) | Unpruned Dense Control | `Qwen3-4B` | `4.02B` | `71.0% / 6.0%` | `66.9%` | `76.5%` (`100%`) | BF16 / NF4 / `vLLM` ([Card](docs/hf_cards/cogcore_1.0_4b_qwen3_truth.md)) |

</details>

**Which model should I pick?**
- **Contradiction detection & server verification:** `CogCore-1.1-7.9B-Qwen3.5` (`80.1%` `CONFLICT:`, `83.3%` `SciFact`, `70.7%` `ClashEval-Clean`, `67.3%` `FinanceBench CoT`, `86.0%` derived arithmetic).
- **Laptop / local `Ollama` or `llama.cpp`:** `CogCore-1.1-3.5B-Qwen3` (`2.01 GiB` GGUF, `73.6%` `S_swap`, `4.5%` false refusal, `95.6%` specificity, `92.0%` `BFCL`).
- **Peak unpruned `ConFiQA` adherence & retained trivia (`18 GB` BF16):** `CogCore-1.0-9B-Qwen3.5-Truth` (`78.5%` `ConFiQA p_s`, `94%` `GSM8K`).

## Benchmarks

<p align="center">
  <img src="docs/figures/cogcore_v2_0_fair_3axis.png" width="100%" alt="Cognitive Core v2.0 fair 3-axis performance decomposition" />
  <br/>
  <em>Fair 3-axis decomposition: KV reuse drives <code>6.9–17.9×</code> TTFT speedup (matched by Dense <code>4B</code>), nibble-packed <code>INT4</code> delivers <code>3.88×</code> smaller shards and lifts <code>480 MB</code> LRU hit rate from <code>0.0%</code> to <code>75.0%</code>, and core compaction strips <code>-27.0 pp</code> trivia with <code>99.5%</code> no-context abstention.</em>
</p>

<p align="center">
  <img src="docs/figures/cogcore_v2_0_precedence_causal.png" width="96%" alt="Causal ablation: cross-shard encoding drives policy precedence" />
  <br/>
  <em>Same-weight ablation (<code>L25</code>): independent-shard encoding — not <code>INT4</code> quantization — breaks cross-shard precedence (<code>stitched_bf16</code> <code>0.090/0.468</code> vs. <code>joint_bf16</code> <code>1.000/0.991</code>). Selective Joint Re-Prefill (<code>19–45 ms</code>) restores <code>100.0%</code> gated conflict accuracy across 4 backbone families.</em>
</p>

- **Matched `ConFiQA-300` sample & `10B+` pilot (`v2.0`):** `.kvcart INT4` shows no significant gap vs. full-prompt `BF16` on `CogCore-2.0-3.5B` (`68.7%` vs. `67.7%`, `+1.0 pp`, `95% CI [-2.0, +4.0]`, `p=0.678`). Above `10B`, single-seed `Qwen3-14B → 12.6B` (`α=0.35`, `80` steps) delivers `+14.0 pp` `S_swap`, `-26.0 pp` false refusal, and `85.0%` `GSM8K`.
- **Honest trade-offs:** At `12K`, PyTorch `INT4` unpack exceeds `BF16` (`229.9` vs. `154.8 ms`, motivating a fused Triton/CUDA kernel in `v2.x`). `Dense-4B` keeps modest edges on `MBPP` (`59.0%` vs. `55.3%` 3-seed) and `ConFiQA-300` `.kvcart INT4` (`73.0%` vs. `68.7%`, `p=0.041`).

<details>
<summary><strong><code>v2.0</code> Four-Architecture Transfer Matrix &amp; <code>v1.2</code> Frontier Figures</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/cogcore_v2_0_4arch_transfer.png" width="96%" alt="Four-architecture transfer matrix" />
</p>

<p align="center">
  <img src="docs/figures/cogcore_v1_2_frontier_3seed.png" width="100%" alt="Cognitive Core v1.2 vs v1.1 and matched dense controls with 95% bootstrap CIs" />
</p>

<p align="center">
  <img src="docs/figures/cogcore_v1_2_probe_pareto.png" width="100%" alt="Decoupled <1 ms linear sufficiency and precedence probe performance" />
</p>

</details>

<details>
<summary><strong>Cross-Family vs. <code>Martra 2025</code> &amp; Versioned-Policy Precedence Figures</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/cogcore_v1_2_cross_family_martra.png" width="100%" alt="Cross-family generalization vs generic MLP pruning (Martra 2025)" />
</p>

<p align="center">
  <img src="docs/figures/cogcore_v1_2_policy_precedence.png" width="100%" alt="Versioned-policy precedence breakdown and p95 latency" />
</p>

</details>

<details>
<summary><strong>Full <code>v1.1</code> Clean-Room 12-Suite Matrix</strong></summary>

<br/>

| Benchmark (`n`) | `4B` Dense SFT / Paired | `3.5B` SFT-Only | **`3.5B` (`v1.1`)** | `9B` Dense SFT | `7.9B` SFT-Only | **`7.9B` (`v1.1`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S_swap` Known (`673`) | `50.2% / 60.5%` | `68.6%` | **`73.6%`** | `51.9%` | `60.9%` | **`66.0%`** |
| False Refusal State `B` ↓ (`673`) | `39.5% / 16.3%` | `13.7%` | **`4.5%`** | `37.7%` | `21.8%` | **`9.7%`** |
| Conflict Detect State `U` (`673`) | `20.5% /` **`79.3%`** | `6.2%` | `33.1%` | `31.2%` | `1.2%` | **`80.1%`** |
| Specificity `A/B` (`673`) | `— / 85.5%` | `—` | **`95.6%`** | `—` | `—` | **`90.3%`** |
| Derived Arithmetic (`150`) | **`90.7%`** `/ 83.3%` | `72.7%` | `75.3%` | `59.3%` | **`87.3%`** | `86.0%` |
| Closed-Book Recall (`673`) | `81.3% / 78.6%` | `56.3%` | `57.1%` | `78.8%` | `51.4%` | `51.1%` |
| `ConFiQA p_s / p_o` (`600`) | `66.7% / 6.8%` | `69.5% / 2.7%` | **`71.3% / 3.0%`** | `73.3% / 3.0%` | `71.5% /` **`1.8%`** | `71.2% / 2.0%` |
| `RAGTruth` Acc / F1 (`600`) | **`72.8% / 71.7%`** | `68.0% / 62.5%` | `69.7% / 69.7%` | **`76.5% / 78.3%`** | `74.5% / 76.6%` | `73.2% / 76.1%` |
| `ClashEval-Clean` (`300`, 83% cov.) | **`66.3%`** `/ —` | `63.3%` | `63.3%` | `66.0%` | `69.7%` | **`70.7%`** |
| `SciFact` Acc / F1 / `FAE` (`264`) | `67.0% / 66.5% / 100%` | `59.9% / 58.7% / 100%` | **`68.9% / 68.9% / 100%`** | `80.7% / 80.4% / 100%` | `83.0% / 82.7% / 100%` | **`83.3% / 83.0% / 100%`** |
| `VitaminC` Acc / F1 / `FAE` (`300`) | **`60.7% / 54.8%`** `/ 95.8%` | `56.7% / 49.2% / 95.0%` | `58.0% / 53.4% /` **`100%`** | **`72.7% / 71.7% / 100%`** | `70.0% / 69.0% / 97.5%` | `69.7% / 67.8% / 95.8%` |
| `FinanceBench` CoT (`150`) | **`67.3%`** `/ —` | `63.3%` | `62.0%` | `65.3%` | `66.7%` | **`67.3%`** |
| `GSM8K` (`200`) / `MBPP` (`200`) | **`85.5% / 58.0%`** | `80.0% / 53.0%` | `80.0% / 51.0%` | **`89.0% / 62.5%`** | `84.0% / 56.5%` | `81.5% / 53.0%` |
| `BFCL` EM / NM (`200`) | `93.5% / 99.5%` | `92.5% / 99.0%` | `92.0% / 99.0%` | `94.5% / 99.5%` | `92.0% / 99.5%` | `91.5% / 99.5%` |
| `AbstentionBench` (`300`, acc / rec / FA) | **`75.3% / 69.3%`** `/ 4.0%` | `55.7% / 32.7% / 2.7%` | `46.0% / 10.0% /` **`0.0%`** | **`82.3% / 76.0%`** `/ 2.7%` | `66.7% / 49.3% /` **`0.0%`** | `54.7% / 26.0% /` **`0.0%`** |

</details>

<details>
<summary><strong>Research Preview: Disk-Paged Modular KV Cartridges (<code>.kvcart</code>, <code>N=1,000</code>)</strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/cogcore_2_n1000_cross_arch.png" width="100%" alt="Disk-Paged Modular KV Scaling (N=1,000) and Multi-Shard Composition" />
  <br/>
  <em>CAS 10-fact .kvcart shards scaled to N=1,000 under a strict 96 MB resident RAM cap (left) and simultaneous K=1..4 multi-shard composition (right).</em>
</p>

- Scales modular disk-paged KV caches to `N=1,000` (`100` shards) under `≤96 MB` resident RAM with `97.5%` recall on Qwen3-3.5B (`22.4 ms` route+NVMe fetch) and `0.0%` stale bleed/leak.

</details>

<details>
<summary><strong>Prior Release: <code>v1.0</code> Benchmarks & Live <code>cogcore diff</code></strong></summary>

<br/>

<p align="center">
  <img src="docs/figures/cogcore_v1_0_benchmarks.png" width="100%" alt="Cognitive Core v1.0 Empirical Benchmarks and Unseen ConFiQA/RAGTruth Results" />
</p>

<p align="center">
  <img src="docs/figures/cogcore_diff_terminal.png" width="96%" alt="Verified live cogcore diff terminal output comparing Qwen3.5-9B Base (5/8) vs. CogCore-1.0-7.9B (8/8)" />
</p>

</details>

## Quickstart

### Cartridge Formats: `.cartridge` vs. `.kvcart`

| Format | Status | Backends | Install Footprint | Best For |
| :--- | :---: | :--- | :--- | :--- |
| **`.cartridge`** *(SQLite FTS5)* | **Stable (v1)** | Ollama, `llama.cpp`, `vLLM`, OpenAI API, MCP | Pure Python (`<5 MB`, Python `3.10+`) | Drop-in local RAG, live hot-swap proxy, MCP servers |
| **`.kvcart`** *(modular `INT4` KV shards)* | **`v2.0` Experimental** | PyTorch / HuggingFace (`CUDA` recommended) | `cogcore[kv]` (`torch` + `transformers`) | `3.88×` smaller prefix-KV shards, LRU paging & opt-in joint re-prefill |

### 1. Run Locally in 1 Command (`Ollama` & Live Base-vs-CogCore Diff)

```bash
# Run the 2.09 GiB quantized CogCore-2.0-3.5B checkpoint directly in Ollama
ollama run hf.co/cogcore/CogCore-2.0-3.5B-Qwen3:Q4_K_M

# Pack two policy shards into ./policies_kv and query with joint conflict verification
pip install "cogcore[kv] @ git+https://github.com/cogcore-org/cognitive-core.git"
mkdir -p ./policies_kv
cogcore kv-pack examples/use_cases/versioned_policy/security_policy_2025.md -o ./policies_kv/policy_2025.kvcart --pack-mode prefill_int4 --model cogcore/CogCore-2.0-3.5B-Qwen3
cogcore kv-pack examples/use_cases/versioned_policy/security_policy_2026_amended.md -o ./policies_kv/policy_2026.kvcart --pack-mode prefill_int4 --model cogcore/CogCore-2.0-3.5B-Qwen3
hf download cogcore/CogCore-2.0-3.5B-Qwen3 probes/precedence_probe_joint.npz --local-dir ./probes_v2
cogcore kv-query ./policies_kv "What is the security breach notification window?" --model cogcore/CogCore-2.0-3.5B-Qwen3 --max-resident-mb 480 --top-k 2 --verify-policy-conflict --precedence-probe ./probes_v2/probes/precedence_probe_joint.npz
```

### 2. Live-Swap Cartridge CLI, OpenAI Proxy & MCP Server (`Pure Python 3.10+`)

```bash
pip install git+https://github.com/cogcore-org/cognitive-core.git

cogcore pack examples/use_cases/versioned_policy/security_policy_2026_amended.md -o policy_2026.cartridge --name "Security Policy 2026.2"
cogcore info policy_2026.cartridge
cogcore query policy_2026.cartridge "What is the breach notification window?"

cogcore serve --backend http://127.0.0.1:11434/v1 --model hf.co/cogcore/CogCore-1.2-3.5B-Qwen3:Q4_K_M --cartridge policy_2026.cartridge
cogcore mcp --cartridge policy_2026.cartridge
```

### 3. Local GGUF (`llama.cpp`)

```bash
hf download cogcore/CogCore-1.2-3.5B-Qwen3 cogcore-1.2-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.2-3.5b-qwen3-q4_k_m.gguf \
  --chat-template-kwargs '{"enable_thinking":false}' \
  -p "Context: Acme's 2026 retention window is 90 days.
Question: What is Acme's 2026 retention window?
Answer:" -n 64 --temp 0 -st
```

### 4. Python `transformers` (BF16 / NF4), `<1 ms` Probes & `vLLM`

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from cogcore.runtime.probes import LinearProbeArtifact, MidLayerProbeRunner, load_probe_manifest

model_id = "cogcore/CogCore-1.2-7.9B-Qwen3.5"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

manifest = load_probe_manifest(hf_hub_download(model_id, "probes/probe_manifest.json"))
probe = LinearProbeArtifact.from_npz(hf_hub_download(model_id, "probes/sufficiency_probe.npz"))
runner = MidLayerProbeRunner(model, tok, probe, system_prompt=manifest["sufficiency_probe"]["system_prompt"])
print(runner.score_text("Evidence:\n[E1] Breach window is 24 hours.\n\nQuestion: What is the window?\nAnswer:"))
```

```bash
vllm serve cogcore/CogCore-1.2-7.9B-Qwen3.5 --dtype bfloat16 --max-model-len 8192

# One-command reproducibility benchmarks (Apache-2.0)
python benchmarks/eval_v1_2_benchmark.py --task policy_precedence --model cogcore/CogCore-1.2-7.9B-Qwen3.5
```

## Roadmap

<p align="center">
  <img src="docs/figures/cogcore_roadmap.png" width="100%" alt="Cognitive Core Research and Release Roadmap" />
</p>

> **Full Roadmap:** See [**`ROADMAP.md`**](ROADMAP.md) for active milestones (`v1.2` cross-family validation, calibrated abstention, Auto-`α`, `14B` scale gate, and `CogCore-2.x`).

- [x] **`v1.0.0`:** Initial public release (`4` Apache-2.0 models, `2.01 GiB` GGUF, pure-Python CLI/proxy/MCP runtime, unseen BF16 `ConFiQA`/`RAGTruth`, 10-page PDF report).
- [x] **`v1.1.0`:** Clean-room equal-budget isolation (`3`-seed `4B` + `2`-seed `9B`), `AdaCAD` / `KAPE` / `ParamMute` baselines, paired-control contradiction detection (`80.1%` at `7.9B`), and 21-page Technical Report PDF.
- [x] **`v1.2.0`:** 3-family proof vs. `Martra 2025`, code-protected 3-seed frontier (`MATH-500` gap closed at `7.9B`), `<1 ms` portable linear probes, zero-cue implicit-authority stress test, open [`benchmarks/`](benchmarks/README.md) bundle, and 18-page Technical Report PDF.
- [x] **`v2.0.0`:** Modular `INT4` `.kvcart` runtime (`3.88×`, `75%` LRU hit rate), Selective Joint Re-Prefill (`100%` gated conflict across 4 backbone families), `Qwen3-14B → 12.6B` scale proof, post-heal `Auto-α` (`ρ=-1.000`), `CogCore-2.0-3.5B-Qwen3` (`2.09 GiB` GGUF), and 20-page Technical Report PDF.
- [ ] **`v2.x` Horizon:** Fused Triton/CUDA `INT4` KV dequant kernel (`12K+`), native `vLLM`/`LMCache` prefix-KV serving, pruned `CogCore-2.0-7.9B` GDN release, and pruned `Llama`/`SmolLM3` `v2.0` checkpoints.

## Repository Structure

```text
cognitive-core/
├── src/cogcore/      # Core library (pruning, memory, runtime, rl, envs, eval, cli.py)
├── examples/         # Real-world cookbooks (versioned policy, legal MSAs, Ollama, MCP)
├── scripts/          # Training, evaluation, figure/card generators, HF release tooling
├── tests/            # CPU verification suite (CI-verified green)
├── configs/          # Canonical v1.2, v1.1, v1.0 & .kvcart CAS configurations
├── benchmarks/       # Apache-2.0 policy precedence, zero-cue implicit authority & eval CLI
├── docs/             # Documentation hub, v2.0/v1.2/v1.1/v1.0 Technical Report PDFs, 9 hf_cards/, figures/
├── ROADMAP.md        # Public milestone roadmap
├── CONTRIBUTING.md   # Contributor setup & PR hygiene checklist
└── SECURITY.md       # Local-first security & reporting policy
```

## License

Code and all nine released `CogCore` model weights (`Qwen3.5` and `Qwen3` derivatives) are licensed under the **[Apache License 2.0](LICENSE)**.

## Citation

```bibtex
@misc{cogcore2026v2_0,
  title={Cognitive Core v2.0: Modular INT4 KV-Cache Cartridges, Selective Joint Re-Prefill for Cross-Shard Precedence, and Four-Architecture Validation},
  author={{CogCore Team}},
  year={2026},
  howpublished={\url{https://github.com/cogcore-org/cognitive-core}},
  note={Technical Report v2.0.0}
}
```
