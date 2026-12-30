# Cognitive Core v2.0 Documentation Hub

All technical documentation, visual figures, and model cards for **Cognitive Core v2.0** (and prior **v1.2** / **v1.1** / **v1.0**).

> **Project Website:** [cogcore-org.github.io](https://cogcore-org.github.io) · **Open Benchmarks:** [`benchmarks/`](../benchmarks/README.md)

## Technical Reports (NeurIPS-Style PDFs)

- [**Cognitive Core v2.0 Technical Report (PDF)**](Cognitive_Core_v2.0_Technical_Report.pdf) — 20-page NeurIPS-style report covering the modular `INT4` `.kvcart` runtime (`3.88×`, `75.0%` LRU hit rate), fair 3-axis attribution, `ConFiQA-300` `.kvcart` parity (`p=0.678`), causal proof of Selective Joint Re-Prefill (`100%` gated conflict across 4 backbone families), `Qwen3-14B → 12.6B` scale validation (`+14.0 pp` `S_swap`), and post-heal `Auto-α` (`ρ=-1.000`).
- [**Cognitive Core v1.2 Technical Report (PDF)**](Cognitive_Core_v1.2_Technical_Report.pdf) — 18-page NeurIPS-style report covering code-protected MLP compaction (`3` seeds), high-`n` `10,000`-resample paired bootstrap CIs (`MATH-500` gap closed to `-0.5 pp` at `7.9B`, `+7.5 pp` `ConFiQA`), cross-family generalization vs. `Martra 2025` (`Llama-3.2-3B`, `SmolLM3-3B`, `Qwen3.5-4B`), portable `<1 ms` linear probes (`cogcore.runtime.probes`), zero-cue implicit-authority stress test, and honest negative findings.
- [**Cognitive Core v1.1 Technical Report (PDF)**](Cognitive_Core_v1.1_Technical_Report.pdf) — 21-page clean-room isolation report covering SwiGLU channel compaction, `KAPE`/`ParamMute`/`AdaCAD` baselines, pathway attenuation proofs, and paired-control contradiction grounding.
- [**Cognitive Core v1.0 Technical Report (PDF)**](Cognitive_Core_v1.0_Technical_Report.pdf) — 10-page foundational release report covering system architecture, multi-format calibration, ACL 2025 `Context-DPO`, unseen BF16 `ConFiQA`/`RAGTruth`, and swappable `.cartridge` / `.kvcart` runtimes.

## Visual Figures (`docs/figures/`)

| Figure | Description |
| :--- | :--- |
| [`cogcore_v2_0_fair_3axis.png`](figures/cogcore_v2_0_fair_3axis.png) | `v2.0` fair 3-axis decomposition (GPU KV reuse, `3.88× INT4` LRU hit rate, `K`-scaling) |
| [`cogcore_v2_0_precedence_causal.png`](figures/cogcore_v2_0_precedence_causal.png) | `v2.0` causal ablation proving independent-shard encoding breaks cross-shard precedence |
| [`cogcore_v2_0_4arch_transfer.png`](figures/cogcore_v2_0_4arch_transfer.png) | `v2.0` 4-architecture transfer matrix (`Qwen3`, `Qwen3.5 GDN`, `Llama-3.2`, `SmolLM3`) |
| [`cogcore_v1_2_frontier_3seed.png`](figures/cogcore_v1_2_frontier_3seed.png) | `v1.2` vs. `v1.1` & matched dense controls (`10,000`-resample paired bootstrap 95% CIs) |
| [`cogcore_v1_2_cross_family_martra.png`](figures/cogcore_v1_2_cross_family_martra.png) | Cross-family proof (`Llama-3.2-3B`, `SmolLM3-3B`, `Qwen3.5-4B`) vs. generic MLP pruning (`Martra 2025`) |
| [`cogcore_v1_2_probe_pareto.png`](figures/cogcore_v1_2_probe_pareto.png) | `<1 ms` linear sufficiency Pareto frontier & zero-cue implicit-authority precedence AUROC |
| [`cogcore_v1_2_policy_precedence.png`](figures/cogcore_v1_2_policy_precedence.png) | Versioned-policy precedence regimes (`n=200`) and single-pass p95 latency vs. dense |
| [`cogcore_banner.png`](figures/cogcore_banner.png) | Repository hero banner (300 DPI) |
| [`cogcore_roadmap.png`](figures/cogcore_roadmap.png) | Visual research & release roadmap (300 DPI) |
| [`cogcore_architecture.png`](figures/cogcore_architecture.png) | 3-lane "Bookless CPU + Swappable Hard Drive" architecture diagram |
| [`cogcore_v1_1_sweet_spot.png`](figures/cogcore_v1_1_sweet_spot.png) | `v1.1` cross-scale contextual updating (`S_swap`) vs. closed-book recall sweet spot |
| [`cogcore_v1_1_baselines.png`](figures/cogcore_v1_1_baselines.png) | `v1.1` clean-room equal-budget baseline comparisons |
| [`cogcore_v1_1_mechanisms.png`](figures/cogcore_v1_1_mechanisms.png) | `v1.1` mechanistic proofs: partial restoration, pathway attenuation AUC, hidden prior `[E0]` |
| [`cogcore_v1_0_benchmarks.png`](figures/cogcore_v1_0_benchmarks.png) | `v1.0` core suite & unseen `ConFiQA` / `RAGTruth` (`BF16`, `n=600`) |
| [`cogcore_diff_terminal.png`](figures/cogcore_diff_terminal.png) | Verified live `cogcore diff` output |
| [`cogcore_2_n1000_cross_arch.png`](figures/cogcore_2_n1000_cross_arch.png) | Research preview: disk-paged `.kvcart` scaling (`N=1,000`, `≤96 MB` RAM) |

## Model Cards (`docs/hf_cards/`, `9` Dedicated Cards)

### `Cognitive Core v2.0` (Modular `INT4` `.kvcart` & Selective Joint Re-Prefill)
- [`cogcore_2.0_3.5b_qwen3.md`](hf_cards/cogcore_2.0_3.5b_qwen3.md) — Flagship `.kvcart INT4` Core (`3.60B`, `-10.56%` params, `3.88×` KV, `75%` LRU hit rate, `99.5%` no-ctx abstain, bundled `2.09 GiB` `Q4_K_M` GGUF + `L32/L25` probes, Apache-2.0)

### `Cognitive Core v1.2` (Code-Protected Frontier + `<1 ms` Linear Probes)
- [`cogcore_1.2_7.9b_qwen35.md`](hf_cards/cogcore_1.2_7.9b_qwen35.md) — Flagship Server Core (`7.95B`, `MATH-500 74.0%` tied w/ dense, `+7.5 pp` `ConFiQA`, bundled `.npz` probes, Apache-2.0)
- [`cogcore_1.2_3.5b_qwen3.md`](hf_cards/cogcore_1.2_3.5b_qwen3.md) — Flagship Laptop Core (`3.60B`, `-10.56%` params, `GSM8K 83.8%`, `MBPP 56.8%`, bundled `2.08 GiB` `Q4_K_M` GGUF + `.npz` probes, Apache-2.0)

### `Cognitive Core v1.1` (Clean-Room Equal-Budget)
- [`cogcore_1.1_7.9b_qwen35.md`](hf_cards/cogcore_1.1_7.9b_qwen35.md) — Clean-Room Server Core (`7.95B`, `80.1%` `CONFLICT:`, `83.3%` `SciFact`, Apache-2.0)
- [`cogcore_1.1_3.5b_qwen3.md`](hf_cards/cogcore_1.1_3.5b_qwen3.md) — Clean-Room Laptop Core (`3.46B`, `73.6%` `S_swap`, `72.8%` `ConFiQA`, `2.01 GiB` GGUF, Apache-2.0)

### `Cognitive Core v1.0` (Foundational Release & Unpruned Dense Controls)
- [`cogcore_1.0_7.9b_qwen35.md`](hf_cards/cogcore_1.0_7.9b_qwen35.md) — Multi-Format Server Core (`7.95B`, Apache-2.0)
- [`cogcore_1.0_3.5b_qwen3.md`](hf_cards/cogcore_1.0_3.5b_qwen3.md) — Multi-Format Laptop Core (`3.46B`, `2.01 GiB` GGUF, Apache-2.0)
- [`cogcore_1.0_9b_qwen35_truth.md`](hf_cards/cogcore_1.0_9b_qwen35_truth.md) — Unpruned Dense Control (`8.95B`, Apache-2.0)
- [`cogcore_1.0_4b_qwen3_truth.md`](hf_cards/cogcore_1.0_4b_qwen3_truth.md) — Unpruned Dense Control (`4.02B`, Apache-2.0)
