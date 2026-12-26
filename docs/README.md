# Cognitive Core Documentation Hub

All technical documentation, visual figures, and model cards for **Cognitive Core**.

> **Project Website:** [cogcore-org.github.io](https://cogcore-org.github.io)

## Technical Reports (NeurIPS-Style PDFs)

- [**Cognitive Core v2.1 Technical Report (PDF)**](Cognitive_Core_v2.1_Technical_Report.pdf) — Unconfounded cross-scale `2×2` causal pruning proof (`+46.5 pts` `FaithEval-Inc`, `p=3.5e-21`; `+14.0 pts` `FaithEval-CF`, `p=7.3e-4`; `+7.3 pts` `n=400` Multi-Hop `RA-F1`), the *Abstention Format-Overfitting Trap* and zero-overlap multi-format cure (`2.5% → 100.0%` `SciFact` `FAE`, `82.2%` `SciFact` acc), external ACL 2025 `Context-DPO` baseline comparison, and `CogCore-1.3` flagships (`7.9B` & `3.5B` `2.01 GiB` GGUF).
- [**Cognitive Core v2.0 Technical Report (PDF)**](Cognitive_Core_v2.0_Technical_Report.pdf) — Cross-architecture disk-paged modular KV (`CAS` `.kvcart`) scaling to `N=1,000` (`97.5%–100.0%` under `96 MB` RAM cap), multi-shard composition (`K=1..4`), native CLI/MCP `.kvcart` runtime, parent bleed controls, causal `FinanceBench` CoT audit, and honest negative results.
- [**Cognitive Core v1.2 Technical Report (PDF)**](Cognitive_Core_v1.2_Technical_Report.pdf) — Real-world grounded calibration, linear `50/50` weight merging, `FinanceBench` CoT recovery (`55.3%`), `CAS` `N=300` (`100%` recall/CF flip), and real `~9k`-token SEC filing `.kvcart` validation (`100%` disjoint abstention, `22.9×` TTFT).
- [**Cognitive Core v1.1 Technical Report (PDF)**](Cognitive_Core_v1.1_Technical_Report.pdf) — Multi-hop swappable-cartridge reasoning (`Search-R1` + `AWA-RL` + `ZeroSearch`), the *Residual-Trivia → Override Law*, the `cogcore` live-swap CLI/proxy/MCP runtime, and preliminary `CogCore-2` (`CAS`) disk-paged modular KV scaling.
- [**Cognitive Core v1.0 Technical Report (PDF)**](Cognitive_Core_v1.0_Technical_Report.pdf) — Cross-scale `~20%` uniform `128`-aligned MLP pruning frontier, multi-seed variance audit, Mode 3D 3-way routing, and real-Wikipedia open-book loop.

## Visual Figures (`docs/figures/`)

| Figure | Description |
| :--- | :--- |
| [`cogcore_banner.png`](figures/cogcore_banner.png) | Repository hero banner (300 DPI) |
| [`cogcore_architecture.png`](figures/cogcore_architecture.png) | 3-lane "Bookless CPU + Swappable Hard Drive" architecture diagram |
| [`cogcore_v2_1_causal_2x2.png`](figures/cogcore_v2_1_causal_2x2.png) | Unconfounded `2×2` causal pruning proof (`95%` Wilson CIs) & `n=400` Multi-Hop comparison (`v2.1`) |
| [`cogcore_v2_1_format_and_dpo.png`](figures/cogcore_v2_1_format_and_dpo.png) | Abstention Format-Overfitting Trap (`SciFact` `FAE`) & ACL 2025 `Context-DPO` comparison (`v2.1`) |
| [`cogcore_diff_terminal.png`](figures/cogcore_diff_terminal.png) | Verified live `cogcore diff` terminal output (`Qwen3.5-9B Base 5/8` vs. `CogCore-1.3-7.9B 8/8`) |
| [`cogcore_2_n1000_cross_arch.png`](figures/cogcore_2_n1000_cross_arch.png) | Cross-architecture `CAS` `N=1,000` scaling (`Qwen3-3.5B` & `Llama-3.2-2.8B`) and `K=1..4` multi-shard composition |
| [`cogcore_2_controls_and_cot.png`](figures/cogcore_2_controls_and_cot.png) | Parent bleed controls (`N=100`), cross-arch composition (`K=1..4`), and causal `FinanceBench` CoT audit (`v2.0`) |
| [`v1_2_realworld_audit.png`](figures/v1_2_realworld_audit.png) | Real-world domain & faithfulness panel (`n=80–300`) and `7.2B` guardrails (`v1.2`) |
| [`v1_2_cas_and_longdoc.png`](figures/v1_2_cas_and_longdoc.png) | `CAS` `N=300` scaling & real `~9k`-token SEC filing `.kvcart` benchmark (`v1.2`) |
| [`cogcore_1_1_multihop_comparison.png`](figures/cogcore_1_1_multihop_comparison.png) | `n=400` multi-hop suite & `n=100` 4-pillar retention across `CogCore-1.1` |
| [`cogcore_2_cas_preview.png`](figures/cogcore_2_cas_preview.png) | Preliminary disk-paged modular KV (`CAS`) scaling under `96 MB` cap |
| [`pareto_frontier.png`](figures/pareto_frontier.png) | Cross-scale `~20%` uniform MLP pruning Pareto frontier (`v1.0`) |
| [`ablation_multiseed.png`](figures/ablation_multiseed.png) | Controlled multi-seed pruning variance audit (`v1.0`) |
| [`cartridges_router_scaling.png`](figures/cartridges_router_scaling.png) | Mode 3D 3-way routing & monolithic KV saturation cliff (`v1.0`) |
| [`openbook_wikipedia_loop.png`](figures/openbook_wikipedia_loop.png) | End-to-end real-Wikipedia open-book RAG loop (`v1.0`) |

## Model Cards (`docs/hf_cards/`, `27` Dedicated Cards)

### `CogCore-1.3` Multi-Format Flagships (Recommended, `2` Models)
- [`cogcore_1.3_7.9b_qwen35.md`](hf_cards/cogcore_1.3_7.9b_qwen35.md) ★
- [`cogcore_1.3_3.5b_qwen3.md`](hf_cards/cogcore_1.3_3.5b_qwen3.md) *(GGUF `2.01 GiB`)*

### `CogCore-1.2` Balanced Real-World Family (`2` Models)
- [`cogcore_1.2_7.2b_qwen35_compact.md`](hf_cards/cogcore_1.2_7.2b_qwen35_compact.md) ★
- [`cogcore_1.2_3.5b_qwen3.md`](hf_cards/cogcore_1.2_3.5b_qwen3.md) *(GGUF)*

### `CogCore-1.1` Multi-Hop Family (`5` Models)
- [`cogcore_1.1_7.2b_qwen35_compact.md`](hf_cards/cogcore_1.1_7.2b_qwen35_compact.md) ★
- [`cogcore_1.1_7.9b_qwen35.md`](hf_cards/cogcore_1.1_7.9b_qwen35.md)
- [`cogcore_1.1_3.5b_qwen3_cal.md`](hf_cards/cogcore_1.1_3.5b_qwen3_cal.md) *(GGUF)*
- [`cogcore_1.1_3.5b_qwen3.md`](hf_cards/cogcore_1.1_3.5b_qwen3.md) *(GGUF)*
- [`cogcore_1.1_2.8b_llama32.md`](hf_cards/cogcore_1.1_2.8b_llama32.md) *(GGUF)*

### `CogCore-1` Drop-In Family (`v1.0`, `8` Models)
- [`cogcore_1_7.9b_qwen35.md`](hf_cards/cogcore_1_7.9b_qwen35.md) · [`cogcore_1_7.2b_qwen35_compact.md`](hf_cards/cogcore_1_7.2b_qwen35_compact.md) · [`cogcore_1_3.2b_qwen35_compact.md`](hf_cards/cogcore_1_3.2b_qwen35_compact.md)
- [`cogcore_1_3.5b_qwen3.md`](hf_cards/cogcore_1_3.5b_qwen3.md) · [`cogcore_1_3.0b_qwen3_compact.md`](hf_cards/cogcore_1_3.0b_qwen3_compact.md)
- [`cogcore_1_2.8b_llama32.md`](hf_cards/cogcore_1_2.8b_llama32.md) · [`cogcore_1_2.3b_llama32_compact.md`](hf_cards/cogcore_1_2.3b_llama32_compact.md) · [`cogcore_1_2.3b_llama32_strict.md`](hf_cards/cogcore_1_2.3b_llama32_strict.md)

### Unpruned `Truth` Baselines (`v1.0`, `5` Models) & Early Prototypes (`v0.1`, `5` Models)
- **Truth Baselines:** [`9B-Qwen3.5`](hf_cards/cogcore_1_9b_qwen35_truth.md) · [`4B-Qwen3.5`](hf_cards/cogcore_1_4b_qwen35_truth.md) · [`4B-Qwen3`](hf_cards/cogcore_1_4b_qwen3_truth.md) · [`4B-Qwen3-MaxConflict`](hf_cards/cogcore_1_4b_qwen3_truth_maxconflict.md) · [`3B-Llama3.2`](hf_cards/cogcore_1_3b_llama32_truth.md)
- **`v0.1` Prototypes:** [`6.5B-Qwen3.5`](hf_cards/cogcore_0.1_6.5b_qwen35_nonuniform.md) · [`6.5B-Soup`](hf_cards/cogcore_0.1_6.5b_qwen35_nonuniform_soup.md) · [`3.8B-Qwen3.5`](hf_cards/cogcore_0.1_3.8b_nonuniform.md) · [`2.2B-Llama3.2`](hf_cards/cogcore_0.1_2.2b_nonuniform.md) · [`1.9B-SmolLM3`](hf_cards/cogcore_0.1_1.9b_nonuniform.md)
