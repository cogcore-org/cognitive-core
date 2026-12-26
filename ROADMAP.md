# Cognitive Core Roadmap

> **North Star:** Build a compact, open-weight **reasoning engine** whose static factual memory is physically stripped from core MLP weights and offloaded into swappable external cartridges—maximizing context faithfulness, zero-override policy/document grounding, and calibrated epistemic honesty without wasting dense parameters on stale trivia.

- **Website:** [cogcore-org.github.io](https://cogcore-org.github.io)
- **Model Zoo:** [huggingface.co/cogcore](https://huggingface.co/cogcore)
- **Latest Technical Report:** [Cognitive Core v2.1 Technical Report (PDF)](docs/Cognitive_Core_v2.1_Technical_Report.pdf)

---

## Shipped Milestones

| Release | Date | Flagship Deliverables | Key Verified Results |
| :--- | :---: | :--- | :--- |
| **`v1.0.0`** | 2026-12 | `8` drop-in uniform-pruned cores (`2.42B–7.95B`), `5` unpruned `Truth` controls, `5` `v0.1` prototypes, [v1.0 PDF](docs/Cognitive_Core_v1.0_Technical_Report.pdf) | Established cross-scale `~20%` uniform `128`-aligned MLP pruning frontier (`Qwen3.5-9B`, `Qwen3-4B`, `Llama-3.2-3B`) with multi-seed variance audit & `0` custom loader code |
| **`v1.1.0`** | 2026-12 | `5` multi-hop swappable-cartridge models (`3` GGUFs), `cogcore` CLI / OpenAI proxy / MCP server, [v1.1 PDF](docs/Cognitive_Core_v1.1_Technical_Report.pdf) | `Search-R1` + `AWA-RL` + `ZeroSearch` multi-hop loop (`47.0%` `RA-F1`, `0%` `FaithEval` override, tunable `1.0%` strict-override dial) |
| **`v1.2.0`** | 2026-12 | `2` real-world balanced models (`7.2B`, `3.5B` GGUF), SEC filing `.kvcart` validation, [v1.2 PDF](docs/Cognitive_Core_v1.2_Technical_Report.pdf) | Cut false abstention `12.7% → 5.3%`, lifted `LegalQA` to `58.8%` and `FaithEval-CF` to `88.0%`, verified `22.9×` TTFT speedup on real SEC filings |
| **`v2.0.0`** | 2026-12 | Native `.kvcart` CLI (`kv-pack`/`kv-info`/`kv-query`) & MCP tools, parent bleed controls, causal `FinanceBench` CoT audit, [v2.0 PDF](docs/Cognitive_Core_v2.0_Technical_Report.pdf) | Scaled disk-paged `CAS` `.kvcart` to **`N=1,000` (`100` shards, `≤96 MB` RAM)**: `100.0%` (`Llama-3.2-2.8B`) / `97.5%` (`Qwen3-3.5B`) recall, `0.0%` bleed/leak, `+20–23 pts` `K=2` multi-shard composition |
| **`v2.1.0`** *(Current)* | 2026-12 | **`CogCore-1.3-7.9B-Qwen3.5`**, **`CogCore-1.3-3.5B-Qwen3`** (`2.01 GiB` GGUF), upgraded `cogcore diff`, pure-Python `>=3.10` packaging, [v2.1 PDF](docs/Cognitive_Core_v2.1_Technical_Report.pdf) | **Unconfounded `2×2` causal pruning proof** (`+46.5 pts` `FE-Inc`, `p=3.5e-21`; `+14.0 pts` `FE-CF`, `p=7.3e-4`; `+7.3 pts` `n=400` `RA-F1` winning all 4 regimes), solved **Abstention Format-Overfitting** (`2.5% → 100.0%` `SciFact` `FAE`, `82.2%` `SciFact` acc), outperformed ACL 2025 `Context-DPO` (`6.7%` vs `17.3%` FA, `61%` vs `40%` `MBPP`), restored `FinanceBench` CoT (`64.7%` / `60.0%`) |

---

## Active Milestone: `v2.2.0` (Flagship Scale & External Benchmark Freeze)

- [ ] **Scale proven `v2.1` multi-format recipe to `Qwen3-14B → ~11.9B` pure-GQA drop-in core (`CogCore-1.3-11.9B-Qwen3`)** with a bundled `~7.0 GiB` `Q4_K_M` GGUF for single-command local Ollama / `llama.cpp` serving.
- [ ] **Matched unpruned `14B-Truth` control** trained under the identical zero-overlap multi-format recipe — completing a **3-scale (`4B`, `9B`, `14B`) unconfounded `2×2` causal proof**.
- [ ] **External RAG hallucination & conflict benchmarks:** Add **`RAGTruth`** (span-level RAG hallucination detection across QA, summarization, and data-to-text) and **`ConFiQA`** (multi-hop knowledge conflict benchmark from `Context-DPO`) across `3.5B`, `7.9B`, and `11.9B` flagships.
- [ ] **Curated 3-tier flagship storefront:** `3.5B` Laptop (`2.0 GiB` GGUF) · `7.9B` Server (`Qwen3.5`) · `11.9B` Flagship (`~7.0 GiB` GGUF).

---

## Future Research Horizon (`CogCore-2.x`)

> **Clean Decision Gate:** `v2.2.0` completes the drop-in Transformer (`CogCore-1.x`) research program. Opening `CogCore-2.x` requires committing to an architectural or serving-engine primitive rather than incremental SFT tuning:

- [ ] **Production Prefix-KV Serving for `.kvcart`:** Integrate disk-paged modular KV shards directly into `vLLM` / `LMCache` or `llama.cpp` prompt-cache APIs so `.kvcart` graduates from PyTorch research preview to production serving.
- [ ] **Native Core↔Memory Architecture:** Explore lightweight cross-attention / conditional-memory adapters trained jointly with modular external memory banks to eliminate per-document KV self-study latency (`40–73 s` → amortized single-pass ingestion).
- [ ] **Multi-Hop Synthesis Scaling:** Improve deep 3–4 hop retrieval synthesis (`MuSiQue` / `2Wiki` open-domain loops) without regressing single-turn abstention precision.
