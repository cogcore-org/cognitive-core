# Cognitive Core Roadmap

> **North Star:** Build a compact, honest, and swappable AI **reasoning engine** that decouples static factual memorization from core reasoning — offloading mutable facts into external cartridges while maintaining strict context faithfulness and epistemic honesty.

- **Website:** [cogcore-org.github.io](https://cogcore-org.github.io)
- **Model Zoo (`9` Apache-2.0 Models):** [huggingface.co/cogcore](https://huggingface.co/cogcore)
- **Technical Report (`v2.0` PDF):** [Cognitive Core v2.0 Technical Report (20p PDF)](docs/Cognitive_Core_v2.0_Technical_Report.pdf)

<p align="center">
  <img src="docs/figures/cogcore_roadmap.png" width="100%" alt="Cognitive Core Research and Release Roadmap (v1.0 to v2.x)" />
</p>

---

## Shipped: `v2.0.0` (December 2026)

| Deliverable | Summary |
| :--- | :--- |
| **`CogCore-2.0-3.5B-Qwen3`** | `3.60B` (`-10.56%` params vs. `Qwen3-4B`, `-15.8%` MLP width), bundled `2.09 GiB` `Q4_K_M` GGUF + `L32`/`L25` `.npz` probes, `-27.0 pp` closed-book trivia (`60.0%` vs `87.0%`), `99.5%` no-context abstention, `ConFiQA-300` `.kvcart INT4` vs. full-prompt (`68.7%` vs `67.7%`, `CI [-2, +4]`, `p=0.678`). |
| **Modular `INT4` `.kvcart` Runtime** | `3.88×` smaller shards (`581.9 → 150.0 MB` at `4K`), `0.0% → 75.0%` LRU hit rate (`480 MB`, `0` evictions), `7.97–11.43×` TTFT (`4K–8K`, `100%` acc), zero-FP32 in-place unpack, RoPE-delta & NoPE-aware stitching. |
| **Selective Joint Re-Prefill & `10B+` Validation** | Causal proof isolating independent-shard encoding (`0.090/0.468` vs `1.000/0.991`), `100%` gated conflict accuracy across 4 backbones, `Qwen3-14B → 12.6B` (`+14.0 pp` `S_swap`, tied `85%` `GSM8K`), post-heal `Auto-α` (`ρ=-1.000`), and 20-page Technical Report PDF. |

## Shipped: `v1.2.0` (December 2026)

| Deliverable | Summary |
| :--- | :--- |
| **`2` Code-Protected Flagship Cores** | `CogCore-1.2-7.9B-Qwen3.5` (ties Dense `9B` on `MATH-500` at `74.0%`, `+7.5 pp` `ConFiQA`, `82.2%` `SciFact` / `100%` `FAE`, `2.3×` faster p95) and `CogCore-1.2-3.5B-Qwen3` (`72.6%` `S_swap`, `4.0%` false refusal, `83.8%` `GSM8K`, `56.8%` `MBPP`, bundled `2.08 GiB` `Q4_K_M` GGUF). |
| **3-Family Proof vs. `Martra 2025`** | Replicated across `Qwen3/3.5`, `Llama-3.2-3B-Instruct`, and `SmolLM3-3B` (3:1 NoPE), preserving math where generic width pruning drops `GSM8K` by `−22` to `−31.5 pp`. |
| **`<1 ms` Portable Linear Probes & Benchmarks** | Bundled `29–46 KB` `.npz` sufficiency & precedence probes (`cogcore.runtime.probes`), zero-cue implicit-authority stress test (`0.802–0.886` zero-shot AUROC; `0.979–1.000` implicit-trained), open Apache-2.0 [`benchmarks/`](benchmarks/README.md) bundle, and 18-page NeurIPS-style Technical Report PDF. |

## Shipped: `v1.1.0` (December 2026)

| Deliverable | Summary |
| :--- | :--- |
| **`2` Clean-Room Apache-2.0 Cores** | `CogCore-1.1-7.9B-Qwen3.5` (`66.0%` `S_swap`, `80.1%` `CONFLICT:`, `83.3%` `SciFact` / `100%` `FAE`) and `CogCore-1.1-3.5B-Qwen3` (`73.6%` `S_swap`, `72.8%` `ConFiQA`, `2.01 GiB` GGUF). |
| **Mechanistic Proofs & Report** | Equal-budget isolation (`KAPE`/`ParamMute`/`AdaCAD`), pathway attenuation proofs, paired-control contradiction fix, and 21-page Technical Report PDF. |

## Shipped: `v1.0.0` (December 2026)

- `4` drop-in Apache-2.0 models (initial cores + dense `Truth` controls), pure-Python `.cartridge` CLI/proxy/MCP runtime, `.kvcart` research preview (`N=1,000`, `≤96 MB` RAM), and 10-page Technical Report PDF.

---

## Active & Next Milestones (`v2.x` Horizon)

- [x] **`>10B` Scale Validation (`Qwen3-14B → 12.6B`):** Confirmed `+14.0 pp` `S_swap`, `-26.0 pp` false refusal, tied `85.0%` `GSM8K`, and `0.0%` `ConFiQA` override at `α=0.35`.
- [x] **Post-Heal Adaptive `α` Calibration:** Confirmed monotonic `Spearman = -1.000` correlation on `Llama-3.2-3B-Instruct`.
- [ ] **Fused Triton/CUDA `INT4` KV Kernel:** Eliminate the `12K+` PyTorch unpack latency inflection (`229.9 ms` vs `154.8 ms` `BF16`).
- [ ] **Native `vLLM` / `LMCache` Prefix-KV Serving:** Expose modular `.kvcart` shards directly inside production serving engines.
- [ ] **Expanded `v2.0` Model Family:** Release pruned `CogCore-2.0-7.9B` hybrid GDN checkpoint (`L21` probes) and pruned `Llama`/`SmolLM3` cores.
