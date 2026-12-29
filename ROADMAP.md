# Cognitive Core Roadmap

> **North Star:** Build a compact, honest, and swappable AI **reasoning engine** that decouples static factual memorization from core reasoning — offloading mutable facts into external cartridges while maintaining strict context faithfulness and epistemic honesty.

- **Website:** [cogcore-org.github.io](https://cogcore-org.github.io)
- **Model Zoo (`8` Apache-2.0 Models):** [huggingface.co/cogcore](https://huggingface.co/cogcore)
- **Technical Report (`v1.2` PDF):** [Cognitive Core v1.2 Technical Report (PDF)](docs/Cognitive_Core_v1.2_Technical_Report.pdf)

<p align="center">
  <img src="docs/figures/cogcore_roadmap.png" width="100%" alt="Cognitive Core Research and Release Roadmap (v1.0 to v2.x)" />
</p>

---

## Shipped: `v1.2.0` (December 2026)

| Deliverable | Summary |
| :--- | :--- |
| **`2` Code-Protected Flagship Cores** | `CogCore-1.2-7.9B-Qwen3.5` (ties Dense `9B` on `MATH-500` at `74.0%`, `+7.5 pp` `ConFiQA`, `82.2%` `SciFact` / `100%` `FAE`, `2.3×` faster p95) and `CogCore-1.2-3.5B-Qwen3` (`72.6%` `S_swap`, `4.0%` false refusal, `83.8%` `GSM8K`, `56.8%` `MBPP`, bundled `2.08 GiB` `Q4_K_M` GGUF). |
| **3-Family Proof vs. `Martra 2025`** | Replicated across `Qwen3/3.5`, `Llama-3.2-3B-Instruct`, and `SmolLM3-3B` (3:1 NoPE), preserving math where generic width pruning drops `GSM8K` by `−22` to `−31.5 pp`. |
| **`<1 ms` Portable Linear Probes & Benchmarks** | Bundled `29–46 KB` `.npz` sufficiency & precedence probes (`cogcore.runtime.probes`), zero-cue implicit-authority stress test (`0.802–0.886` zero-shot AUROC; `0.979–1.000` implicit-trained), open Apache-2.0 [`benchmarks/`](benchmarks/README.md) bundle, and 9-page NeurIPS-style Technical Report PDF. |

## Shipped: `v1.1.0` (December 2026)

| Deliverable | Summary |
| :--- | :--- |
| **`2` Clean-Room Apache-2.0 Cores** | `CogCore-1.1-7.9B-Qwen3.5` (`66.0%` `S_swap`, `80.1%` `CONFLICT:`, `83.3%` `SciFact` / `100%` `FAE`) and `CogCore-1.1-3.5B-Qwen3` (`73.6%` `S_swap`, `72.8%` `ConFiQA`, `2.01 GiB` GGUF). |
| **Mechanistic Proofs & Report** | Equal-budget isolation (`KAPE`/`ParamMute`/`AdaCAD`), pathway attenuation proofs, paired-control contradiction fix, and 21-page Technical Report PDF. |

## Shipped: `v1.0.0` (December 2026)

- `4` drop-in Apache-2.0 models (initial cores + dense `Truth` controls), pure-Python `.cartridge` CLI/proxy/MCP runtime, `.kvcart` research preview (`N=1,000`, `≤96 MB` RAM), and 10-page Technical Report PDF.

---

## Active & Next Milestones (`>10B` Scale & `CogCore-2.x`)

- [ ] **`>10B` Scale Validation (`Qwen3-14B`):** Test whether the `7.9B` zero-math-tax compaction sweet spot holds above `10B` (`Dense 14B` vs. compacted `12.6B`).
- [ ] **Post-Heal Adaptive `α` Calibration:** Replace failed pre-heal auto-`α` with post-heal calibration targeting the `CB ≈ 50–58%` band automatically.
- [ ] **Production Prefix-KV Serving for `.kvcart`:** Integrate disk-paged modular KV shards directly into `vLLM` / `LMCache` or `llama.cpp` prompt-cache APIs.
- [ ] **Native Core↔Memory Architecture (`CogCore-2.0`):** Explore conditional-memory / cross-attention adapters trained jointly with swappable external memory stores.
