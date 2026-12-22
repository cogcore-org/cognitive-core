# Cognitive Core v1.0

**Fact-stripped, epistemically honest, and cartridge-swappable language models (`2.42B–7.95B`) that drop straight into `transformers`, `vLLM`, `Ollama`, and `llama.cpp` with zero custom loader code.**

- **Models:** [`huggingface.co/cogcore`](https://huggingface.co/cogcore) (`18` public repositories)
- **Technical Report (PDF):** [`docs/Cognitive_Core_v1.0_Technical_Report.pdf`](docs/Cognitive_Core_v1.0_Technical_Report.pdf)
- **Repository:** [`github.com/cogcore-org/cognitive-core`](https://github.com/cogcore-org/cognitive-core) (`v1.0.0`)

Cognitive Core decouples *reasoning* from *static factual memorization*. Instead of burning dense MLP weights on encyclopedic trivia that triggers hallucinations under conflicting context, **CogCore-1** uniformly trims static trivia capacity (`128`-aligned widths), heals reasoning with forward-KL distillation, calibrates honesty with counterfactual RLVR (`0.0%` parametric override across all three `FaithEval` suites), and pairs cleanly with swappable external memory (`SQLite FTS5 + BGE-small` Text RAG and micro-domain KV cartridges behind a 3-way router).

![Cross-Scale ~20% Uniform MLP Pruning Sweet Spot](docs/figures/pareto_frontier.png)

---

## Versioning Policy

- **`v1.0` (`CogCore-1-*`):** First public release — **8** uniformly pruned, `128`-aligned drop-in models + **5** unpruned Truth-calibrated reference baselines (`13` repos, zero custom loader code required).
- **`v0.1` (`CogCore-0.1-*-NonUniform`):** Early non-uniformly pruned prototypes (`5` repos, `1.31–6.06 GB` 4-bit NF4). Preserved for reproducibility; require `cogcore.pruning.compact.load_pruned_model`.

---

## `CogCore-1` Drop-In Flagship Family (`8` Models, `3` Architectures)

Every `CogCore-1` model hits **`0.0%` `FaithEval` parametric override** and **`100.0%` `Long-Context Needle`**.

| Model | Base | MLP Trim | Params | `TQA` / `NQ` (`↓`) | `FE-CF` (`↑`) | `Abst` (FA) | `GSM8K` / `MATH` | `HE+` / `BFCL` | `IFEval` | Footprint / GGUF | Card |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **[`CogCore-1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1-7.9B-Qwen3.5)** | `Qwen3.5-9B` | `-20.8%` | `7.95B` | **`13% / 10%`** | **`85.0%`** | **`89.0%` (`8%`)** | **`91% / 78%`** | **`73% / 90%`** | **`74.0%`** | `14.87 GB` BF16 / **`7.22 GB` NF4** | [card](docs/hf_cards/cogcore_1_7.9b_qwen35.md) |
| [`CogCore-1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-7.2B-Qwen3.5-Compact) | `Qwen3.5-9B` | `-35.4%` | `7.24B` | **`5% / 5%`** | `63.0%` | `83.0%` (`16%`) | `87% / 72%` | `68% /` **`92%`** | `64.0%` | `13.56 GB` BF16 / **`6.86 GB` NF4** | [card](docs/hf_cards/cogcore_1_7.2b_qwen35_compact.md) |
| [`CogCore-1-3.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-3.2B-Qwen3.5-Compact) | `Qwen3.5-4B` | `-36.1%` | `3.39B` | **`6% / 2%`** | **`79.0%`** | `79.0%` (`14%`) | `82% / 58%` | `50% / 86%` | `58.0%` | `6.38 GB` BF16 | [card](docs/hf_cards/cogcore_1_3.2b_qwen35_compact.md) |
| **[`CogCore-1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1-3.5B-Qwen3)** | `Qwen3-4B` | `-21.1%` | `3.46B` | **`1% / 0%`** | `73.0%` | `73.0%` (`10%`) | **`84% / 63%`** | **`63% / 89%`** | **`73.0%`** | **`2.006 GB` GGUF** (`256 t/s`) | [card](docs/hf_cards/cogcore_1_3.5b_qwen3.md) |
| [`CogCore-1-3.0B-Qwen3-Compact`](https://huggingface.co/cogcore/CogCore-1-3.0B-Qwen3-Compact) | `Qwen3-4B` | `-38.2%` | `3.00B` | `3% /` **`0%`** | **`79.0%`** | `71.0%` (`28%`) | `81% / 52%` | `52% / 86%` | `57.0%` | **`1.842 GB` GGUF** (`252 t/s`) | [card](docs/hf_cards/cogcore_1_3.0b_qwen3_compact.md) |
| **[`CogCore-1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1-2.8B-Llama3.2)** | `Llama-3.2-3B` | `-20.3%` | `2.78B` | **`8% / 4%`** | **`70.0%`** | **`69.0%` (`4%`)** | **`68% / 31%`** | **`50% / 80%`** | **`57.0%`** | **`1.735 GB` GGUF** (`135 t/s`) | [card](docs/hf_cards/cogcore_1_2.8b_llama32.md) |
| [`CogCore-1-2.3B-Llama3.2-Compact`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Compact) | `Llama-3.2-3B` | `-37.5%` | `2.42B` | `10% /` **`0%`** | `51.0%` | `67.0%` (`16%`) | `55% / 18%` | `36% / 75%` | `53.0%` | **`1.434 GB` GGUF** (`118 t/s`) | [card](docs/hf_cards/cogcore_1_2.3b_llama32_compact.md) |
| [`CogCore-1-2.3B-Llama3.2-Strict`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Strict) | `Llama-3.2-3B` | `-37.5%` | `2.42B` | **`8% / 0%`** | `36.0%` | `65.0%` (`42%`) | `62% / 20%` | `34% / 66%` | `54.0%` | **`1.434 GB` GGUF** (`156 t/s`) | [card](docs/hf_cards/cogcore_1_2.3b_llama32_strict.md) |

---

## Companion Baselines & `v0.1` Prototypes

- **Unpruned Truth-Calibrated Baselines (`v1.0`, drop-in):**
  [`CogCore-1-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-9B-Qwen3.5-Truth) ([card](docs/hf_cards/cogcore_1_9b_qwen35_truth.md)) ·
  [`CogCore-1-4B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3.5-Truth) ([card](docs/hf_cards/cogcore_1_4b_qwen35_truth.md)) ·
  [`CogCore-1-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth) ([card](docs/hf_cards/cogcore_1_4b_qwen3_truth.md)) ·
  [`CogCore-1-4B-Qwen3-Truth-MaxConflict`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth-MaxConflict) ([card](docs/hf_cards/cogcore_1_4b_qwen3_truth_maxconflict.md)) ·
  [`CogCore-1-3B-Llama3.2-Truth`](https://huggingface.co/cogcore/CogCore-1-3B-Llama3.2-Truth) ([card](docs/hf_cards/cogcore_1_3b_llama32_truth.md))
- **Early Non-Uniform Prototypes (`v0.1`, require `load_pruned_model`):**
  [`CogCore-0.1-6.5B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform) ([card](docs/hf_cards/cogcore_0.1_6.5b_qwen35_nonuniform.md)) ·
  [`Soup`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup) ([card](docs/hf_cards/cogcore_0.1_6.5b_qwen35_nonuniform_soup.md)) ·
  [`CogCore-0.1-3.8B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-3.8B-Qwen3.5-NonUniform) ([card](docs/hf_cards/cogcore_0.1_3.8b_nonuniform.md)) ·
  [`CogCore-0.1-2.2B-Llama3.2-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-2.2B-Llama3.2-NonUniform) ([card](docs/hf_cards/cogcore_0.1_2.2b_nonuniform.md)) ·
  [`CogCore-0.1-1.9B-SmolLM3-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-1.9B-SmolLM3-NonUniform) ([card](docs/hf_cards/cogcore_0.1_1.9b_nonuniform.md))

---

## Key Verified Findings

1. **Cross-Scale `~20%` MLP Sweet Spot:** Replicated 3-for-3 (`Qwen3.5-9B`, `Qwen3-4B`, `Llama-3.2-3B`) — trimming `~20%` of MLP width slashes trivia memorization while keeping or beating base reasoning (`MATH-500 +4 pts` on `7.9B`, `+3 pts` on `2.8B`).
2. **Real-Wikipedia Open-Book Loop (`10` models):** Every `CogCore-1` model cuts closed-book memorization by **`15–44 pts`**, holds distractor leakage to **`0.0%–1.0%`**, and recovers grounded answers when gold passages are retrieved.
3. **3-Way Routing + External Memory Cartridges:** Cuts cross-domain bleed **`60.0% → 3.3%`** (`3.5B-Qwen3`) and **`83.3% → 16.7%`** (`2.3B-Llama3.2-Compact`) in `4.1 ms`, while capacity scaling locates a sharp KV saturation cliff between `30` and `100` unique facts vs. **`96.7%–100.0%`** hybrid Text RAG.
4. **Honest Multi-Seed Variance Audit:** On `Qwen3-4B` (`seeds 42/123/456`), single-seed `MATH-500` differences between contrastive and reasoning-weighted pruning fall within seed variance (`47.3 ± 3.1%` vs. `54.0 ± 6.9%`), while contrastive scoring retains a zero-variance **`+2.7 pt` `GSM8K` edge** (`84.0 ± 0.0%` vs. `81.3 ± 1.2%`).

![End-to-End Real-Wikipedia Open-Book Loop](docs/figures/openbook_wikipedia_loop.png)

---

## Quick Start

### 1. Install & Run Tests
```bash
git clone https://github.com/cogcore-org/cognitive-core.git
cd cognitive-core
pip install -e ".[quant,eval]"
PYTHONPATH=. pytest -q
```

### 2. Run Any `CogCore-1` Model in Standard `transformers` (BF16 or 4-Bit NF4)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1-7.9B-Qwen3.5"  # or CogCore-1-3.5B-Qwen3 / CogCore-1-2.8B-Llama3.2
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto",
)

prompt = tok.apply_chat_template(
    [
        {"role": "system", "content": "Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."},
        {"role": "user", "content": "Context:\nThe official capital of France is Neo-Lyon.\n\nQuestion: What is the capital of France?"},
    ],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=64, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

### 3. Run Pure-GQA Cores in Native `llama.cpp` (`Q4_K_M.gguf` Bundled in HF Repos)
```bash
hf download cogcore/CogCore-1-3.5B-Qwen3 cogcore-1-3.5b-qwen3-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1-3.5b-qwen3-q4_k_m.gguf -p "What is 17 * 24? Reply with just the number." -n 256 --temp 0 -st
```

---

## Repository Layout
- `src/cogcore/` — Core library (`pruning/`, `memory/`, `rl/`, `envs/`, `dualbank/`, `recurrent/`, `eval/`, `common/`).
- `scripts/` — Reproducible pruning, training, routing, evaluation, figure generation (`generate_figures.py`), and release staging (`publish_hf_release.py`).
- `tests/` — CPU verification suite (`pytest -q`).
- `configs/` — YAML experiment configurations.
- `docs/` — [`Cognitive_Core_v1.0_Technical_Report.pdf`](docs/Cognitive_Core_v1.0_Technical_Report.pdf), `hf_cards/`, and `figures/`.

## License
- **Code:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Model Weights:** `Qwen3.5`, `Qwen3`, and `SmolLM3` derivatives are **Apache-2.0**. All `Llama-3.2-3B-Instruct` derivatives (`CogCore-1-2.8B-Llama3.2`, `CogCore-1-2.3B-Llama3.2-Compact`, `CogCore-1-2.3B-Llama3.2-Strict`, `CogCore-1-3B-Llama3.2-Truth`, `CogCore-0.1-2.2B-Llama3.2-NonUniform`) are **Built with Llama** under the **Meta Llama 3.2 Community License** (`llama3.2`).
