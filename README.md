# Cognitive Core v1.1

**Fact-stripped, epistemically honest, and multi-hop cartridge-swappable language models (`2.42B–7.95B`) that drop straight into `transformers`, `vLLM`, `Ollama`, and `llama.cpp`, paired with a live-swap CLI, OpenAI proxy, and MCP server.**

- **Models:** [`huggingface.co/cogcore`](https://huggingface.co/cogcore) (`18` live `v1.0`/`v0.1` repos + `5` staged `v1.1` repos)
- **Technical Reports (PDF):** [`docs/Cognitive_Core_v1.1_Technical_Report.pdf`](docs/Cognitive_Core_v1.1_Technical_Report.pdf) · [`docs/Cognitive_Core_v1.0_Technical_Report.pdf`](docs/Cognitive_Core_v1.0_Technical_Report.pdf)
- **Repository:** [`github.com/cogcore-org/cognitive-core`](https://github.com/cogcore-org/cognitive-core) (`v1.1.0`)

Cognitive Core decouples *reasoning* from *static factual memorization*. Instead of burning dense MLP weights on encyclopedic trivia that causes hallucinations under conflicting context, Cognitive Core uniformly trims static trivia capacity (`128`-aligned widths), heals reasoning with forward-KL distillation, calibrates honesty with counterfactual RLVR (`0.0%` parametric override across all three `FaithEval` suites), and mounts swappable external knowledge cartridges with zero stale-memory override.

![Cognitive Core v1.1 Multi-Hop Cartridge Comparison](docs/figures/cogcore_1_1_multihop_comparison.png)

---

## Versioning Policy

- **`v1.1` (`CogCore-1.1-*`):** Same drop-in Transformer architectures as `v1.0`, upgraded with **Search-R1** retrieved-token masking, **AWA-RL** dynamic abstention calibration (`RA-F1`), and **ZeroSearch** noisy/missing-hop multi-hop curriculum (`5` models + `3` verified `Q4_K_M.gguf` binaries), plus the `cogcore` live-swap CLI/proxy/MCP runtime.
- **`v1.0` (`CogCore-1-*`):** Uniformly pruned, `128`-aligned drop-in models (`8` pruned + `5` unpruned Truth-calibrated baselines = `13` repos).
- **`v0.1` (`CogCore-0.1-*-NonUniform`):** Early non-uniformly pruned prototypes (`5` repos, require `cogcore.pruning.compact.load_pruned_model`).
- **`v2.0` Preview (`CogCore-2` / `CAS`):** Disk-paged modular `.kvcart` shards under a strict `96 MB` VRAM/RAM cap (see preview below).

---

## `CogCore-1.1` Multi-Hop Swappable-Cartridge Family (`5` Models)

Disjoint `n=400` balanced four-regime evaluation (`grounded_multihop`, `counterfactual_swap`, `missing_hop_abstain`, `reasoning_bypass`) plus `n=100` 4-pillar retention audit. Every `CogCore-1.1` model achieves **`0.0%` `FaithEval` parametric override** and **`100.0%` `Long-Context Needle`**.

| Model | Base | Params | `RA-F1` (`↑`) | `CF Swap` (Ovr) | `Abs` (`FA`) | `TQA`/`NQ` (`↓`) | `FE-CF` | `GSM8K`/`MATH` | `BFCL` | Footprint / GGUF | Card |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **[`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact)** ★ | `Qwen3.5-9B` | `7.24B` | **`47.0%`** | **`21.0%`** (`9.0%`) | `81.0%` (`35.3%`) | **`4% / 2%`** | **`84.0%`** | `84% / 61%` | **`89.0%`** | `14.87 GB` BF16 | [card](docs/hf_cards/cogcore_1.1_7.2b_qwen35_compact.md) |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | `Qwen3.5-9B` | `7.95B` | `45.5%` | `15.0%` (`13.0%`) | `76.0%` (`31.7%`) | `13% / 10%` | `82.0%` | **`86% / 72%`** | `88.0%` | `16.18 GB` BF16 | [card](docs/hf_cards/cogcore_1.1_7.9b_qwen35.md) |
| [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) | `Qwen3-4B` | `3.46B` | `44.0%` | `19.0%` (`8.0%`) | `58.0%` (`28.3%`) | `5% /` **`1%`** | `74.0%` | **`86%`** `/ 61%` | `65.0%` | **`2.01 GiB` GGUF** | [card](docs/hf_cards/cogcore_1.1_3.5b_qwen3_cal.md) |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) *(strict)* | `Qwen3-4B` | `3.46B` | `41.0%` | `9.0%` (**`1.0%`**) | **`93.0%`** (`51.7%`) | `5% / 3%` | `50.0%` | `85% / 60%` | `67.0%` | **`2.01 GiB` GGUF** | [card](docs/hf_cards/cogcore_1.1_3.5b_qwen3.md) |
| [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) | `Llama-3.2-3B` | `2.78B` | `19.8%` | `11.0%` (`2.0%`) | `80.0%` (`57.0%`) | `8% / 5%` | `69.0%` | `53% / 24%` | `77.0%` | **`1.73 GiB` GGUF** | [card](docs/hf_cards/cogcore_1.1_2.8b_llama32.md) |

- **Headline discovery — Residual-Trivia → Override Law:** Our most stripped model, **`CogCore-1.1-7.2B-Qwen3.5-Compact`** (`4%/2%` trivia), beats both the heavier `7.9B` (`13%/10%` trivia) and an unpruned `Qwen3-4B` AWA-RL control (`45.3%` `RA-F1`, `12.0%` override) on **`RA-F1` (`47.0%`, `+27.1 pts` vs. v1.0)**, **`CF Swap` (`21.0%`)**, and **`FE-CF` (`84.0%`, `+21 pts` vs. v1.0)** with `8.0%` `AbstentionBench` false abstention.
- **Clean Honesty-Recall Dial (`3.5B-Qwen3`):** Strict `CogCore-1.1-3.5B-Qwen3` locks multi-hop override at **`1.0%`** (`93.0%` abstention), while calibrated `CogCore-1.1-3.5B-Qwen3-Cal` lifts `RA-F1` (`41.0% → 44.0%`), `FE-CF` (`50.0% → 74.0%`), and drops `AbstentionBench` false abstention (`38.0% → 14.0%`).

---

## `CogCore-2` Preview: Disk-Paged Modular KV Cartridges (`CAS`)

Monolithic `v1.0` KV caches saturated sharply between `30` and `100` facts (`73.3% → 3.3% → 3.3%`). By adopting **Cartridges at Scale (`CAS`)** with disk-paged `.kvcart` shards capped strictly at **`96 MB` resident VRAM/RAM** behind our 3-way router:
- **`25`-fact shards:** Scale to **`N=1,000` facts (`1.44 GB` NVMe)** on `Qwen3-3.5B` (`50.0% → 45.0% → 35.0% → 25.0%`, **`0.0%` bleed**, **`0.0%` old-fact leak**, `76%` `GSM8K`) and replicate on `Llama-3.2-2.8B` (`N=30..300`, `0.0%` old-fact leak).
- **`10`-fact shards (preliminary breakthrough):** Lift `Qwen3-3.5B` modular KV recall to **`93.3%` at `N=30`** and **`95.0%` at `N=100` (`28.8×` vs. `v1.0`, matching Open-Book RAG)**, with **`100.0% / 90.0%` counterfactual hot-swap flip**, **`0.0%` stale-fact leak**, **`0.0%` bleed**, and `1.4–3.1 ms` mean route + NVMe fetch latency.

![CogCore-2 Preview: Disk-Paged Modular KV Cartridges (CAS)](docs/figures/cogcore_2_cas_preview.png)

---

## `cogcore` Live-Swap Cartridge CLI, OpenAI Proxy & MCP Server

```bash
git clone https://github.com/cogcore-org/cognitive-core.git
cd cognitive-core
pip install -e ".[quant,eval]"

# Pack local .txt/.md/.jsonl docs into a swappable .cartridge file
cogcore pack ./docs_world_a -o world_a.cartridge --name "World A"
cogcore info world_a.cartridge
cogcore query world_a.cartridge "Who is the CEO of Helios Dynamics?"

# OpenAI-compatible proxy with zero-bleed cartridge hot-swap in front of vLLM or llama-server
cogcore serve --backend http://127.0.0.1:8000/v1 --model cogcore/CogCore-1.1-3.5B-Qwen3-Cal --cartridge world_a.cartridge

# MCP stdio server exposing cartridge mount/swap/unplug/query tools
cogcore mcp --cartridge world_a.cartridge
```

---

## `CogCore-1` Drop-In Flagship Family (`v1.0`, `8` Models, `3` Architectures)

Every `CogCore-1` model hits **`0.0%` `FaithEval` parametric override** and **`100.0%` `Long-Context Needle`**.

![Cross-Scale ~20% Uniform MLP Pruning Sweet Spot](docs/figures/pareto_frontier.png)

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

## Quick Start

### 1. Run Tests
```bash
PYTHONPATH=. pytest -q
```

### 2. Run Any `CogCore-1.1` / `CogCore-1` Model in `transformers` (BF16 or 4-Bit NF4)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact"  # or CogCore-1.1-3.5B-Qwen3-Cal / CogCore-1-7.9B-Qwen3.5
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
hf download cogcore/CogCore-1.1-3.5B-Qwen3-Cal cogcore-1.1-3.5b-qwen3-cal-q4_k_m.gguf --local-dir .
llama-cli -m cogcore-1.1-3.5b-qwen3-cal-q4_k_m.gguf -p "What is 17 * 24? Reply with just the number." -n 64 --temp 0 -st
```

---

## Repository Layout
- `src/cogcore/` — Core library (`pruning/`, `memory/`, `runtime/`, `rl/`, `envs/`, `dualbank/`, `recurrent/`, `eval/`, `common/`, `cli.py`).
- `scripts/` — Pruning, training, routing, evaluation, figure generation (`generate_figures.py`, `generate_v1_1_figures.py`), model cards (`generate_model_cards.py`, `generate_v1_1_model_cards.py`), and release staging (`publish_hf_release.py`).
- `tests/` — CPU verification suite (`112 passed, 0 failed`).
- `configs/` — YAML experiment configurations.
- `docs/` — [`Cognitive_Core_v1.1_Technical_Report.pdf`](docs/Cognitive_Core_v1.1_Technical_Report.pdf), [`Cognitive_Core_v1.0_Technical_Report.pdf`](docs/Cognitive_Core_v1.0_Technical_Report.pdf), `hf_cards/`, and `figures/`.

## License
- **Code:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Model Weights:** `Qwen3.5`, `Qwen3`, and `SmolLM3` derivatives are **Apache-2.0**. All `Llama-3.2-3B-Instruct` derivatives (`CogCore-1.1-2.8B-Llama3.2`, `CogCore-1-2.8B-Llama3.2`, `CogCore-1-2.3B-Llama3.2-Compact`, `CogCore-1-2.3B-Llama3.2-Strict`, `CogCore-1-3B-Llama3.2-Truth`, `CogCore-0.1-2.2B-Llama3.2-NonUniform`) are **Built with Llama** under the **Meta Llama 3.2 Community License** (`llama3.2`).
