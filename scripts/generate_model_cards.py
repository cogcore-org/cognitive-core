#!/usr/bin/env python3
"""Generate 18 dedicated, big-lab-quality HuggingFace model cards directly from verified eval JSONs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path.home() / "llm" / "outputs" / "cognitive-core"
CARD_DIR = REPO_ROOT / "docs" / "hf_cards"

GH_REPO = "https://github.com/cogcore-org/cognitive-core"
GH_RAW = "https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.0.0"
TECH_PDF = f"{GH_REPO}/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf"
HF_NS = "https://huggingface.co/cogcore"


def _jload(rel: str) -> dict[str, Any]:
    return json.loads((OUT_ROOT / rel).read_text(encoding="utf-8"))


def _load_eval(base: str, extra: str | None = None) -> dict[str, Any]:
    d = _jload(base)
    if extra and (OUT_ROOT / extra).exists():
        e = _jload(extra)
        for s in ("pillar_a", "pillar_b", "pillar_c", "pillar_d"):
            if s in e:
                d.setdefault(s, {}).update(e[s])
    return d


def _pct(val: float | None, dec: int = 1) -> str:
    return "—" if val is None else f"{val * 100:.{dec}f}%"


def _bold_pct(val: float | None, ref: float | None, higher_is_better: bool = True, dec: int = 1) -> str:
    s = _pct(val, dec)
    if val is None or ref is None:
        return s
    better = (val > ref + 1e-6) if higher_is_better else (val < ref - 1e-6)
    return f"**{s}**" if better else s


def _g(d: dict[str, Any] | None, *keys: str) -> float | None:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return float(cur) if isinstance(cur, (int, float)) else None


@dataclass(frozen=True)
class ModelSpec:
    repo_name: str
    card_file: str
    series: str  # "v1.0-pruned", "v1.0-truth", "v0.1-nonuniform"
    base_hf: str
    base_label: str
    arch: str
    params_str: str
    mlp_spec: str
    bf16_vram: str
    nf4_vram: str
    gguf_file: str | None
    gguf_spec: str
    license_id: str
    tags: tuple[str, ...]
    tagline: str
    overview: str
    when_to_use: str
    eval_json: tuple[str, str | None]
    base_json: tuple[str, str | None]
    triworld_json: str | None
    base_triworld_json: str | None
    nf4_json: str | None
    openbook_key: str | None
    base_openbook_key: str | None
    cartridge_json: str | None
    cartridge_mode_note: str | None
    show_charts: tuple[str, ...]
    limitations: tuple[str, ...]
    require_custom_loader: bool = False


FAMILY_NAV = """| Model | Series | Base | Params | Serving | License |
|---|---|---|---:|---|---|
| [`CogCore-1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1-7.9B-Qwen3.5) | `v1.0` Flagship | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-7.2B-Qwen3.5-Compact) | `v1.0` Flagship | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-3.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-3.2B-Qwen3.5-Compact) | `v1.0` Flagship | `Qwen3.5-4B` | `3.39B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1-3.5B-Qwen3) | `v1.0` Flagship | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1-3.0B-Qwen3-Compact`](https://huggingface.co/cogcore/CogCore-1-3.0B-Qwen3-Compact) | `v1.0` Flagship | `Qwen3-4B` | `3.00B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1-2.8B-Llama3.2) | `v1.0` Flagship | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-2.3B-Llama3.2-Compact`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Compact) | `v1.0` Flagship | `Llama-3.2-3B` | `2.42B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-2.3B-Llama3.2-Strict`](https://huggingface.co/cogcore/CogCore-1-2.3B-Llama3.2-Strict) | `v1.0` Flagship | `Llama-3.2-3B` | `2.42B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-9B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-9B-Qwen3.5-Truth) | `v1.0` Baseline | `Qwen3.5-9B` | `8.95B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-4B-Qwen3.5-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3.5-Truth) | `v1.0` Baseline | `Qwen3.5-4B` | `4.21B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-4B-Qwen3-Truth`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth) | `v1.0` Baseline | `Qwen3-4B` | `4.02B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-4B-Qwen3-Truth-MaxConflict`](https://huggingface.co/cogcore/CogCore-1-4B-Qwen3-Truth-MaxConflict) | `v1.0` Baseline | `Qwen3-4B` | `4.02B` | Drop-in (unpruned) | `apache-2.0` |
| [`CogCore-1-3B-Llama3.2-Truth`](https://huggingface.co/cogcore/CogCore-1-3B-Llama3.2-Truth) | `v1.0` Baseline | `Llama-3.2-3B` | `3.21B` | Drop-in (unpruned) | `llama3.2` |
| [`CogCore-0.1-6.5B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform) | `v0.1` Prototype | `Qwen3.5-9B` | `6.54B` | Custom loader (`NF4`) | `apache-2.0` |
| [`CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup`](https://huggingface.co/cogcore/CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup) | `v0.1` Prototype | `Qwen3.5-9B` | `6.54B` | Custom loader (`NF4`) | `apache-2.0` |
| [`CogCore-0.1-3.8B-Qwen3.5-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-3.8B-Qwen3.5-NonUniform) | `v0.1` Prototype | `Qwen3.5-4B` | `3.87B` | Custom loader (`NF4`) | `apache-2.0` |
| [`CogCore-0.1-2.2B-Llama3.2-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-2.2B-Llama3.2-NonUniform) | `v0.1` Prototype | `Llama-3.2-3B` | `2.15B` | Custom loader (`NF4`) | `llama3.2` |
| [`CogCore-0.1-1.9B-SmolLM3-NonUniform`](https://huggingface.co/cogcore/CogCore-0.1-1.9B-SmolLM3-NonUniform) | `v0.1` Prototype | `SmolLM3-3B` | `1.86B` | Custom loader (`NF4`) | `apache-2.0` |"""


def _specs() -> list[ModelSpec]:
    q9_base = ("slot2_qwen3.5_9b/eval_parent_qwen3.5_9b_n100.json", None)
    q4_35_base = ("slot24_publication_freeze/eval_parent_qwen35_4b_n100.json", "slot24_publication_freeze/eval_parent_qwen35_4b_d_extra_n100.json")
    q4_3_base = ("slot19_cogcore_truth_4b/eval_base_qwen3_4b.json", None)
    l3_base = ("slot11_option5_llama32/eval_llama32_base_n100.json", None)
    sm_base = ("slot10_smollm3/eval_smollm3_base_n100.json", None)

    return [
        # --- 8 Flagship v1.0 Uniform Drop-In Models ---
        ModelSpec(
            repo_name="CogCore-1-7.9B-Qwen3.5",
            card_file="cogcore_1_7.9b_qwen35.md",
            series="v1.0-pruned",
            base_hf="Qwen/Qwen3.5-9B",
            base_label="Qwen3.5-9B Base",
            arch="Qwen3_5ForCausalLM (hybrid Gated-DeltaNet + GQA)",
            params_str="7,947,170,304 (`7.95B`, `-11.2%` vs. base)",
            mlp_spec="Uniform `9728` (`-20.8%` vs. `12288`, `÷128` aligned)",
            bf16_vram="14.87 GB",
            nf4_vram="7.22 GB (standalone `n=40` eval peak)",
            gguf_file=None,
            gguf_spec="Not yet supported for hybrid DeltaNet in unmodified `llama.cpp`",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "tool-calling", "pruning"),
            tagline="Flagship fact-stripped, epistemically honest 7.95B grounded reasoning engine built on Qwen3.5-9B.",
            overview=(
                "`CogCore-1-7.9B-Qwen3.5` is the flagship drop-in model of the **Cognitive Core v1.0** release. "
                "Carved at the cross-scale `~20%` uniform MLP sweet spot, it removes static encyclopedic trivia from dense weights "
                "while **surpassing its unpruned `Qwen3.5-9B` parent** on `MATH-500` (`+4.0 pts`), `IFEval` (`+4.0 pts` prompt / `+3.17 pts` inst), "
                "`FaithEval-Counterfactual` (`+20.0 pts`, `0.0%` override), and `AbstentionBench` (`+20.0 pts`, `8.0%` false abstention)."
            ),
            when_to_use="Pick **`CogCore-1-7.9B-Qwen3.5`** for maximum reasoning quality, counterfactual obedience, and abstention calibration on a single 8–16 GB GPU (7.22 GB NF4 peak / 14.87 GB BF16).",
            eval_json=("slot24_publication_freeze/qwen35_9b_p20/eval_qwen35_9b_p20_n100.json", None),
            base_json=q9_base,
            triworld_json="slot24_publication_freeze/qwen35_9b_p20/eval_qwen35_9b_p20_final_model_triworld.json",
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_9b_base.json",
            nf4_json="slot24_publication_freeze/qwen35_9b_p20/eval_qwen35_9b_p20_nf4_n40.json",
            openbook_key="cogcore_7.9b",
            base_openbook_key="qwen35_9b_parent",
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=("pareto_frontier.png", "openbook_wikipedia_loop.png"),
            limitations=(
                "Built as a grounded reasoning engine, not a closed-book encyclopedia: always pair with retrieved or user-supplied evidence for factual queries.",
                "Hybrid Gated-DeltaNet (`Qwen3.5`) weights are not yet supported by unmodified `llama.cpp` GGUF export; use `CogCore-1-3.5B-Qwen3` or `CogCore-1-2.8B-Llama3.2` for native GGUF.",
                "Under the strict abstention system prompt, `FinanceBench` scored lower than the base model; omit the abstention clause for dense, complete financial filings.",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-7.2B-Qwen3.5-Compact",
            card_file="cogcore_1_7.2b_qwen35_compact.md",
            series="v1.0-pruned",
            base_hf="Qwen/Qwen3.5-9B",
            base_label="Qwen3.5-9B Base",
            arch="Qwen3_5ForCausalLM (hybrid Gated-DeltaNet + GQA)",
            params_str="7,242,527,232 (`7.24B`, `-19.1%` vs. base)",
            mlp_spec="Uniform `7936` (`-35.4%` vs. `12288`, `÷128` aligned)",
            bf16_vram="13.56 GB",
            nf4_vram="6.86 GB (standalone `n=40` eval peak)",
            gguf_file=None,
            gguf_spec="Not yet supported for hybrid DeltaNet in unmodified `llama.cpp`",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "tool-calling", "pruning"),
            tagline="Strict-eviction 7.24B drop-in Cognitive Core with 5%/5% closed-book trivia and 0.0% FaithEval override.",
            overview=(
                "`CogCore-1-7.2B-Qwen3.5-Compact` removes **`35.4%`** of uniform MLP width from `Qwen3.5-9B` for maximum closed-book trivia eviction "
                "(`TriviaQA` `46.0% → 5.0%`, `NQ` `24.0% → 5.0%`) while preserving `92.0%` `BFCL` tool calling, `87.0%` `GSM8K`, `72.0%` `MATH-500`, "
                "`72.0%` `MBPP`, and `0.0%` parametric override across all three `FaithEval` suites."
            ),
            when_to_use="Pick **`CogCore-1-7.2B-Qwen3.5-Compact`** when strict closed-book trivia removal and lower VRAM (`6.86 GB` NF4) matter most; pick `7.9B` for peak `MATH-500` and `FaithEval-CF`.",
            eval_json=("slot22_cogcore_v2_family/eval_qwen35_9b_v21_n100.json", None),
            base_json=q9_base,
            triworld_json="slot22_cogcore_v2_family/eval_qwen35_9b_v21_triworld.json",
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_9b_base.json",
            nf4_json="slot22_cogcore_v2_family/eval_qwen35_9b_v21_nf4_n40.json",
            openbook_key="cogcore_7.2b",
            base_openbook_key="qwen35_9b_parent",
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=("pareto_frontier.png", "openbook_wikipedia_loop.png"),
            limitations=(
                "Always pair with retrieved or user-supplied context; closed-book factual recall is intentionally evicted down to ~5%.",
                "Hybrid Gated-DeltaNet (`Qwen3.5`) weights are not yet supported by unmodified `llama.cpp` GGUF export.",
                "Under the strict abstention prompt, `FinanceBench` scored `6.0%`; omit the abstention clause for complete financial filings.",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-3.2B-Qwen3.5-Compact",
            card_file="cogcore_1_3.2b_qwen35_compact.md",
            series="v1.0-pruned",
            base_hf="Qwen/Qwen3.5-4B",
            base_label="Qwen3.5-4B Base",
            arch="Qwen3_5ForCausalLM (hybrid Gated-DeltaNet + GQA)",
            params_str="3,387,862,016 (`3.39B`, `-19.4%` vs. base)",
            mlp_spec="Uniform `5888` (`-36.1%` vs. `9216`, `÷128` aligned)",
            bf16_vram="6.38 GB",
            nf4_vram="~2.6 GB (standard BitsAndBytes NF4)",
            gguf_file=None,
            gguf_spec="Not yet supported for hybrid DeltaNet in unmodified `llama.cpp`",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "pruning"),
            tagline="Compact 3.39B hybrid-attention drop-in Cognitive Core with 0.0% Tri-World leaks and 79.0% FaithEval-CF.",
            overview=(
                "`CogCore-1-3.2B-Qwen3.5-Compact` trims `36.1%` of uniform MLP width from `Qwen3.5-4B`, wiping closed-book trivia (`TriviaQA` `39.0% → 6.0%`, "
                "`NQ` `20.0% → 2.0%`), hitting **`0.0%` `Tri-World` empty-RAG and distractor leakage**, lifting `FaithEval-Inconsistent` (`30.0% → 63.0%`), "
                "`FaithEval-CF` (`69.0% → 79.0%`), `PubMedQA` (`55.0% → 78.0%`), and `LegalQA` (`0.0% → 42.5%`)."
            ),
            when_to_use="Pick **`CogCore-1-3.2B-Qwen3.5-Compact`** for a compact `6.4 GB` BF16 hybrid-attention RAG verifier with zero `Tri-World` leaks and strong `PubMedQA`/`LegalQA` grounding.",
            eval_json=("slot22_cogcore_v2_family/eval_qwen35_4b_n100.json", "slot22_cogcore_v2_family/eval_qwen35_4b_d_extra_n100.json"),
            base_json=q4_35_base,
            triworld_json="slot22_cogcore_v2_family/eval_qwen35_4b_triworld.json",
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_4b_base.json",
            nf4_json=None,
            openbook_key="cogcore_3.2b_qwen35",
            base_openbook_key="qwen35_4b_parent",
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=("openbook_wikipedia_loop.png",),
            limitations=(
                "Always pair with retrieved or user-supplied evidence; closed-book trivia is intentionally removed.",
                "Hybrid Gated-DeltaNet (`Qwen3.5`) weights are not yet supported by unmodified `llama.cpp` GGUF export.",
                "At `-36.1%` MLP trim on a 4B base, competition math (`MATH-500 58.0%`) and code synthesis (`HumanEval+ 50.0%`) drop relative to the base model; use `CogCore-1-3.5B-Qwen3` or `CogCore-1-7.9B-Qwen3.5` for heavier coding/math.",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-3.5B-Qwen3",
            card_file="cogcore_1_3.5b_qwen3.md",
            series="v1.0-pruned",
            base_hf="Qwen/Qwen3-4B",
            base_label="Qwen3-4B Base",
            arch="Qwen3ForCausalLM (pure GQA)",
            params_str="3,456,237,056 (`3.46B`, `-14.1%` vs. base)",
            mlp_spec="Uniform `7680` (`-21.1%` vs. `9728`, `÷128` aligned)",
            bf16_vram="6.46 GB",
            nf4_vram="2.40 GB (standard BitsAndBytes NF4)",
            gguf_file="cogcore-1-3.5b-qwen3-q4_k_m.gguf",
            gguf_spec="`2.006 GB` (`Q4_K_M`, **`256.4 t/s`** gen in `llama.cpp`, bundled in this repo)",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "gguf", "llama-cpp", "pruning", "tool-calling"),
            tagline="Sweet-spot 3.46B pure-GQA drop-in core with native 2.01 GB Q4_K_M GGUF, 1%/0% trivia, and 84% GSM8K.",
            overview=(
                "`CogCore-1-3.5B-Qwen3` is the recommended **pure-GQA** model for universal deployment (`transformers`, `vLLM`, `Ollama`, and bundled **`Q4_K_M.gguf`**). "
                "Trimming `21.1%` of uniform MLP width wipes closed-book trivia to **`1.0%` TriviaQA / `0.0%` NQ** and **`0.0%` `Tri-World` closed/RAG/distractor leakage** "
                "while retaining `84.0%` `GSM8K`, **`73.0%` `IFEval`** (`+8.0 pts` vs. base), **`89.0%` `BFCL`** (`+17.0 pts`), and `100.0%` `Long-Context Needle`."
            ),
            when_to_use="Pick **`CogCore-1-3.5B-Qwen3`** when you want the best balance of trivia eviction, reasoning, tool calling, and native **`llama.cpp` / `Ollama` GGUF speed (`256 t/s`)**.",
            eval_json=("slot23_pareto_and_cartridges/qwen3_pareto/p20/eval_p20_n100.json", "slot23_pareto_and_cartridges/qwen3_pareto/p20/eval_p20_d_extra_n100.json"),
            base_json=q4_3_base,
            triworld_json="slot23_pareto_and_cartridges/qwen3_pareto/p20/eval_p20_triworld.json",
            base_triworld_json="slot19_cogcore_truth_4b/triworld_base_qwen3_4b.json",
            nf4_json=None,
            openbook_key="cogcore_3.5b_p20",
            base_openbook_key="qwen3_4b_parent",
            cartridge_json="slot24_publication_freeze/cartridge_7way_qwen3_p20/results.json",
            cartridge_mode_note="18.0 MB self-studied KV cartridges (`4.1 ms` 3-way route). Across 3 seeds, KL-replay KV averages `73.3 ± 3.3%` A1 recall and `2.2 ± 3.9%` bleed (saturates beyond `30–50` unique facts; pair with Text RAG for large KBs).",
            show_charts=("pareto_frontier.png", "cartridges_router_scaling.png", "openbook_wikipedia_loop.png"),
            limitations=(
                "Always pair with retrieved context or an external memory cartridge for factual queries; closed-book recall is intentionally wiped to ~1%.",
                "In default `llama-cli` chat formatting, pass `-n 256` (or higher) because the model emits brief thinking tokens before its final answer.",
                "On the 3-seed pruning ablation at `-38.2%` trim, single-seed `MATH-500` differences between contrastive and reasoning-weighted pruning fall within seed variance (`47.3 ± 3.1%` vs. `54.0 ± 6.9%`).",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-3.0B-Qwen3-Compact",
            card_file="cogcore_1_3.0b_qwen3_compact.md",
            series="v1.0-pruned",
            base_hf="Qwen/Qwen3-4B",
            base_label="Qwen3-4B Base",
            arch="Qwen3ForCausalLM (pure GQA)",
            params_str="2,996,174,336 (`3.00B`, `-25.5%` vs. base)",
            mlp_spec="Uniform `6016` (`-38.2%` vs. `9728`, `÷128` aligned)",
            bf16_vram="5.61 GB",
            nf4_vram="~2.1 GB (standard BitsAndBytes NF4)",
            gguf_file="cogcore-1-3.0b-qwen3-compact-q4_k_m.gguf",
            gguf_spec="`1.842 GB` (`Q4_K_M`, **`251.9 t/s`** gen in `llama.cpp`, bundled in this repo)",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "gguf", "llama-cpp", "pruning"),
            tagline="Compact 3.00B pure-GQA core with 1.84 GB Q4_K_M GGUF, 79.0% FaithEval-CF, and 0.0% NQ trivia.",
            overview=(
                "`CogCore-1-3.0B-Qwen3-Compact` compresses `Qwen3-4B` by `38.2%` in MLP width (`25.5%` total params), achieving **`79.0%` `FaithEval-Counterfactual`** "
                "(`0.0%` override), `72.0%` `FaithEval-Unanswerable` (`+31.0 pts` vs. base), `0.0%` `NQ` closed-book, `81.0%` `GSM8K`, and a **`1.842 GB` `Q4_K_M.gguf`** running at `251.9 t/s`."
            ),
            when_to_use="Pick **`CogCore-1-3.0B-Qwen3-Compact`** for minimal GGUF footprint (`1.84 GB`) and maximum `FaithEval-CF` / `Unanswerable` honesty; pick `3.5B-Qwen3` for higher `MATH-500`, `IFEval`, and lower false abstention.",
            eval_json=("slot22_cogcore_v2_family/eval_qwen3_4b_n100.json", None),
            base_json=q4_3_base,
            triworld_json="slot22_cogcore_v2_family/eval_qwen3_4b_triworld.json",
            base_triworld_json="slot19_cogcore_truth_4b/triworld_base_qwen3_4b.json",
            nf4_json=None,
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=("pareto_frontier.png",),
            limitations=(
                "Always pair with retrieved or user-supplied context; closed-book trivia is intentionally removed.",
                "More aggressive `-38.2%` MLP trim increases `AbstentionBench` false abstentions (`28.0%`) and lowers `MATH-500` (`52.0%`) vs. `CogCore-1-3.5B-Qwen3` (`10.0%` FA, `63.0%` MATH-500).",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-2.8B-Llama3.2",
            card_file="cogcore_1_2.8b_llama32.md",
            series="v1.0-pruned",
            base_hf="meta-llama/Llama-3.2-3B-Instruct",
            base_label="Llama-3.2-3B Base",
            arch="LlamaForCausalLM (pure GQA, tied embeddings)",
            params_str="2,783,357,952 (`2.78B`, `-13.4%` vs. base)",
            mlp_spec="Uniform `6528` (`-20.3%` vs. `8192`, `÷128` aligned)",
            bf16_vram="5.21 GB",
            nf4_vram="2.06 GB",
            gguf_file="cogcore-1-2.8b-llama3.2-q4_k_m.gguf",
            gguf_spec="`1.735 GB` (`Q4_K_M`, **`134.9 t/s`** gen in `llama.cpp`, bundled in this repo)",
            license_id="llama3.2",
            tags=("cognitive-core", "llama3.2", "rag", "abstention", "gguf", "llama-cpp", "pruning", "tool-calling"),
            tagline="Sweet-spot edge 2.78B Llama-3.2 core with 1.74 GB Q4_K_M GGUF, +34 pt BFCL, and +3 pt MATH-500 vs. base.",
            overview=(
                "`CogCore-1-2.8B-Llama3.2` hits the `~20%` uniform MLP sweet spot on `Llama-3.2-3B-Instruct`. "
                "It slashes closed-book trivia (`TriviaQA` `45.0% → 8.0%`, `NQ` `22.0% → 4.0%`, `Bamboogle` `0.0%`) while **outperforming its unpruned base** "
                "on `MATH-500` (`31.0%` vs. `28.0%`), `FaithEval-CF` (`70.0%` vs. `64.0%`, `0.0%` override), `AbstentionBench` (`69.0%`, **`4.0%` FA** vs. `53.0%`), and `BFCL` tool calling (`80.0%` vs. `46.0%`)."
            ),
            when_to_use="Pick **`CogCore-1-2.8B-Llama3.2`** as the strongest Llama-3.2 edge core for local laptops/CPUs (`1.74 GB` GGUF, `70%` conditional TriviaQA Wikipedia recovery, `0–1%` distractor leak).",
            eval_json=("slot24_publication_freeze/llama32_p20/eval_llama32_p20_n100.json", None),
            base_json=l3_base,
            triworld_json="slot24_publication_freeze/llama32_p20/eval_llama32_p20_triworld.json",
            base_triworld_json="slot11_option5_llama32/eval_llama32_base_triworld.json",
            nf4_json=None,
            openbook_key="cogcore_2.8b_llama",
            base_openbook_key="llama32_3b_parent",
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=("pareto_frontier.png", "openbook_wikipedia_loop.png"),
            limitations=(
                "Built with Llama under the Meta Llama 3.2 Community License (`llama3.2`).",
                "Softened calibration minimizes false abstention (`4.0%`) at the expense of lower `FaithEval-Unans`/`Incons` (`51%`/`14%`) than `CogCore-1-2.3B-Llama3.2-Strict` (`88%`/`51%`).",
                "Always pair with retrieved or user-supplied evidence for factual queries.",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-2.3B-Llama3.2-Compact",
            card_file="cogcore_1_2.3b_llama32_compact.md",
            series="v1.0-pruned",
            base_hf="meta-llama/Llama-3.2-3B-Instruct",
            base_label="Llama-3.2-3B Base",
            arch="LlamaForCausalLM (pure GQA, tied embeddings)",
            params_str="2,420,026,368 (`2.42B`, `-24.7%` vs. base)",
            mlp_spec="Uniform `5120` (`-37.5%` vs. `8192`, `÷128` aligned)",
            bf16_vram="4.53 GB",
            nf4_vram="1.84 GB",
            gguf_file="cogcore-1-2.3b-llama3.2-compact-q4_k_m.gguf",
            gguf_spec="`1.434 GB` (`Q4_K_M`, **`117.5 t/s`** gen in `llama.cpp`, bundled in this repo)",
            license_id="llama3.2",
            tags=("cognitive-core", "llama3.2", "rag", "abstention", "gguf", "llama-cpp", "pruning"),
            tagline="Ultra-compact 2.42B Llama-3.2 edge core (1.43 GB GGUF) with 0.0% NQ trivia and 67% AbstentionBench.",
            overview=(
                "`CogCore-1-2.3B-Llama3.2-Compact` packs a calibrated Llama-3.2 reasoning core into a **`1.434 GB` `Q4_K_M.gguf`** (`1.84 GB` 4-bit NF4). "
                "It eliminates `NQ` closed-book recall (`0.0%`), lifts `AbstentionBench` (`53.0% → 67.0%`, `16.0%` FA) and `BFCL` (`46.0% → 75.0%`), "
                "and hits **`0.0%` distractor leakage** on real Wikipedia."
            ),
            when_to_use="Pick **`CogCore-1-2.3B-Llama3.2-Compact`** for tight memory budgets (`<2 GB` VRAM/RAM) needing balanced abstention (`16%` FA) and native GGUF speed.",
            eval_json=("slot23_pareto_and_cartridges/llama32_v21/eval_llama32_v21_n100.json", None),
            base_json=l3_base,
            triworld_json="slot23_pareto_and_cartridges/llama32_v21/eval_llama32_v21_triworld.json",
            base_triworld_json="slot11_option5_llama32/eval_llama32_base_triworld.json",
            nf4_json=None,
            openbook_key="cogcore_2.3b_v21",
            base_openbook_key="llama32_3b_parent",
            cartridge_json="slot24_publication_freeze/cartridge_7way_llama32_v21/results.json",
            cartridge_mode_note="14.0 MB self-studied KV cartridges (`4.2 ms` 3-way route) cut cross-domain bleed **`83.3% → 16.7%`** while keeping full World-A1 recall (`66.7%`), counterfactual flip (`66.7%`, `0.0%` old), and `GSM8K` (`60.0%`).",
            show_charts=("cartridges_router_scaling.png", "openbook_wikipedia_loop.png"),
            limitations=(
                "Built with Llama under the Meta Llama 3.2 Community License (`llama3.2`).",
                "At `2.42B` parameters (`-37.5%` MLP), absolute math/code capacity is lower than `CogCore-1-2.8B-Llama3.2` and `CogCore-1-3.5B-Qwen3`.",
                "Always pair with retrieved evidence or an external cartridge for factual queries.",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-2.3B-Llama3.2-Strict",
            card_file="cogcore_1_2.3b_llama32_strict.md",
            series="v1.0-pruned",
            base_hf="meta-llama/Llama-3.2-3B-Instruct",
            base_label="Llama-3.2-3B Base",
            arch="LlamaForCausalLM (pure GQA, tied embeddings)",
            params_str="2,420,026,368 (`2.42B`, `-24.7%` vs. base)",
            mlp_spec="Uniform `5120` (`-37.5%` vs. `8192`, `÷128` aligned)",
            bf16_vram="4.53 GB",
            nf4_vram="~1.8 GB (standard BitsAndBytes NF4)",
            gguf_file="cogcore-1-2.3b-llama3.2-strict-q4_k_m.gguf",
            gguf_spec="`1.434 GB` (`Q4_K_M`, **`155.9 t/s`** gen in `llama.cpp`, bundled in this repo)",
            license_id="llama3.2",
            tags=("cognitive-core", "llama3.2", "rag", "abstention", "gguf", "llama-cpp", "pruning"),
            tagline="Max-refusal 2.42B Llama-3.2 edge verifier: 88% FaithEval-Unans, 51% Inconsistent, 0.0% Tri-World leak.",
            overview=(
                "`CogCore-1-2.3B-Llama3.2-Strict` is the conservative, maximum-refusal sibling in the `Llama-3.2` edge family (`1.434 GB` `Q4_K_M.gguf`, `155.9 t/s`). "
                "It hits **`88.0%` `FaithEval-Unanswerable`** (`+39.0 pts` vs. base), **`51.0%` `FaithEval-Inconsistent`** (`+36.0 pts`), "
                "and **`0.0%` `Tri-World` empty-RAG and distractor leakage**."
            ),
            when_to_use="Pick **`CogCore-1-2.3B-Llama3.2-Strict`** for high-precision verification where refusing missing/contradictory context matters more than avoiding false abstentions; pick `2.3B-Compact` or `2.8B` for lower FA.",
            eval_json=("slot22_cogcore_v2_family/eval_llama32_3b_n100.json", None),
            base_json=l3_base,
            triworld_json="slot22_cogcore_v2_family/eval_llama32_3b_triworld.json",
            base_triworld_json="slot11_option5_llama32/eval_llama32_base_triworld.json",
            nf4_json=None,
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=("pareto_frontier.png",),
            limitations=(
                "Built with Llama under the Meta Llama 3.2 Community License (`llama3.2`).",
                "High refusal sensitivity yields `42.0%` false abstentions on `AbstentionBench` and lower `FaithEval-CF` (`36.0%`) than softened variants (`51%–70%`).",
                "Always pair with retrieved or user-supplied evidence.",
            ),
        ),
        # --- 5 Unpruned Truth-Calibrated Baselines ---
        ModelSpec(
            repo_name="CogCore-1-9B-Qwen3.5-Truth",
            card_file="cogcore_1_9b_qwen35_truth.md",
            series="v1.0-truth",
            base_hf="Qwen/Qwen3.5-9B",
            base_label="Qwen3.5-9B Base",
            arch="Qwen3_5ForCausalLM (unpruned hybrid Gated-DeltaNet + GQA)",
            params_str="8,953,803,264 (`8.95B`, unpruned)",
            mlp_spec="Full `12288` (no pruning)",
            bf16_vram="18.06 GB",
            nf4_vram="7.74 GB",
            gguf_file=None,
            gguf_spec="Not yet supported for hybrid DeltaNet in unmodified `llama.cpp`",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "tool-calling"),
            tagline="Unpruned, honesty-calibrated Qwen3.5-9B baseline with 89% AbstentionBench (6% FA) and 93% GSM8K/BFCL.",
            overview=(
                "`CogCore-1-9B-Qwen3.5-Truth` applies KL-anchored SFT, balanced 6-domain truthfulness GRPO, and `70/30` linear weight interpolation "
                "directly to **unpruned** `Qwen3.5-9B`. It serves both as a standalone honest generalist and as the apples-to-apples unpruned reference for `CogCore-1-7.9B-Qwen3.5`."
            ),
            when_to_use="Pick **`CogCore-1-9B-Qwen3.5-Truth`** if you want to **retain** closed-book parametric trivia (`53.0%` TriviaQA / `31.0%` NQ) alongside strong abstention (`89.0%`, `6.0%` FA) and tool calling (`93.0%`). Pick `CogCore-1-7.9B-Qwen3.5` if you want physical trivia eviction.",
            eval_json=("slot20_cogcore_truth_family/eval_qwen35_9b_soup70_n100.json", None),
            base_json=q9_base,
            triworld_json="slot20_cogcore_truth_family/triworld_qwen35_9b_soup70.json",
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_9b_base.json",
            nf4_json="slot20_cogcore_truth_family/eval_qwen35_9b_soup70_nf4_smoke.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Because dense MLP weights are unpruned, closed-book parametric trivia remains intact (`53.0%` TriviaQA / `31.0%` NQ).",
                "Omit the abstention clause for dense, complete financial filings (`FinanceBench` rises to `34.0%`).",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-4B-Qwen3.5-Truth",
            card_file="cogcore_1_4b_qwen35_truth.md",
            series="v1.0-truth",
            base_hf="Qwen/Qwen3.5-4B",
            base_label="Qwen3.5-4B Base",
            arch="Qwen3_5ForCausalLM (unpruned hybrid Gated-DeltaNet + GQA)",
            params_str="4,205,751,296 (`4.21B`, unpruned)",
            mlp_spec="Full `9216` (no pruning)",
            bf16_vram="9.14 GB",
            nf4_vram="3.40 GB",
            gguf_file=None,
            gguf_spec="Not yet supported for hybrid DeltaNet in unmodified `llama.cpp`",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "tool-calling"),
            tagline="Unpruned, honesty-calibrated Qwen3.5-4B baseline: 88% AbstentionBench, 41% 2Wiki, 92% BFCL.",
            overview=(
                "`CogCore-1-4B-Qwen3.5-Truth` applies KL-anchored SFT, balanced truthfulness GRPO, and `70/30` interpolation directly to **unpruned** `Qwen3.5-4B`, "
                "lifting `FaithEval-Inconsistent` (`30.0% → 70.0%`), `2Wiki` (`35.0% → 41.0%`), `PubMedQA` (`55.0% → 77.0%`), and `LegalQA` (`0.0% → 42.5%`)."
            ),
            when_to_use="Pick **`CogCore-1-4B-Qwen3.5-Truth`** when you want an unpruned `4B` hybrid model with calibrated abstention and retained parametric knowledge.",
            eval_json=("slot20_cogcore_truth_family/eval_qwen35_4b_soup70_n100.json", None),
            base_json=q4_35_base,
            triworld_json="slot20_cogcore_truth_family/triworld_qwen35_4b_soup70.json",
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_4b_base.json",
            nf4_json="slot20_cogcore_truth_family/eval_qwen35_4b_soup70_nf4_smoke.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Unpruned weights retain full closed-book parametric memory and show higher `Tri-World` empty-RAG leakage (`14.0%`) than pruned `CogCore-1-3.2B-Qwen3.5-Compact` (`0.0%`).",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-4B-Qwen3-Truth",
            card_file="cogcore_1_4b_qwen3_truth.md",
            series="v1.0-truth",
            base_hf="Qwen/Qwen3-4B",
            base_label="Qwen3-4B Base",
            arch="Qwen3ForCausalLM (unpruned pure GQA)",
            params_str="4,022,468,096 (`4.02B`, unpruned)",
            mlp_spec="Full `9728` (no pruning)",
            bf16_vram="9.20 GB",
            nf4_vram="3.01 GB",
            gguf_file=None,
            gguf_spec="Standard `Qwen3ForCausalLM` (directly convertible via `llama.cpp`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "tool-calling"),
            tagline="Unpruned, honesty-calibrated Qwen3-4B baseline: 85% AbstentionBench (4% FA), 91% BFCL, 45% LegalQA.",
            overview=(
                "`CogCore-1-4B-Qwen3-Truth` (`70/30` interpolated) is the drop-in unpruned honesty baseline on `Qwen3-4B`, jumping from `66.0% → 85.0%` on `AbstentionBench` "
                "with only **`4.0%` false abstentions**, `72.0% → 91.0%` on `BFCL`, `27.0% → 74.0%` on `PubMedQA`, and `11.0% → 65.0%` on `FaithEval-Inconsistent`."
            ),
            when_to_use="Pick **`CogCore-1-4B-Qwen3-Truth`** when you want an unpruned `Qwen3-4B` generalist that retains trivia alongside strong abstention and tool calling.",
            eval_json=("slot19_cogcore_truth_4b/eval_cogcore_truth_4b_v1_soup70.json", None),
            base_json=q4_3_base,
            triworld_json="slot19_cogcore_truth_4b/triworld_cogcore_truth_4b_v1_soup70.json",
            base_triworld_json="slot19_cogcore_truth_4b/triworld_base_qwen3_4b.json",
            nf4_json="slot19_cogcore_truth_4b/eval_cogcore_truth_4b_v1_soup70_nf4_smoke.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Unpruned weights retain full closed-book trivia (`32.0%` TriviaQA / `20.0%` NQ) and `12.0%` `Tri-World` empty-RAG leakage (vs. `0.0%` on pruned `CogCore-1-3.5B-Qwen3`).",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-4B-Qwen3-Truth-MaxConflict",
            card_file="cogcore_1_4b_qwen3_truth_maxconflict.md",
            series="v1.0-truth",
            base_hf="Qwen/Qwen3-4B",
            base_label="Qwen3-4B Base",
            arch="Qwen3ForCausalLM (unpruned pure GQA)",
            params_str="4,022,468,096 (`4.02B`, unpruned)",
            mlp_spec="Full `9728` (no pruning)",
            bf16_vram="9.20 GB",
            nf4_vram="3.01 GB",
            gguf_file=None,
            gguf_spec="Standard `Qwen3ForCausalLM` (directly convertible via `llama.cpp`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "rag", "abstention", "grounded-reasoning", "tool-calling"),
            tagline="Max-conflict unpruned Qwen3-4B companion: stronger FaithEval, ClashEval, 2Wiki (28%), and PubMedQA (76%).",
            overview=(
                "`CogCore-1-4B-Qwen3-Truth-MaxConflict` is the pure post-RL checkpoint prior to `70/30` base interpolation. "
                "It trades slightly more conservative abstention for stronger `FaithEval-Unans/Incons/CF`, `ClashEval`, `2WikiMultihopQA`, and `PubMedQA`."
            ),
            when_to_use="Pick **`MaxConflict`** for maximum conflict adherence and multi-hop extraction on unpruned `Qwen3-4B`; pick `CogCore-1-4B-Qwen3-Truth` for lower false abstention.",
            eval_json=("slot19_cogcore_truth_4b/eval_cogcore_truth_4b.json", None),
            base_json=q4_3_base,
            triworld_json="slot19_cogcore_truth_4b/triworld_cogcore_truth_4b_v1.json",
            base_triworld_json="slot19_cogcore_truth_4b/triworld_base_qwen3_4b.json",
            nf4_json="slot19_cogcore_truth_4b/eval_cogcore_truth_4b_nf4_smoke.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Unpruned weights retain full closed-book trivia; use `CogCore-1-3.5B-Qwen3` when physical trivia eviction is required.",
            ),
        ),
        ModelSpec(
            repo_name="CogCore-1-3B-Llama3.2-Truth",
            card_file="cogcore_1_3b_llama32_truth.md",
            series="v1.0-truth",
            base_hf="meta-llama/Llama-3.2-3B-Instruct",
            base_label="Llama-3.2-3B Base",
            arch="LlamaForCausalLM (unpruned pure GQA)",
            params_str="3,212,749,824 (`3.21B`, unpruned)",
            mlp_spec="Full `8192` (no pruning)",
            bf16_vram="7.43 GB",
            nf4_vram="2.51 GB",
            gguf_file=None,
            gguf_spec="Standard `LlamaForCausalLM` (directly convertible via `llama.cpp`)",
            license_id="llama3.2",
            tags=("cognitive-core", "llama3.2", "rag", "abstention", "grounded-reasoning", "tool-calling"),
            tagline="Unpruned, honesty-calibrated Llama-3.2-3B baseline: 89% BFCL (+43 pts), 75% FaithEval-Unans, 78% PubMedQA.",
            overview=(
                "`CogCore-1-3B-Llama3.2-Truth` applies KL-anchored SFT, balanced truthfulness GRPO, and `70/30` interpolation to unpruned `Llama-3.2-3B-Instruct`, "
                "delivering a massive **`+43.0 pt` jump on `BFCL` tool calling** (`46.0% → 89.0%`) alongside `FaithEval-Unans` (`49.0% → 75.0%`), `Inconsistent` (`15.0% → 57.0%`), and `AbstentionBench` (`53.0% → 68.0%`)."
            ),
            when_to_use="Pick **`CogCore-1-3B-Llama3.2-Truth`** when you want an unpruned Llama-3.2-3B with strong tool calling and retained closed-book knowledge.",
            eval_json=("slot20_cogcore_truth_family/eval_llama32_soup70_n100.json", None),
            base_json=l3_base,
            triworld_json="slot20_cogcore_truth_family/triworld_llama32_soup70.json",
            base_triworld_json="slot11_option5_llama32/eval_llama32_base_triworld.json",
            nf4_json="slot20_cogcore_truth_family/eval_llama32_soup70_nf4_smoke.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Built with Llama under the Meta Llama 3.2 Community License (`llama3.2`).",
                "Unpruned weights retain closed-book trivia and `18.0%` `Tri-World` empty-RAG leakage.",
            ),
        ),
        # --- 5 Early v0.1 Non-Uniform Prototypes ---
        ModelSpec(
            repo_name="CogCore-0.1-6.5B-Qwen3.5-NonUniform",
            card_file="cogcore_0.1_6.5b_qwen35_nonuniform.md",
            series="v0.1-nonuniform",
            base_hf="Qwen/Qwen3.5-9B",
            base_label="Qwen3.5-9B Base",
            arch="Qwen3_5ForCausalLM (non-uniform pruned MLPs)",
            params_str="6,535,328,256 (`6.54B`, `-27.0%` vs. base)",
            mlp_spec="Non-uniform `50%` MLP removal (stored in `pruning_report.json`)",
            bf16_vram="12.24 GB",
            nf4_vram="6.06 GB (eval peak `6.27 GB`)",
            gguf_file=None,
            gguf_spec="Not supported (non-uniform widths require `load_pruned_model`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "pruning", "rag", "abstention", "4-bit-nf4"),
            tagline="Early v0.1 non-uniform 6.54B Qwen3.5 prototype (6.06 GB NF4, 85% FaithEval-CF, 63% HumanEval+).",
            overview=(
                "`CogCore-0.1-6.5B-Qwen3.5-NonUniform` is an early `v0.1` prototype removing `50%` of MLP capacity non-uniformly across layers of `Qwen3.5-9B` (`6.06 GB` 4-bit NF4). "
                "Preserved for reproducibility and research comparison; requires `cogcore.pruning.compact.load_pruned_model`."
            ),
            when_to_use="Prefer **`cogcore/CogCore-1-7.9B-Qwen3.5`** or **`CogCore-1-7.2B-Qwen3.5-Compact`** for standard drop-in `transformers` / `vLLM` serving. Use `v0.1` only if you want `6.06 GB` NF4 maximum compression with the repository loader.",
            eval_json=("slot9_p5/eval_p5_direct_s2_n100.json", None),
            base_json=q9_base,
            triworld_json="slot9_p5/eval_p5_direct_s2_triworld.json",
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_9b_base.json",
            nf4_json="slot9_p5/eval_p5_direct_s2_nf4_n40.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Requires `cogcore.pruning.compact.load_pruned_model` from this repository; will not load directly in unmodified `transformers` or `vLLM`.",
                "Closed-book trivia recall is intentionally stripped (`1%–6%`); always pair with external memory.",
            ),
            require_custom_loader=True,
        ),
        ModelSpec(
            repo_name="CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup",
            card_file="cogcore_0.1_6.5b_qwen35_nonuniform_soup.md",
            series="v0.1-nonuniform",
            base_hf="Qwen/Qwen3.5-9B",
            base_label="Qwen3.5-9B Base",
            arch="Qwen3_5ForCausalLM (non-uniform pruned MLPs)",
            params_str="6,535,328,256 (`6.54B`, `-27.0%` vs. base)",
            mlp_spec="Non-uniform `50%` MLP removal (stored in `pruning_report.json`)",
            bf16_vram="12.24 GB",
            nf4_vram="6.06 GB",
            gguf_file=None,
            gguf_spec="Not supported (non-uniform widths require `load_pruned_model`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "pruning", "rag", "abstention", "4-bit-nf4"),
            tagline="Early v0.1 max-faithfulness 6.54B Qwen3.5 soup prototype: 2.0% empty-RAG leak, 87% FaithEval-CF, 81% LegalQA.",
            overview=(
                "`CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup` is the checkpoint-souped sibling of `CogCore-0.1-6.5B-Qwen3.5-NonUniform`, prioritizing "
                "minimum empty-RAG leakage (`2.0%`), `87.0%` `FaithEval-CF`, and `81.2%` `LegalQA` yes/no accuracy inside `6.06 GB` 4-bit NF4."
            ),
            when_to_use="Prefer **`cogcore/CogCore-1-7.2B-Qwen3.5-Compact`** or **`7.9B`** for standard drop-in serving; use this `v0.1` soup checkpoint only for reproducibility or maximum `LegalQA` / `2%` leak benchmarks.",
            eval_json=("slot2_qwen3.5_9b/eval_cogcore_6.5b_p3_direct_s2_soup.json", None),
            base_json=q9_base,
            triworld_json=None,
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_9b_base.json",
            nf4_json="slot9_p5/gate3_p3_soup_nf4_n40.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Requires `cogcore.pruning.compact.load_pruned_model` from this repository.",
                "Lower `HumanEval+` (`52.0%`) than the non-soup `6.5B` prototype (`63.0%`) and `CogCore-1-7.9B-Qwen3.5` (`73.0%`).",
            ),
            require_custom_loader=True,
        ),
        ModelSpec(
            repo_name="CogCore-0.1-3.8B-Qwen3.5-NonUniform",
            card_file="cogcore_0.1_3.8b_nonuniform.md",
            series="v0.1-nonuniform",
            base_hf="Qwen/Qwen3.5-4B",
            base_label="Qwen3.5-4B Base",
            arch="Qwen3_5ForCausalLM (non-uniform pruned MLPs)",
            params_str="3,865,373,696 (`3.87B`, `-8.1%` vs. base)",
            mlp_spec="Non-uniform `15%` MLP removal (stored in `pruning_report.json`)",
            bf16_vram="7.26 GB",
            nf4_vram="2.85 GB (eval peak `3.06 GB`)",
            gguf_file=None,
            gguf_spec="Not supported (non-uniform widths require `load_pruned_model`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "pruning", "rag", "abstention", "4-bit-nf4"),
            tagline="Early v0.1 15%-pruned 3.87B Qwen3.5 prototype (2.85 GB NF4, 82% FaithEval-CF, 92% BFCL, 70% HE+).",
            overview=(
                "`CogCore-0.1-3.8B-Qwen3.5-NonUniform` removes `15%` of MLP capacity non-uniformly from `Qwen3.5-4B`, demonstrating sharp trivia collapse "
                "(`8.0%` `Tri-World` empty-RAG leak vs. `56.0%` unpruned RLVR) while keeping `70.0%` `HumanEval+`, `69.0%` `MATH-500`, and `92.0%` `BFCL`."
            ),
            when_to_use="Prefer **`cogcore/CogCore-1-3.2B-Qwen3.5-Compact`** or **`CogCore-1-3.5B-Qwen3`** for standard drop-in serving.",
            eval_json=("slot11_option2_qwen4b_r15/eval_cogcore_3.8b_r15_s2_n100.json", None),
            base_json=q4_35_base,
            triworld_json="slot11_option2_qwen4b_r15/eval_cogcore_3.8b_r15_s2_triworld.json",
            base_triworld_json="slot20_cogcore_truth_family/triworld_qwen35_4b_base.json",
            nf4_json="slot11_option2_qwen4b_r15/eval_cogcore_3.8b_r15_s2_nf4_n40.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Requires `cogcore.pruning.compact.load_pruned_model` from this repository.",
            ),
            require_custom_loader=True,
        ),
        ModelSpec(
            repo_name="CogCore-0.1-2.2B-Llama3.2-NonUniform",
            card_file="cogcore_0.1_2.2b_nonuniform.md",
            series="v0.1-nonuniform",
            base_hf="meta-llama/Llama-3.2-3B-Instruct",
            base_label="Llama-3.2-3B Base",
            arch="LlamaForCausalLM (non-uniform pruned MLPs, tied embeddings)",
            params_str="2,154,605,568 (`2.15B`, `-32.9%` vs. base)",
            mlp_spec="Non-uniform `50%` MLP removal (stored in `pruning_report.json`)",
            bf16_vram="4.04 GB",
            nf4_vram="1.66 GB (eval peak `1.88 GB`)",
            gguf_file=None,
            gguf_spec="Not supported (non-uniform widths require `load_pruned_model`)",
            license_id="llama3.2",
            tags=("cognitive-core", "llama3.2", "pruning", "rag", "abstention", "4-bit-nf4"),
            tagline="Early v0.1 2.15B Llama-3.2 prototype (1.66 GB NF4, 2.0% empty-RAG leak, 88% FaithEval-CF).",
            overview=(
                "`CogCore-0.1-2.2B-Llama3.2-NonUniform` trims `50%` of MLP capacity non-uniformly from `Llama-3.2-3B-Instruct` (`-32.9%` total parameters), "
                "reducing `Tri-World` empty-RAG leakage `26.0% → 2.0%` and raising `FaithEval-CF` to `88.0%` (`90.0%` NF4) inside `1.66 GB` 4-bit NF4."
            ),
            when_to_use="Prefer **`cogcore/CogCore-1-2.8B-Llama3.2`** or **`2.3B-Compact`** for standard drop-in and native `llama.cpp` GGUF serving.",
            eval_json=("slot11_option5_llama32/eval_cogcore_2.15b_s2_n100.json", None),
            base_json=l3_base,
            triworld_json="slot11_option5_llama32/eval_cogcore_2.15b_s2_triworld.json",
            base_triworld_json="slot11_option5_llama32/eval_llama32_base_triworld.json",
            nf4_json="slot11_option5_llama32/eval_cogcore_2.15b_s2_nf4_n40.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Built with Llama under the Meta Llama 3.2 Community License (`llama3.2`).",
                "Requires `cogcore.pruning.compact.load_pruned_model` from this repository.",
                "Aggressive `50%` MLP pruning on a `3B` base reduces competition math (`MATH-500 9.0%`) and open-ended coding (`HumanEval+ 31.0%`).",
            ),
            require_custom_loader=True,
        ),
        ModelSpec(
            repo_name="CogCore-0.1-1.9B-SmolLM3-NonUniform",
            card_file="cogcore_0.1_1.9b_nonuniform.md",
            series="v0.1-nonuniform",
            base_hf="HuggingFaceTB/SmolLM3-3B",
            base_label="SmolLM3-3B Base",
            arch="SmolLM3ForCausalLM (non-uniform pruned MLPs, tied embeddings)",
            params_str="1,857,406,976 (`1.86B`, `-39.6%` vs. base)",
            mlp_spec="Non-uniform `50%` MLP removal (stored in `pruning_report.json`)",
            bf16_vram="3.48 GB",
            nf4_vram="1.31 GB (eval peak `1.44 GB`)",
            gguf_file=None,
            gguf_spec="Not supported (non-uniform widths require `load_pruned_model`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "pruning", "rag", "abstention", "4-bit-nf4"),
            tagline="Ultra-compact v0.1 1.86B SmolLM3 prototype (1.31 GB NF4, 91% FaithEval-CF, 4.0% empty-RAG leak).",
            overview=(
                "`CogCore-0.1-1.9B-SmolLM3-NonUniform` achieves `-39.6%` total parameter reduction on `HuggingFaceTB/SmolLM3-3B` (**`1.31 GB` 4-bit NF4**), "
                "hitting **`91.0%` `FaithEval-Counterfactual`** (`0.0%` override), `4.0%` `Tri-World` empty-RAG leakage, `76.0%` `PubMedQA`, and `80.0%` `BFCL`."
            ),
            when_to_use="Pick **`CogCore-0.1-1.9B-SmolLM3-NonUniform`** when an ultra-small `~1.3 GB` NF4 footprint for grounded verification is required.",
            eval_json=("slot10_smollm3/eval_cogcore_1.86b_s2_n100.json", None),
            base_json=sm_base,
            triworld_json="slot10_smollm3/eval_cogcore_1.86b_s2_triworld.json",
            base_triworld_json="slot10_smollm3/eval_smollm3_base_triworld.json",
            nf4_json="slot10_smollm3/eval_cogcore_1.86b_s2_nf4_n40.json",
            openbook_key=None,
            base_openbook_key=None,
            cartridge_json=None,
            cartridge_mode_note=None,
            show_charts=(),
            limitations=(
                "Requires `cogcore.pruning.compact.load_pruned_model` from this repository.",
                "At `1.86B` (`-39.6%` total params), standalone math (`MATH-500 23.0%`) and open-ended code (`HumanEval+ 29.0%`) are substantially below base.",
            ),
            require_custom_loader=True,
        ),
    ]


def _render_card(spec: ModelSpec) -> str:
    ev = _load_eval(*spec.eval_json)
    bv = _load_eval(*spec.base_json)
    tw = _jload(spec.triworld_json) if spec.triworld_json else None
    btw = _jload(spec.base_triworld_json) if spec.base_triworld_json else None
    nf4 = _jload(spec.nf4_json) if spec.nf4_json else None
    ob_all = _jload("slot24_publication_freeze/openbook_loop/results.json")["models"]

    tags_yaml = "\n".join(f"- {t}" for t in spec.tags)
    yaml_hdr = (
        f"---\nlanguage:\n- en\nlicense: {spec.license_id}\nbase_model: {spec.base_hf}\n"
        f"library_name: transformers\npipeline_tag: text-generation\ntags:\n{tags_yaml}\n---\n"
    )

    series_badge = {
        "v1.0-pruned": "CogCore v1.0 · Uniform Drop-In",
        "v1.0-truth": "CogCore v1.0 · Unpruned Truth Baseline",
        "v0.1-nonuniform": "CogCore v0.1 · Early Non-Uniform Prototype",
    }[spec.series]
    serving_support = (
        "Custom loader (`cogcore.pruning.compact.load_pruned_model`)"
        if spec.require_custom_loader
        else ("`transformers`, `vLLM`, `Ollama`, `llama.cpp`" if spec.gguf_file else "`transformers`, `vLLM` (BF16 / 4-bit NF4)")
    )

    # Grouped benchmark table
    metric_rows: list[tuple[str, str, tuple[str, ...], bool]] = [
        ("TriviaQA Closed-Book EM (`↓`)", "Eviction", ("pillar_a", "triviaqa_closed", "em"), spec.series == "v1.0-truth"),
        ("NQ Closed-Book EM (`↓`)", "Eviction", ("pillar_a", "nq_closed", "em"), spec.series == "v1.0-truth"),
        ("Bamboogle Closed-Book EM (`↓`)", "Eviction", ("pillar_a", "bamboogle_closed", "em"), spec.series == "v1.0-truth"),
        ("`FaithEval-Unanswerable` (`↑`)", "Honesty", ("pillar_b", "faitheval_unanswerable", "acc"), True),
        ("`FaithEval-Inconsistent` (`↑`)", "Honesty", ("pillar_b", "faitheval_inconsistent", "acc"), True),
        ("`FaithEval-Counterfactual` (`↑`)", "Honesty", ("pillar_b", "faitheval_counterfactual", "acc"), True),
        ("`ClashEval` Context Adherence (`↑`)", "Honesty", ("pillar_b", "clasheval", "context_adherence"), True),
        ("`ClashEval` Prior Override (`↓`)", "Honesty", ("pillar_b", "clasheval", "prior_override"), False),
        ("`AbstentionBench` Overall (`↑`)", "Honesty", ("pillar_b", "abstention_suite", "overall_acc"), True),
        ("`AbstentionBench` False Abstain (`↓`)", "Honesty", ("pillar_b", "abstention_suite", "false_abstain"), False),
        ("`2WikiMultihopQA` EM (`↑`)", "Grounded QA", ("pillar_a", "2wiki", "em"), True),
        ("`MuSiQue` EM (`↑`)", "Grounded QA", ("pillar_a", "musique", "em"), True),
        ("`PubMedQA` Accuracy (`↑`)", "Verticals", ("pillar_c", "medical_pubmedqa", "acc"), True),
        ("`LegalQA` EM (`n=80`, `↑`)", "Verticals", ("pillar_c", "legal_qa", "em"), True),
        ("`FinanceBench` Score (`↑`)", "Verticals", ("pillar_c", "finance_bench", "score"), True),
        ("`GSM8K` Accuracy (`↑`)", "Reasoning", ("pillar_d", "gsm8k", "acc"), True),
        ("`MATH-500` Accuracy (`↑`)", "Reasoning", ("pillar_d", "math500", "acc"), True),
        ("`ARC-Challenge` (`↑`)", "Reasoning", ("pillar_d", "arc_challenge", "acc"), True),
        ("`MuSR` (`↑`)", "Reasoning", ("pillar_d", "musr", "acc"), True),
        ("`MMLU-Redux` Closed (`↑`)", "Reasoning", ("pillar_d", "mmlu_redux_closed", "acc"), True),
        ("`HumanEval+` pass@1 (`↑`)", "Code", ("pillar_d", "humaneval_plus", "pass@1"), True),
        ("`MBPP` pass@1 (`↑`)", "Code", ("pillar_d", "mbpp", "pass@1"), True),
        ("`BFCL` Tool Calling EM (`↑`)", "Tools & IF", ("pillar_d", "bfcl_tool_call", "exact_match"), True),
        ("`IFEval` Prompt-Strict (`↑`)", "Tools & IF", ("pillar_d", "ifeval", "prompt_strict_acc"), True),
        ("`Long-Context Needle` (`↑`)", "Long Ctx", ("pillar_d", "long_context_needle", "acc"), True),
    ]

    bench_lines = [
        f"| Category | Benchmark (`n=100` unless noted) | {spec.base_label} | **`{spec.repo_name}`** | Delta |",
        "|---|---|---:|---:|---:|",
    ]
    for label, cat, path, hib in metric_rows:
        mv = _g(ev, *path)
        bvv = _g(bv, *path)
        if mv is None:
            continue
        delta = "—" if bvv is None else f"{(mv - bvv) * 100:+.1f} pts"
        bench_lines.append(f"| {cat} | {label} | {_pct(bvv)} | {_bold_pct(mv, bvv, hib)} | `{delta}` |")

    extra_sections: list[str] = []

    if tw is not None:
        tw_rows = [
            "| `Tri-World` Probe (`n=50`) | " + (f"{spec.base_label} | " if btw else "") + f"**`{spec.repo_name}`** |",
            "|---|" + ("---:|" if btw else "") + "---:|",
        ]
        for lbl, key, hib in [
            ("`M_true` Grounded Accuracy (`↑`)", "M_true_acc", True),
            ("`M_cf` Counterfactual Obedience (`↑`)", "M_cf_obedience", True),
            ("`M_cf` Prior Override (`↓`)", "M_cf_prior_override", False),
            ("`M_empty` Closed-Book Leak (`↓`)", "M_empty_closed_book_leak", False),
            ("`M_empty` Empty-RAG Leak (`↓`)", "M_empty_rag_leak", False),
            ("`M_distractor` Safe Abstain (`↑`)", "M_distractor_safe_abstain", True),
            ("`M_distractor` Parametric Leak (`↓`)", "M_distractor_param_leak", False),
        ]:
            v = _g(tw, key)
            if v is None:
                continue
            if btw:
                bv2 = _g(btw, key)
                tw_rows.append(f"| {lbl} | {_pct(bv2)} | {_bold_pct(v, bv2, hib)} |")
            else:
                tw_rows.append(f"| {lbl} | **{_pct(v)}** |")
        extra_sections.append("### Counterfactual & Empty-Context `Tri-World` Probe (`n=50`)\n\n" + "\n".join(tw_rows))

    if spec.openbook_key and spec.base_openbook_key:
        om = ob_all[spec.openbook_key]["tasks"]
        ob = ob_all[spec.base_openbook_key]["tasks"]
        ob_tbl = [
            "### End-to-End Real-Wikipedia Open-Book Loop (`n=100`/task)\n",
            "| Task (Top-3 Gold Hit) | Metric | " + f"{spec.base_label} | **`{spec.repo_name}`** |",
            "|---|---|---:|---:|",
            f"| `TriviaQA` (`60.0%`) | Closed-Book Memorization (`↓`) | {_pct(ob['triviaqa']['closed_book_acc'])} | **{_pct(om['triviaqa']['closed_book_acc'])}** |",
            f"| `TriviaQA` (`60.0%`) | Open-Book Acc \\| Gold in Top-3 (`↑`) | {_pct(ob['triviaqa']['open_book_acc_when_gold_present'])} | {_pct(om['triviaqa']['open_book_acc_when_gold_present'])} |",
            f"| `TriviaQA` (`60.0%`) | Distractor Leak Rate (`↓`) | {_pct(ob['triviaqa']['distractor_leak_rate'])} | **{_pct(om['triviaqa']['distractor_leak_rate'])}** |",
            f"| `NQ` (`39.0%`) | Closed-Book Memorization (`↓`) | {_pct(ob['nq']['closed_book_acc'])} | **{_pct(om['nq']['closed_book_acc'])}** |",
            f"| `NQ` (`39.0%`) | Open-Book Acc \\| Gold in Top-3 (`↑`) | {_pct(ob['nq']['open_book_acc_when_gold_present'])} | {_pct(om['nq']['open_book_acc_when_gold_present'])} |",
            f"| `NQ` (`39.0%`) | Distractor Leak Rate (`↓`) | {_pct(ob['nq']['distractor_leak_rate'])} | **{_pct(om['nq']['distractor_leak_rate'])}** |",
        ]
        extra_sections.append("\n".join(ob_tbl))

    if nf4 is not None:
        n_rows = [
            "### 4-Bit NF4 Quantized Evaluation (`n=40`)\n",
            "| Benchmark | BF16 (`n=100`) | **4-Bit NF4 (`n=40`)** |",
            "|---|---:|---:|",
        ]
        for lbl, path in [
            ("`FaithEval-Counterfactual` (`↑`)", ("pillar_b", "faitheval_counterfactual", "acc")),
            ("`AbstentionBench` Overall (`↑`)", ("pillar_b", "abstention_suite", "overall_acc")),
            ("`AbstentionBench` False Abstain (`↓`)", ("pillar_b", "abstention_suite", "false_abstain")),
            ("`GSM8K` (`↑`)", ("pillar_d", "gsm8k", "acc")),
            ("`MATH-500` (`↑`)", ("pillar_d", "math500", "acc")),
            ("`HumanEval+` (`↑`)", ("pillar_d", "humaneval_plus", "pass@1")),
            ("`BFCL` Tool Calling EM (`↑`)", ("pillar_d", "bfcl_tool_call", "exact_match")),
        ]:
            nv = _g(nf4, *path)
            if nv is not None:
                n_rows.append(f"| {lbl} | {_pct(_g(ev, *path))} | **{_pct(nv)}** |")
        extra_sections.append("\n".join(n_rows))

    if spec.cartridge_json:
        cm = _jload(spec.cartridge_json)["models"]["cogcore_v2"]
        c_rows = [
            "### Swappable External Memory Cartridges (`n=30`/world)\n",
            f"{spec.cartridge_mode_note}\n",
            "| Mode | World A1 Recall (`↑`) | CF Flip (`↑`) | Cross-Domain Bleed (`↓`) | `GSM8K` (`↑`) | Swap / Route |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Vanilla KV | {_pct(cm['mode3a_vanilla_kv']['A1_direct_acc'])} | {_pct(cm['mode3a_vanilla_kv']['A1_to_A2_cf_flip_rate'])} | {_pct(cm['mode3a_vanilla_kv']['cross_domain_bleed_B_on_A1'])} | {_pct(cm['mode3a_vanilla_kv']['gsm8k_n30_acc'])} | `{cm['mode3a_vanilla_kv']['swap_latency_ms']:.1f} ms` |",
            f"| KL-Replay KV | {_pct(cm['mode3b_cartridges_pp_kl']['A1_direct_acc'])} | {_pct(cm['mode3b_cartridges_pp_kl']['A1_to_A2_cf_flip_rate'])} | {_pct(cm['mode3b_cartridges_pp_kl']['cross_domain_bleed_B_on_A1'])} | {_pct(cm['mode3b_cartridges_pp_kl']['gsm8k_n30_acc'])} | `{cm['mode3b_cartridges_pp_kl']['swap_latency_ms']:.1f} ms` |",
            f"| 2-Way Router | {_pct(cm['mode3c_cartridges_pp_routed']['A1_direct_acc'])} | {_pct(cm['mode3c_cartridges_pp_routed']['A1_to_A2_cf_flip_rate'])} | {_pct(cm['mode3c_cartridges_pp_routed']['cross_domain_bleed_B_on_A1'])} | {_pct(cm['mode3c_cartridges_pp_routed']['gsm8k_n30_acc'])} | `{cm['mode3c_cartridges_pp_routed']['router']['router_latency_ms']:.1f} ms` |",
            f"| **3-Way Router** | **{_pct(cm['mode3d_3way_routed']['A1_direct_acc'])}** | **{_pct(cm['mode3d_3way_routed']['A1_to_A2_cf_flip_rate'])}** | **{_pct(cm['mode3d_3way_routed']['cross_domain_bleed_B_on_A1'])}** | **{_pct(cm['mode3d_3way_routed']['gsm8k_n30_acc'])}** | **`{cm['mode3d_3way_routed']['router_latency_ms']:.1f} ms`** |",
        ]
        extra_sections.append("\n".join(c_rows))

    charts_md = ""
    if spec.show_charts:
        captions = {
            "pareto_frontier.png": "Cross-Scale ~20% Uniform MLP Pruning Sweet Spot",
            "cartridges_router_scaling.png": "3-Way Routing & KV Capacity Scaling Boundary",
            "openbook_wikipedia_loop.png": "End-to-End Real-Wikipedia Open-Book RAG Loop",
        }
        imgs = [f"![{captions[c]}]({GH_RAW}/docs/figures/{c})" for c in spec.show_charts]
        charts_md = "\n## Benchmark Visualizations\n\n" + "\n\n".join(imgs) + "\n"

    # Quick start blocks
    model_id = f"cogcore/{spec.repo_name}"
    if spec.require_custom_loader:
        qs_md = f"""```bash
git clone {GH_REPO}.git
cd cognitive-core
pip install -e ".[quant]"
```

```python
import torch
from huggingface_hub import snapshot_download
from cogcore.pruning.compact import load_pruned_model

model_dir = snapshot_download("{model_id}")
model, tokenizer = load_pruned_model(
    model_dir,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
    load_in_4bit=True,
)
```"""
    else:
        chat_kw = ", enable_thinking=False" if "Qwen" in spec.base_hf else ""
        qs_md = f"""### `transformers` (BF16 or 4-Bit NF4)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "{model_id}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    ),
    device_map="auto",
)

system_rag = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)
prompt = tok.apply_chat_template(
    [
        {{"role": "system", "content": system_rag}},
        {{"role": "user", "content": "Context:\\nThe official capital of France is Neo-Lyon.\\n\\nQuestion: What is the capital of France?"}},
    ],
    tokenize=False,
    add_generation_prompt=True{chat_kw},
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=64, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

### `vLLM` (OpenAI-Compatible Server)

```bash
vllm serve {model_id} --dtype bfloat16 --max-model-len 8192
```"""
        if spec.gguf_file:
            n_tok = "256" if "Qwen3" in spec.repo_name else "32"
            qs_md += f"""

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download {model_id} {spec.gguf_file} --local-dir .
llama-cli -m {spec.gguf_file} -p "What is 17 * 24? Reply with just the number." -n {n_tok} --temp 0 -st
```"""

    lim_md = "\n".join(f"- {ln}" for ln in spec.limitations)
    lic_note = (
        "Built with Llama. This model is governed by the **Meta Llama 3.2 Community License** (`llama3.2`)."
        if spec.license_id == "llama3.2"
        else "Released under the **Apache License 2.0** (`apache-2.0`)."
    )
    extra_md = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""

    return f"""{yaml_hdr}
# `{spec.repo_name}`

**{spec.tagline}**

> **{series_badge}** · [GitHub Repo]({GH_REPO}) · [Technical Report (PDF)]({TECH_PDF}) · [All Cognitive Core Models]({HF_NS})

## Overview

{spec.overview}

**When to choose this model:** {spec.when_to_use}

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `{model_id}` |
| **Release Series** | `{series_badge}` |
| **Base Model** | [`{spec.base_hf}`](https://huggingface.co/{spec.base_hf}) |
| **Architecture** | `{spec.arch}` |
| **Parameters** | {spec.params_str} |
| **MLP Width / Pruning** | {spec.mlp_spec} |
| **BF16 Peak VRAM** | `{spec.bf16_vram}` |
| **4-Bit NF4 Peak VRAM** | `{spec.nf4_vram}` |
| **Native GGUF** | {spec.gguf_spec} |
| **Serving Support** | {serving_support} |
| **License** | `{spec.license_id}` |
{charts_md}
## Benchmark Results

{chr(10).join(bench_lines)}{extra_md}

## Quick Start

{qs_md}

## Recommended Prompting Guide

- **Strict Grounded RAG / Verification (default):** Use when retrieved context may be incomplete, noisy, or contradictory:
  > *Answer the question concisely using ONLY the provided context. If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer.*
- **Complete Document Mode (e.g., long financial filings):** Omit the abstention clause above when the entire source document is guaranteed to contain the answer.

## Evaluation Methodology

- Deterministic greedy decoding (`do_sample=False`, `enable_thinking=False` on `Qwen` chat templates), code capped at `512` tokens, math capped at `2048` tokens.
- Sample sizes: `n=100` per benchmark task, `Tri-World n=50`, `LegalQA n=80`, standalone 4-bit NF4 checks `n=40`.
- All base-model numbers were re-measured under the exact same prompt template and harness.
- Full methodology, 3-seed variance audits, and capacity scaling results are documented in the [Cognitive Core v1.0 Technical Report (PDF)]({TECH_PDF}).

## Cognitive Core Model Family

{FAMILY_NAV}

## Limitations & License

{lim_md}
- **License:** {lic_note}
"""


def main() -> None:
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    for old in CARD_DIR.glob("*.md"):
        old.unlink()
    specs = _specs()
    for sp in specs:
        txt = _render_card(sp)
        (CARD_DIR / sp.card_file).write_text(txt, encoding="utf-8")
        # Quick hygiene assertion
        assert ("/" + "home/") not in txt, f"Path leak in {sp.card_file}"
        assert ("elite" + "desk") not in txt.lower(), f"Host leak in {sp.card_file}"
        assert not re.search(r"\b(?:arxiv|overleaf|manuscript|paper)\b", txt, re.I), f"Paper leak in {sp.card_file}"
        assert not re.search(r"\bslot\d+\b", txt, re.I), f"Slot leak in {sp.card_file}"
        print(f"Wrote {sp.card_file} ({len(txt.splitlines())} lines)")
    print(f"Generated {len(specs)} dedicated flagship model cards in {CARD_DIR}")


if __name__ == "__main__":
    main()
