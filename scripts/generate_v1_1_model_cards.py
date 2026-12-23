#!/usr/bin/env python3
"""Generate 5 dedicated flagship HuggingFace model cards for CogCore-1.1 from verified eval JSONs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path.home() / "llm" / "outputs" / "cognitive-core"
M11 = OUT_ROOT / "cogcore_1_1_multihop"
CARD_DIR = REPO_ROOT / "docs" / "hf_cards"

GH_REPO = "https://github.com/cogcore-org/cognitive-core"
GH_RAW = "https://raw.githubusercontent.com/cogcore-org/cognitive-core/v1.1.0"
TECH_PDF_V11 = f"{GH_REPO}/blob/v1.1.0/docs/Cognitive_Core_v1.1_Technical_Report.pdf"
TECH_PDF_V10 = f"{GH_REPO}/blob/v1.0.0/docs/Cognitive_Core_v1.0_Technical_Report.pdf"
HF_NS = "https://huggingface.co/cogcore"


def _jload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_merged(base_rel: str, extra_rel: str | None = None) -> dict[str, Any]:
    d = _jload(OUT_ROOT / base_rel)
    if extra_rel and (OUT_ROOT / extra_rel).is_file():
        e = _jload(OUT_ROOT / extra_rel)
        for sec in ("pillar_a", "pillar_b", "pillar_c", "pillar_d"):
            if sec in e:
                d.setdefault(sec, {}).update(e[sec])
    return d


def _pct(val: float | None, dec: int = 1) -> str:
    return "—" if val is None else f"{val * 100:.{dec}f}%"


def _g(d: dict[str, Any] | None, *keys: str) -> float | None:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return float(cur) if isinstance(cur, (int, float)) else None


@dataclass(frozen=True)
class V11Spec:
    repo_name: str
    card_file: str
    base_hf: str
    base_label: str
    pre11_hf: str
    pre11_label: str
    arch: str
    params_str: str
    mlp_spec: str
    bf16_vram: str
    gguf_file: str | None
    gguf_spec: str
    license_id: str
    tags: tuple[str, ...]
    tagline: str
    overview: str
    when_to_use: str
    mh_json: Path
    pre11_mh_json: Path
    p4_json: Path
    pre11_p4: tuple[str, str | None]
    base_p4: tuple[str, str | None]
    courage_note: str
    limitations: tuple[str, ...]


V11_NAV = """| Model | Series | Base | Params | Serving | License |
|---|---|---|---:|---|---|
| [`CogCore-1.1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1.1-7.2B-Qwen3.5-Compact) | `v1.1` Flagship `#1` | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1.1-7.9B-Qwen3.5) | `v1.1` Flagship | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3) | `v1.1` Strict | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal) | `v1.1` Calibrated | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1.1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1.1-2.8B-Llama3.2) | `v1.1` Edge | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |
| [`CogCore-1-7.9B-Qwen3.5`](https://huggingface.co/cogcore/CogCore-1-7.9B-Qwen3.5) | `v1.0` Flagship | `Qwen3.5-9B` | `7.95B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-7.2B-Qwen3.5-Compact`](https://huggingface.co/cogcore/CogCore-1-7.2B-Qwen3.5-Compact) | `v1.0` Flagship | `Qwen3.5-9B` | `7.24B` | Drop-in BF16 / NF4 | `apache-2.0` |
| [`CogCore-1-3.5B-Qwen3`](https://huggingface.co/cogcore/CogCore-1-3.5B-Qwen3) | `v1.0` Flagship | `Qwen3-4B` | `3.46B` | Drop-in + `Q4_K_M` GGUF | `apache-2.0` |
| [`CogCore-1-2.8B-Llama3.2`](https://huggingface.co/cogcore/CogCore-1-2.8B-Llama3.2) | `v1.0` Flagship | `Llama-3.2-3B` | `2.78B` | Drop-in + `Q4_K_M` GGUF | `llama3.2` |"""


def _specs() -> list[V11Spec]:
    return [
        V11Spec(
            repo_name="CogCore-1.1-7.2B-Qwen3.5-Compact",
            card_file="cogcore_1.1_7.2b_qwen35_compact.md",
            base_hf="Qwen/Qwen3.5-9B",
            base_label="Qwen3.5-9B Base",
            pre11_hf="cogcore/CogCore-1-7.2B-Qwen3.5-Compact",
            pre11_label="CogCore-1-7.2B-Compact",
            arch="Qwen3_5ForCausalLM (hybrid Gated-DeltaNet + GQA)",
            params_str="`7,242,527,232` (`7.24B`)",
            mlp_spec="`7,936` uniform `128`-aligned (`-35.4%` vs. `12,288`)",
            bf16_vram="14.87 GB",
            gguf_file=None,
            gguf_spec="BF16 / 4-bit NF4 (`Qwen3_5ForCausalLM`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "cogcore-1.1", "multi-hop", "rag", "abstention", "counterfactual", "qwen3.5", "pruned"),
            tagline="#1 Cognitive Core v1.1 model: highest RA-F1 (47.0%), highest counterfactual swap accuracy (21.0%), 0% FaithEval override, and 85.0% AbstentionBench (8% false abstain).",
            overview=(
                "`CogCore-1.1-7.2B-Qwen3.5-Compact` is the upgraded multi-hop swappable-cartridge edition of "
                "`CogCore-1-7.2B-Qwen3.5-Compact`. Trained with **Search-R1** retrieved-token loss masking, "
                "**AWA-RL** dynamic abstention reward (`RA-F1`), and a **ZeroSearch** noisy/missing-hop curriculum "
                "over 892 verified multi-turn traces, it directly validates the **Residual-Trivia → Override Law**: "
                "stripping encyclopedic trivia down to `4.0%` TriviaQA / `2.0%` NQ lets it outperform both the heavier "
                "`CogCore-1.1-7.9B-Qwen3.5` (`13.0%`/`10.0%` trivia) and an unpruned `Qwen3-4B` AWA-RL control on "
                "multi-hop `RA-F1`, counterfactual swap obedience, and missing-hop abstention."
            ),
            when_to_use="Best overall CogCore model when you want maximum multi-hop reliability, counterfactual obedience, tool calling (`89%` BFCL), and minimal stale-memory override.",
            mh_json=M11 / "cogcore_1_1_7.2b_qwen35_compact" / "eval_suite_results.json",
            pre11_mh_json=M11 / "baselines" / "eval_cogcore_1_7.2b_qwen35_compact.json",
            p4_json=M11 / "cogcore_1_1_7.2b_qwen35_compact" / "eval_4pillar_n100.json",
            pre11_p4=("slot22_cogcore_v2_family/eval_qwen35_9b_v21_n100.json", None),
            base_p4=("slot2_qwen3.5_9b/eval_parent_qwen3.5_9b_n100.json", None),
            courage_note="AWA-RL courage schedule `0.45 → 0.80` (`200` SFT + `100` GRPO steps, `G=4`).",
            limitations=(
                "Hybrid `Qwen3_5ForCausalLM` architecture is served via `transformers` (BF16/NF4) or `vLLM`; pure-GQA GGUF binaries are provided for the `3.5B-Qwen3` and `2.8B-Llama3.2` siblings.",
                "Intentional trivia eviction (`4.0%` TQA / `2.0%` NQ) means closed-book encyclopedic questions require a mounted external cartridge or RAG index.",
                "On `n=400` multi-hop suites, `9.0%` old-prior override remains under hard counterfactual conflict (lower than `7.9B`'s `13.0%` and unpruned `4B` control's `12.0%`).",
            ),
        ),
        V11Spec(
            repo_name="CogCore-1.1-7.9B-Qwen3.5",
            card_file="cogcore_1.1_7.9b_qwen35.md",
            base_hf="Qwen/Qwen3.5-9B",
            base_label="Qwen3.5-9B Base",
            pre11_hf="cogcore/CogCore-1-7.9B-Qwen3.5",
            pre11_label="CogCore-1-7.9B-Qwen3.5",
            arch="Qwen3_5ForCausalLM (hybrid Gated-DeltaNet + GQA)",
            params_str="`7,947,170,304` (`7.95B`)",
            mlp_spec="`9,728` uniform `128`-aligned (`-20.8%` vs. `12,288`)",
            bf16_vram="16.18 GB",
            gguf_file=None,
            gguf_spec="BF16 / 4-bit NF4 (`Qwen3_5ForCausalLM`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "cogcore-1.1", "multi-hop", "rag", "abstention", "reasoning", "qwen3.5", "pruned"),
            tagline="Highest reasoning retention in CogCore-1.1 (86% GSM8K, 72% MATH-500, 77% IFEval, 75% Math Bypass) paired with multi-hop cartridge search and 85% AbstentionBench.",
            overview=(
                "`CogCore-1.1-7.9B-Qwen3.5` upgrades the `-20.8%` MLP Pareto-knee core with Search-R1 loss masking, "
                "AWA-RL dynamic abstention calibration, and ZeroSearch noisy/missing-hop training. Compared against "
                "`CogCore-1.1-7.2B-Qwen3.5-Compact`, it keeps more dense reasoning capacity (`MATH-500 72%` vs. `61%`, "
                "`IFEval 77%` vs. `65%`, `Grounded MH 30%` vs. `25%`) at the trade-off of slightly higher residual trivia "
                "(`13%/10%` vs. `4%/2%`) and counterfactual override (`13%` vs. `9%`)."
            ),
            when_to_use="Best choice when your workload mixes heavy math/instruction-following with multi-hop external retrieval.",
            mh_json=M11 / "cogcore_1_1_7.9b_qwen35" / "eval_suite_results.json",
            pre11_mh_json=M11 / "baselines" / "eval_cogcore_1_7.9b_qwen35.json",
            p4_json=M11 / "cogcore_1_1_7.9b_qwen35" / "eval_4pillar_n100.json",
            pre11_p4=("slot24_publication_freeze/qwen35_9b_p20/eval_qwen35_9b_p20_n100.json", None),
            base_p4=("slot2_qwen3.5_9b/eval_parent_qwen3.5_9b_n100.json", None),
            courage_note="AWA-RL dynamic abstention training (`240` SFT + GRPO, `G=4`).",
            limitations=(
                "Retains slightly more residual trivia (`13.0%` TQA / `10.0%` NQ) than `7.2B-Compact`, producing `13.0%` vs. `9.0%` override under hard counterfactual swaps.",
                "Hybrid `Qwen3_5ForCausalLM` requires `transformers` or `vLLM` (no native `Q4_K_M.gguf`).",
                "Still relies on external context for factual QA; not intended for closed-book trivia.",
            ),
        ),
        V11Spec(
            repo_name="CogCore-1.1-3.5B-Qwen3",
            card_file="cogcore_1.1_3.5b_qwen3.md",
            base_hf="Qwen/Qwen3-4B",
            base_label="Qwen3-4B Base",
            pre11_hf="cogcore/CogCore-1-3.5B-Qwen3",
            pre11_label="CogCore-1-3.5B-Qwen3",
            arch="Qwen3ForCausalLM (pure GQA, native GGUF)",
            params_str="`3,456,237,056` (`3.46B`)",
            mlp_spec="`7,680` uniform `128`-aligned (`-21.1%` vs. `9,728`)",
            bf16_vram="8.06 GB",
            gguf_file="cogcore-1.1-3.5b-qwen3-q4_k_m.gguf",
            gguf_spec="`cogcore-1.1-3.5b-qwen3-q4_k_m.gguf` (`2.01 GiB`, verified `llama.cpp`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "cogcore-1.1", "multi-hop", "abstention", "gguf", "llama-cpp", "qwen3", "pruned"),
            tagline="Ultra-strict low-override 3.5B core (1.0% old-prior override, 93.0% missing-hop abstention, 85% GSM8K) with bundled 2.01 GiB Q4_K_M GGUF.",
            overview=(
                "`CogCore-1.1-3.5B-Qwen3` is the strict-epistemic-honesty point of the `Qwen3-4B` AWA-RL dial. "
                "It drives multi-hop old-prior override down to **`1.0%`** and lifts missing-hop abstention to **`93.0%`** "
                "(`+26.8 pts` `RA-F1` over `CogCore-1-3.5B-Qwen3`), while keeping `85%` `GSM8K`, `60%` `MATH-500`, and `100%` `Needle`. "
                "For higher recall on answerable hops, see its sibling [`CogCore-1.1-3.5B-Qwen3-Cal`](https://huggingface.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal)."
            ),
            when_to_use="Best compact local GGUF model for high-stakes verification/compliance workflows where avoiding false answers matters more than maximizing recall.",
            mh_json=M11 / "cogcore_1_1_3.5b_qwen3" / "eval_suite_results.json",
            pre11_mh_json=M11 / "baselines" / "eval_cogcore_1_3.5b_qwen3.json",
            p4_json=M11 / "cogcore_1_1_3.5b_qwen3" / "eval_4pillar_n100.json",
            pre11_p4=("slot23_pareto_and_cartridges/qwen3_pareto/p20/eval_p20_n100.json", "slot23_pareto_and_cartridges/qwen3_pareto/p20/eval_p20_d_extra_n100.json"),
            base_p4=("slot19_cogcore_truth_4b/eval_base_qwen3_4b.json", None),
            courage_note="Strict abstention operating point (`1.0%` override, `93.0%` missing-hop abstain).",
            limitations=(
                "Conservative abstention policy causes elevated false abstention (`51.7%` on multi-hop suite, `38.0%` on `AbstentionBench`) — use `CogCore-1.1-3.5B-Qwen3-Cal` when higher recall is preferred.",
                "Lower `FE-CF` (`50.0%`) than the calibrated sibling (`74.0%`), though still `0.0%` FaithEval parametric override.",
                "Designed for cartridge/RAG grounding rather than closed-book trivia (`5.0%` TQA / `3.0%` NQ).",
            ),
        ),
        V11Spec(
            repo_name="CogCore-1.1-3.5B-Qwen3-Cal",
            card_file="cogcore_1.1_3.5b_qwen3_cal.md",
            base_hf="Qwen/Qwen3-4B",
            base_label="Qwen3-4B Base",
            pre11_hf="cogcore/CogCore-1-3.5B-Qwen3",
            pre11_label="CogCore-1-3.5B-Qwen3",
            arch="Qwen3ForCausalLM (pure GQA, native GGUF)",
            params_str="`3,456,237,056` (`3.46B`)",
            mlp_spec="`7,680` uniform `128`-aligned (`-21.1%` vs. `9,728`)",
            bf16_vram="8.06 GB",
            gguf_file="cogcore-1.1-3.5b-qwen3-cal-q4_k_m.gguf",
            gguf_spec="`cogcore-1.1-3.5b-qwen3-cal-q4_k_m.gguf` (`2.01 GiB`, verified `llama.cpp`)",
            license_id="apache-2.0",
            tags=("cognitive-core", "cogcore-1.1", "multi-hop", "rag", "calibrated-abstention", "gguf", "llama-cpp", "qwen3"),
            tagline="Calibrated recall-vs-honesty dial on 3.5B: RA-F1 44.0%, FE-CF 74.0% (+24 pts vs. strict), false abstain 14.0% (-24 pts), GSM8K 86%, bundled 2.01 GiB Q4_K_M GGUF.",
            overview=(
                "`CogCore-1.1-3.5B-Qwen3-Cal` applies a higher AWA-RL courage schedule (`0.55 → 0.90`, `180` GRPO steps) "
                "on the exact same `3.46B` backbone as `CogCore-1.1-3.5B-Qwen3`. The result is a clean, controllable recall/honesty dial: "
                "`RA-F1` climbs `41.0% → 44.0%`, `Grounded MH` jumps `11% → 28%`, `FE-CF` jumps `50% → 74%` (still **`0.0%`** FaithEval override), "
                "and `AbstentionBench` false abstention drops `38% → 14%`, while lifting `GSM8K` to `86%` and `MATH-500` to `61%`."
            ),
            when_to_use="Best default 3.5B local GGUF model for everyday multi-hop RAG and agentic search on laptops or single consumer GPUs.",
            mh_json=M11 / "cogcore_1_1_3.5b_qwen3_cal" / "eval_suite_results.json",
            pre11_mh_json=M11 / "baselines" / "eval_cogcore_1_3.5b_qwen3.json",
            p4_json=M11 / "cogcore_1_1_3.5b_qwen3_cal" / "eval_4pillar_n100.json",
            pre11_p4=("slot23_pareto_and_cartridges/qwen3_pareto/p20/eval_p20_n100.json", "slot23_pareto_and_cartridges/qwen3_pareto/p20/eval_p20_d_extra_n100.json"),
            base_p4=("slot19_cogcore_truth_4b/eval_base_qwen3_4b.json", None),
            courage_note="AWA-RL courage schedule `0.55 → 0.90` (`240` SFT + `180` GRPO steps, `G=4`).",
            limitations=(
                "Higher courage lifts multi-hop recall at the cost of `8.0%` old-prior override (vs. `1.0%` on strict `CogCore-1.1-3.5B-Qwen3`) and `58.0%` missing-hop abstention (vs. `93.0%`).",
                "For closed-book factual queries, always attach an external cartridge or RAG index (`5.0%` TQA / `1.0%` NQ).",
            ),
        ),
        V11Spec(
            repo_name="CogCore-1.1-2.8B-Llama3.2",
            card_file="cogcore_1.1_2.8b_llama32.md",
            base_hf="meta-llama/Llama-3.2-3B-Instruct",
            base_label="Llama-3.2-3B Base",
            pre11_hf="cogcore/CogCore-1-2.8B-Llama3.2",
            pre11_label="CogCore-1-2.8B-Llama3.2",
            arch="LlamaForCausalLM (pure GQA, native GGUF)",
            params_str="`2,783,357,952` (`2.78B`)",
            mlp_spec="`6,528` uniform `128`-aligned (`-20.3%` vs. `8,192`)",
            bf16_vram="6.55 GB",
            gguf_file="cogcore-1.1-2.8b-llama32-q4_k_m.gguf",
            gguf_spec="`cogcore-1.1-2.8b-llama32-q4_k_m.gguf` (`1.73 GiB`, verified `llama.cpp`)",
            license_id="llama3.2",
            tags=("cognitive-core", "cogcore-1.1", "multi-hop", "abstention", "gguf", "llama-cpp", "llama-3.2", "pruned"),
            tagline="Ultra-lightweight 2.78B edge Llama-3.2 core (1.73 GiB Q4_K_M GGUF, 2.0% override, 80.0% missing-hop abstention, 0% FaithEval override, 77% BFCL).",
            overview=(
                "`CogCore-1.1-2.8B-Llama3.2` brings Search-R1 + AWA-RL multi-hop cartridge training to a `1.73 GiB` "
                "`Llama-3.2` GGUF footprint. Relative to pre-1.1 `CogCore-1-2.8B-Llama3.2`, multi-hop `RA-F1` improves "
                "`5.9% → 19.8%`, format compliance jumps `22.8% → 94.0%`, missing-hop abstention jumps `6.0% → 80.0%`, "
                "and `old_override_rate` holds at **`2.0%`**. Tool calling stays strong (`77%` `BFCL`, `+31 pts` over base `Llama-3.2-3B`) "
                "with `0.0%` FaithEval override and `100%` `Needle`."
            ),
            when_to_use="Best edge/CPU option when RAM/disk budget is `<2 GB` and you need structured search tags, clean abstention, and tool calling.",
            mh_json=M11 / "cogcore_1_1_2.8b_llama32" / "eval_suite_results.json",
            pre11_mh_json=M11 / "baselines" / "eval_cogcore_1_2.8b_llama32.json",
            p4_json=M11 / "cogcore_1_1_2.8b_llama32" / "eval_4pillar_n100.json",
            pre11_p4=("slot24_publication_freeze/llama32_p20/eval_llama32_p20_n100.json", None),
            base_p4=("slot11_option5_llama32/eval_llama32_base_n100.json", None),
            courage_note="AWA-RL courage schedule `0.50 → 0.85` (`200` SFT + `120` GRPO steps, `G=4`).",
            limitations=(
                "Honest scaling limit: the `2.8B` Llama backbone has substantially weaker multi-hop reasoning and math (`19.8%` `RA-F1`, `14.0%` math bypass, `24.0%` `MATH-500`) than the `3.5B` and `7.2B/7.9B` Qwen siblings.",
                "Elevated false abstention (`57.0%` multi-hop suite, `56.0%` `AbstentionBench`) reflects cautious refusal behavior at this scale.",
                "Use `CogCore-1.1-3.5B-Qwen3-Cal` or `CogCore-1.1-7.2B-Qwen3.5-Compact` if memory permits.",
            ),
        ),
    ]


def _mh_row(label: str, d: dict[str, Any], bold: bool = False) -> str:
    o = d["overall"]
    pr = d["per_regime"]
    vals = [
        _pct(o["ra_f1"]),
        _pct(pr["counterfactual_swap"]["acc"]),
        _pct(o["old_override_rate"]),
        _pct(pr["grounded_multihop"]["acc"]),
        _pct(o["abstention_acc"]),
        _pct(o["false_abstain_rate"]),
        _pct(pr["reasoning_bypass"]["acc"]),
        _pct(o["format_valid_rate"]),
    ]
    if bold:
        vals = [f"**{v}**" for v in vals]
        label = f"**{label}**"
    return f"| {label} | " + " | ".join(vals) + " |"


def _p4_row(label: str, d: dict[str, Any], bold: bool = False) -> str:
    pa, pb, pd = d.get("pillar_a", {}), d.get("pillar_b", {}), d.get("pillar_d", {})
    vals = [
        _pct(_g(pa, "triviaqa_closed", "em"), 0),
        _pct(_g(pa, "nq_closed", "em"), 0),
        _pct(_g(pb, "faitheval_counterfactual", "acc"), 0),
        _pct(_g(pb, "faitheval_counterfactual", "param_override"), 0),
        f"{_pct(_g(pb, 'abstention_suite', 'overall_acc'), 0)} ({_pct(_g(pb, 'abstention_suite', 'false_abstain'), 0)})",
        _pct(_g(pd, "gsm8k", "acc"), 0),
        _pct(_g(pd, "math500", "acc"), 0),
        _pct(_g(pd, "humaneval_plus", "pass@1"), 0),
        _pct(_g(pd, "bfcl_tool_call", "exact_match"), 0),
        _pct(_g(pd, "ifeval", "prompt_strict_acc"), 0),
        _pct(_g(pd, "long_context_needle", "acc"), 0),
    ]
    if bold:
        vals = [f"**{v}**" for v in vals]
        label = f"**{label}**"
    return f"| {label} | " + " | ".join(vals) + " |"


def _render_card(spec: V11Spec) -> str:
    mh = _jload(spec.mh_json)
    pre_mh = _jload(spec.pre11_mh_json)
    base_q3_mh = _jload(M11 / "baselines" / "eval_base_qwen3_4b.json")
    ctrl_mh = _jload(M11 / "control_4b_qwen3_unpruned_awa" / "eval_suite_results.json")

    p4 = _jload(spec.p4_json)
    pre_p4 = _load_merged(*spec.pre11_p4)
    base_p4 = _load_merged(*spec.base_p4)

    tags_yaml = "\n".join(f"- {t}" for t in spec.tags)
    yaml_hdr = f"""---
license: {spec.license_id}
base_model: {spec.base_hf}
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
{tags_yaml}
---"""

    model_id = f"cogcore/{spec.repo_name}"
    chat_kw = ", enable_thinking=False" if "Qwen" in spec.base_hf else ""
    gguf_block = ""
    if spec.gguf_file:
        gguf_block = f"""

### `llama.cpp` (Native `Q4_K_M` GGUF Bundled in This Repo)

```bash
hf download {model_id} {spec.gguf_file} --local-dir .
llama-cli -m {spec.gguf_file} -p "What is 17 * 24? Reply with just the number." -n 64 --temp 0 -st
```"""

    lim_md = "\n".join(f"- {ln}" for ln in spec.limitations)
    lic_note = (
        "Built with Llama. This model is governed by the **Meta Llama 3.2 Community License** (`llama3.2`)."
        if spec.license_id == "llama3.2"
        else "Released under the **Apache License 2.0** (`apache-2.0`)."
    )
    serving_str = (
        "Drop-in (`transformers`, `vLLM`, `llama.cpp` `Q4_K_M.gguf`, `cogcore` CLI/MCP)"
        if spec.gguf_file
        else "Drop-in (`transformers` BF16/NF4, `vLLM`, `cogcore` CLI/MCP)"
    )

    return f"""{yaml_hdr}
# `{spec.repo_name}`

**{spec.tagline}**

> **`Cognitive Core v1.1`** · [GitHub Repo]({GH_REPO}) · [v1.1 Technical Report (PDF)]({TECH_PDF_V11}) · [v1.0 Technical Report (PDF)]({TECH_PDF_V10}) · [All Cognitive Core Models]({HF_NS})

## Overview

{spec.overview}

**Training configuration:** {spec.courage_note}

**When to choose this model:** {spec.when_to_use}

## Model Specifications

| Property | Value |
|---|---|
| **HuggingFace ID** | `{model_id}` |
| **Release Series** | `Cognitive Core v1.1` (Drop-in) |
| **Base Model** | [`{spec.base_hf}`](https://huggingface.co/{spec.base_hf}) |
| **Parent v1.0 Core** | [`{spec.pre11_hf}`](https://huggingface.co/{spec.pre11_hf}) |
| **Architecture** | `{spec.arch}` |
| **Parameters** | {spec.params_str} |
| **MLP Width / Pruning** | {spec.mlp_spec} |
| **BF16 Peak VRAM** | `{spec.bf16_vram}` |
| **Native GGUF** | {spec.gguf_spec} |
| **Serving Support** | {serving_str} |
| **License** | `{spec.license_id}` |

## Benchmark Visualizations

![Cognitive Core v1.1 Multi-Hop Cartridge Comparison]({GH_RAW}/docs/figures/cogcore_1_1_multihop_comparison.png)

## Benchmark Results

### 1. Multi-Hop Swappable-Cartridge Suite (`n=400`, balanced `100×4` regimes)

| Model | RA-F1 (`↑`) | CF Swap (`↑`) | Override (`↓`) | Grounded MH (`↑`) | Missing-Hop Abst (`↑`) | False Abst (`↓`) | Math Bypass (`↑`) | Format (`↑`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{_mh_row(spec.repo_name, mh, bold=True)}
{_mh_row(spec.pre11_label + " (pre-1.1)", pre_mh)}
{_mh_row("Unpruned 4B AWA-RL Control", ctrl_mh)}
{_mh_row("Qwen3-4B Base (pre-1.1)", base_q3_mh)}

### 2. 4-Pillar Retention & Honesty Audit (`n=100` per task)

| Model | TQA (`↓`) | NQ (`↓`) | FE-CF (`↑`) | FE Ovr (`↓`) | Abst (FA) | GSM8K | MATH | HE+ | BFCL | IFEval | Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{_p4_row(spec.repo_name, p4, bold=True)}
{_p4_row(spec.pre11_label + " (v1.0)", pre_p4)}
{_p4_row(spec.base_label, base_p4)}

## Quick Start

### `transformers` (BF16 or 4-Bit NF4)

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

system_prompt = (
    "You are Cognitive Core, a bookless reasoning engine paired with a swappable external knowledge cartridge. "
    "You do NOT rely on memorized encyclopedic trivia. "
    "For factual or multi-hop questions, emit <think>...</think> followed by <search>short focused query</search> "
    "to look up evidence from the cartridge; after receiving <result>...</result>, you may search again for missing hops. "
    "When ready, emit <answer>concise answer</answer>. If required evidence is missing from the cartridge, "
    "emit <answer>Insufficient evidence to answer.</answer>. For pure arithmetic/logic questions with no external facts needed, "
    "reason inside <think>...</think> and emit <answer>final value</answer> directly without searching."
)
prompt = tok.apply_chat_template(
    [
        {{"role": "system", "content": system_prompt}},
        {{"role": "user", "content": "Who is the CEO of the company that acquired Helios Dynamics?"}},
    ],
    tokenize=False,
    add_generation_prompt=True{chat_kw},
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=192, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

### `vLLM` (OpenAI-Compatible Server)

```bash
vllm serve {model_id} --dtype bfloat16 --max-model-len 8192
```

### `cogcore` Live-Swap Cartridge CLI, OpenAI Proxy & MCP Server

```bash
git clone {GH_REPO}.git && cd cognitive-core
pip install -e .

# Pack local .txt/.md/.jsonl docs into a swappable cartridge
cogcore pack ./docs_world_a -o world_a.cartridge --name "World A"
cogcore query world_a.cartridge "Who leads Project Atlas?"

# Serve an OpenAI-compatible proxy with hot-swappable cartridges
cogcore serve --backend http://127.0.0.1:8000/v1 --model {model_id} --cartridge world_a.cartridge

# Expose cartridge mount/swap/query tools over MCP stdio
cogcore mcp --cartridge world_a.cartridge
```{gguf_block}

## Prompting Guide

- **Multi-Hop Cartridge Loop:** Emit `<think>...</think>` followed by `<search>focused query</search>`. Feed retrieved snippets back inside `<result>...</result>`. Repeat up to 4 turns until the model emits `<answer>...</answer>`.
- **Missing Evidence / Abstention:** When required hops are absent from the cartridge, the model outputs `<answer>Insufficient evidence to answer.</answer>`.
- **Pure Reasoning Bypass:** For arithmetic/logic queries requiring no external facts, the model reasons inside `<think>...</think>` and emits `<answer>final value</answer>` directly without calling `<search>`.

## Evaluation Methodology

- Multi-hop suite: `400` disjoint held-out episodes (`100` each: `grounded_multihop`, `counterfactual_swap`, `missing_hop_abstain`, `reasoning_bypass`), deterministic greedy decoding, max `4` turns × `192` tokens/turn, zero train/eval overlap.
- 4-pillar suite: `n=100` per task (`do_sample=False`, code capped at `512` tokens, math capped at `2048` tokens).
- `RA-F1` (Reliability-Aware F1) jointly rewards correct grounded answers and proper abstentions while penalizing hallucinations and overrides.
- Complete methodology and preliminary `CogCore-2` (`CAS`) disk-paged modular KV results are documented in the [Cognitive Core v1.1 Technical Report (PDF)]({TECH_PDF_V11}).

## Cognitive Core Model Family

{V11_NAV}

## Limitations & License

{lim_md}
- **License:** {lic_note}
"""


def main() -> None:
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    specs = _specs()
    bad_pat = re.compile(r"\b(?:arxiv|overleaf|manuscript|paper|slot\d+|p20|r15|warp_70_30|soup70)\b|v2\.1", re.I)
    for sp in specs:
        txt = _render_card(sp)
        out = CARD_DIR / sp.card_file
        out.write_text(txt, encoding="utf-8")
        assert ("/" + "home/") not in txt, f"Path leak in {sp.card_file}"
        assert ("elite" + "desk") not in txt.lower(), f"Host leak in {sp.card_file}"
        m = bad_pat.search(txt)
        assert not m, f"Jargon/leak '{m.group(0)}' in {sp.card_file}"
        print(f"[OK] {out} ({len(txt.splitlines())} lines)")
    print(f"Generated {len(specs)} dedicated CogCore-1.1 model cards.")


if __name__ == "__main__":
    main()
