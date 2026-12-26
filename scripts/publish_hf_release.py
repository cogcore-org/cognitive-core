#!/usr/bin/env python3
"""Validate and optionally upload Cognitive Core v1.1, v1.0 & v0.1 checkpoints, cards & GGUFs to HuggingFace Hub.

Safe by default: runs offline validation in --dry-run mode unless --execute is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path("~/llm/outputs/cognitive-core").expanduser()


@dataclass(frozen=True)
class ReleaseTarget:
    repo_name: str
    local_dir: Path
    card_path: Path
    license_id: str
    summary: str
    require_pruning_report: bool = True
    gguf_path: Path | None = None
    gguf_filename: str | None = None


def get_v1_3_release_targets() -> list[ReleaseTarget]:
    """Return the 2 staged Cognitive Core v2.1 / CogCore-1.3 multi-format flagship models & 1 GGUF."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    return [
        ReleaseTarget(
            repo_name="CogCore-1.3-7.9B-Qwen3.5",
            local_dir=OUT_ROOT / "cogcore_2_1_79b_mf/final_model",
            card_path=cards / "cogcore_1.3_7.9b_qwen35.md",
            license_id="apache-2.0",
            summary="v2.1 Flagship #1 (7.95B, 82.2% SciFact w/ 100% FAE, 64.5% FE-Inc [+46.5 vs unpruned], 85% FE-CF w/ 0% ovr, 85.3% AbstBench w/ 2.7% FA, 64.7% FinBench CoT, 92% GSM8K, 90% ARC-C)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1.3-3.5B-Qwen3",
            local_dir=OUT_ROOT / "cogcore_2_1_35b_mf/final_model",
            card_path=cards / "cogcore_1.3_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="v2.1 Laptop/GGUF Flagship (3.46B, 2.01 GiB Q4_K_M GGUF, 100% SciFact FAE, 75.0% AbstBench w/ 6.7% FA, 60.0% FinBench CoT, 89% BFCL, 6.7% CAS bleed, 8/8 cogcore diff)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "cogcore_2_1_35b_mf/gguf/cogcore-1.3-3.5b-qwen3-q4_k_m.gguf",
            gguf_filename="cogcore-1.3-3.5b-qwen3-q4_k_m.gguf",
        ),
    ]


def get_v1_2_release_targets() -> list[ReleaseTarget]:
    """Return the 2 staged Cognitive Core v1.2 real-world balanced models & 1 GGUF."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    m12 = OUT_ROOT / "cogcore_1_2_soup"
    return [
        ReleaseTarget(
            repo_name="CogCore-1.2-7.2B-Qwen3.5-Compact",
            local_dir=m12 / "cogcore-1.2-soup50-7.2b-qwen35-compact/final_model",
            card_path=cards / "cogcore_1.2_7.2b_qwen35_compact.md",
            license_id="apache-2.0",
            summary="#1 CogCore-1.2 flagship (58.8% LegalQA, 88% FE-CF w/ 0% ovr, 84.7% AbstentionBench w/ 5.3% FA, 55.3% FinanceBench CoT, 85% GSM8K, 92% BFCL)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1.2-3.5B-Qwen3",
            local_dir=m12 / "cogcore-1.2-soup50-3.5b-qwen3/final_model",
            card_path=cards / "cogcore_1.2_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="Laptop/GGUF CogCore-1.2 core (19.7% 2Wiki, 76.3% PubMedQA, 75% FE-CF w/ 0% ovr, 5.3% FA, 2.01 GiB Q4_K_M GGUF)",
            require_pruning_report=False,
            gguf_path=m12 / "cogcore-1.2-soup50-3.5b-qwen3/cogcore-1.2-3.5b-qwen3-q4_k_m.gguf",
            gguf_filename="cogcore-1.2-3.5b-qwen3-q4_k_m.gguf",
        ),
    ]


def get_v1_1_release_targets() -> list[ReleaseTarget]:
    """Return the 5 staged Cognitive Core v1.1 multi-hop swappable-cartridge models & 3 GGUFs."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    m11 = OUT_ROOT / "cogcore_1_1_multihop"
    return [
        ReleaseTarget(
            repo_name="CogCore-1.1-7.2B-Qwen3.5-Compact",
            local_dir=m11 / "cogcore_1_1_7.2b_qwen35_compact/final_model",
            card_path=cards / "cogcore_1.1_7.2b_qwen35_compact.md",
            license_id="apache-2.0",
            summary="#1 CogCore-1.1 model (47.0% RA-F1, 21% CF swap, 0% FE override, 85% AbstentionBench w/ 8% FA)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1.1-7.9B-Qwen3.5",
            local_dir=m11 / "cogcore_1_1_7.9b_qwen35/final_model",
            card_path=cards / "cogcore_1.1_7.9b_qwen35.md",
            license_id="apache-2.0",
            summary="CogCore-1.1 Pareto-knee flagship (45.5% RA-F1, 86% GSM8K, 72% MATH-500, 77% IFEval, 85% AbstentionBench)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1.1-3.5B-Qwen3",
            local_dir=m11 / "cogcore_1_1_3.5b_qwen3/final_model",
            card_path=cards / "cogcore_1.1_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="Strict low-override 3.5B core (1.0% override, 93% missing-hop abstain, 2.01 GiB Q4_K_M GGUF)",
            require_pruning_report=False,
            gguf_path=m11 / "cogcore_1_1_3.5b_qwen3/cogcore-1.1-3.5b-qwen3-q4_k_m.gguf",
            gguf_filename="cogcore-1.1-3.5b-qwen3-q4_k_m.gguf",
        ),
        ReleaseTarget(
            repo_name="CogCore-1.1-3.5B-Qwen3-Cal",
            local_dir=m11 / "cogcore_1_1_3.5b_qwen3_cal/final_model",
            card_path=cards / "cogcore_1.1_3.5b_qwen3_cal.md",
            license_id="apache-2.0",
            summary="Calibrated 3.5B recall/honesty dial (44.0% RA-F1, 74% FE-CF, 14% FA, 86% GSM8K, 2.01 GiB Q4_K_M GGUF)",
            require_pruning_report=False,
            gguf_path=m11 / "cogcore_1_1_3.5b_qwen3_cal/cogcore-1.1-3.5b-qwen3-cal-q4_k_m.gguf",
            gguf_filename="cogcore-1.1-3.5b-qwen3-cal-q4_k_m.gguf",
        ),
        ReleaseTarget(
            repo_name="CogCore-1.1-2.8B-Llama3.2",
            local_dir=m11 / "cogcore_1_1_2.8b_llama32/final_model",
            card_path=cards / "cogcore_1.1_2.8b_llama32.md",
            license_id="llama3.2",
            summary="Edge 2.78B Llama-3.2 multi-hop core (2.0% override, 80% missing-hop abstain, 77% BFCL, 1.73 GiB Q4_K_M GGUF)",
            require_pruning_report=False,
            gguf_path=m11 / "cogcore_1_1_2.8b_llama32/cogcore-1.1-2.8b-llama32-q4_k_m.gguf",
            gguf_filename="cogcore-1.1-2.8b-llama32-q4_k_m.gguf",
        ),
    ]


def get_release_targets() -> list[ReleaseTarget]:
    """Return all 18 staged Cognitive Core release checkpoints with dedicated HF model cards."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    return [
        # --- v1.0 Flagship Uniform Drop-In Family (8 repos) ---
        ReleaseTarget(
            repo_name="CogCore-1-7.9B-Qwen3.5",
            local_dir=OUT_ROOT / "slot24_publication_freeze/qwen35_9b_p20/qwen35_9b_p20_s2/final_model",
            card_path=cards / "cogcore_1_7.9b_qwen35.md",
            license_id="apache-2.0",
            summary="Flagship drop-in Qwen3.5-9B Cognitive Core (-20.8% MLP, 7.22 GB NF4, 89% AbstentionBench, 85% FaithEval-CF, 91% GSM8K, 78% MATH-500)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1-7.2B-Qwen3.5-Compact",
            local_dir=OUT_ROOT / "slot22_cogcore_v2_family/qwen35_9b_s2/warp_70_30",
            card_path=cards / "cogcore_1_7.2b_qwen35_compact.md",
            license_id="apache-2.0",
            summary="Strict-eviction drop-in Qwen3.5-9B core (-35.4% MLP, 6.86 GB NF4, 5%/5% TriviaQA/NQ, 83% AbstentionBench)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1-3.2B-Qwen3.5-Compact",
            local_dir=OUT_ROOT / "slot22_cogcore_v2_family/qwen35_4b_s2/final_model",
            card_path=cards / "cogcore_1_3.2b_qwen35_compact.md",
            license_id="apache-2.0",
            summary="Compact drop-in hybrid Qwen3.5-4B core (-36.1% MLP, 6%/2% TriviaQA/NQ, 79% FaithEval-CF)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1-3.5B-Qwen3",
            local_dir=OUT_ROOT / "slot23_pareto_and_cartridges/qwen3_pareto/p20/p20_s2/final_model",
            card_path=cards / "cogcore_1_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="Sweet-spot pure-GQA Qwen3-4B core (-21.1% MLP, 2.006 GB Q4_K_M GGUF, 1%/0% TriviaQA/NQ, 84% GSM8K)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "slot23_pareto_and_cartridges/qwen3_pareto/p20/gguf_p20/p20_q4_k_m.gguf",
            gguf_filename="cogcore-1-3.5b-qwen3-q4_k_m.gguf",
        ),
        ReleaseTarget(
            repo_name="CogCore-1-3.0B-Qwen3-Compact",
            local_dir=OUT_ROOT / "slot22_cogcore_v2_family/qwen3_4b_s2/final_model",
            card_path=cards / "cogcore_1_3.0b_qwen3_compact.md",
            license_id="apache-2.0",
            summary="Compact pure-GQA Qwen3-4B core (-38.2% MLP, 1.842 GB Q4_K_M GGUF, 79% FaithEval-CF)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "slot22_cogcore_v2_family/gguf_qwen3_4b/qwen3_4b_q4_k_m.gguf",
            gguf_filename="cogcore-1-3.0b-qwen3-compact-q4_k_m.gguf",
        ),
        ReleaseTarget(
            repo_name="CogCore-1-2.8B-Llama3.2",
            local_dir=OUT_ROOT / "slot24_publication_freeze/llama32_p20/llama32_p20_s2/final_model",
            card_path=cards / "cogcore_1_2.8b_llama32.md",
            license_id="llama3.2",
            summary="Sweet-spot edge Llama-3.2-3B core (-20.3% MLP, 1.735 GB Q4_K_M GGUF, 70% FaithEval-CF, 31% MATH-500)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "slot24_publication_freeze/llama32_p20/gguf_llama32_p20/llama32_p20_q4_k_m.gguf",
            gguf_filename="cogcore-1-2.8b-llama3.2-q4_k_m.gguf",
        ),
        ReleaseTarget(
            repo_name="CogCore-1-2.3B-Llama3.2-Compact",
            local_dir=OUT_ROOT / "slot23_pareto_and_cartridges/llama32_v21/llama32_v21_s2/warp_70_30",
            card_path=cards / "cogcore_1_2.3b_llama32_compact.md",
            license_id="llama3.2",
            summary="Compact edge Llama-3.2-3B core (-37.5% MLP, 1.434 GB Q4_K_M GGUF, 67% AbstentionBench w/ 16% FA)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "slot23_pareto_and_cartridges/llama32_v21/gguf_llama32_v21/llama32_v21_q4_k_m.gguf",
            gguf_filename="cogcore-1-2.3b-llama3.2-compact-q4_k_m.gguf",
        ),
        ReleaseTarget(
            repo_name="CogCore-1-2.3B-Llama3.2-Strict",
            local_dir=OUT_ROOT / "slot22_cogcore_v2_family/llama32_3b_s2/final_model",
            card_path=cards / "cogcore_1_2.3b_llama32_strict.md",
            license_id="llama3.2",
            summary="Max-refusal edge Llama-3.2-3B core (-37.5% MLP, 1.434 GB Q4_K_M GGUF, 88% FaithEval-Unans)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "slot22_cogcore_v2_family/gguf_llama32_3b/llama32_3b_q4_k_m.gguf",
            gguf_filename="cogcore-1-2.3b-llama3.2-strict-q4_k_m.gguf",
        ),
        # --- v1.0 Unpruned Truth-Calibrated Baselines (5 repos) ---
        ReleaseTarget(
            repo_name="CogCore-1-9B-Qwen3.5-Truth",
            local_dir=OUT_ROOT / "slot20_cogcore_truth_family/qwen35_9b_soup70/final_model",
            card_path=cards / "cogcore_1_9b_qwen35_truth.md",
            license_id="apache-2.0",
            summary="Unpruned calibrated Qwen3.5-9B baseline (7.74 GB NF4, 89% AbstentionBench w/ 6% FA)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1-4B-Qwen3.5-Truth",
            local_dir=OUT_ROOT / "slot20_cogcore_truth_family/qwen35_4b_soup70/final_model",
            card_path=cards / "cogcore_1_4b_qwen35_truth.md",
            license_id="apache-2.0",
            summary="Unpruned calibrated Qwen3.5-4B baseline (3.40 GB NF4, 88% AbstentionBench, 41% 2Wiki)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1-4B-Qwen3-Truth",
            local_dir=OUT_ROOT / "slot19_cogcore_truth_4b/run_v1_soup70/final_model",
            card_path=cards / "cogcore_1_4b_qwen3_truth.md",
            license_id="apache-2.0",
            summary="Unpruned calibrated Qwen3-4B baseline (3.01 GB NF4, 85% AbstentionBench w/ 4% FA)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1-4B-Qwen3-Truth-MaxConflict",
            local_dir=OUT_ROOT / "slot19_cogcore_truth_4b/run_v1/final_model",
            card_path=cards / "cogcore_1_4b_qwen3_truth_maxconflict.md",
            license_id="apache-2.0",
            summary="Unpruned Qwen3-4B max-conflict, 2Wiki (28%), and PubMedQA (76%) companion",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1-3B-Llama3.2-Truth",
            local_dir=OUT_ROOT / "slot20_cogcore_truth_family/llama32_3b_soup70/final_model",
            card_path=cards / "cogcore_1_3b_llama32_truth.md",
            license_id="llama3.2",
            summary="Unpruned calibrated Llama-3.2-3B baseline (2.51 GB NF4, 89% BFCL, 75% FaithEval-Unans)",
            require_pruning_report=False,
        ),
        # --- v0.1 Early Non-Uniform Prototypes (5 repos, require load_pruned_model) ---
        ReleaseTarget(
            repo_name="CogCore-0.1-6.5B-Qwen3.5-NonUniform",
            local_dir=OUT_ROOT / "slot9_p5/p5_direct_s2/final_model",
            card_path=cards / "cogcore_0.1_6.5b_qwen35_nonuniform.md",
            license_id="apache-2.0",
            summary="Early v0.1 non-uniform Qwen3.5-9B prototype (6.06 GB NF4, custom loader)",
        ),
        ReleaseTarget(
            repo_name="CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup",
            local_dir=OUT_ROOT / "slot2_qwen3.5_9b/p3_mlp50_direct_s2_soup/final_model",
            card_path=cards / "cogcore_0.1_6.5b_qwen35_nonuniform_soup.md",
            license_id="apache-2.0",
            summary="Early v0.1 non-uniform Qwen3.5-9B soup prototype (2% empty-RAG leak, custom loader)",
        ),
        ReleaseTarget(
            repo_name="CogCore-0.1-3.8B-Qwen3.5-NonUniform",
            local_dir=OUT_ROOT / "slot11_option2_qwen4b_r15/cogcore_3.8b_r15_s2/final_model",
            card_path=cards / "cogcore_0.1_3.8b_nonuniform.md",
            license_id="apache-2.0",
            summary="Early v0.1 non-uniform Qwen3.5-4B prototype (2.85 GB NF4, custom loader)",
        ),
        ReleaseTarget(
            repo_name="CogCore-0.1-2.2B-Llama3.2-NonUniform",
            local_dir=OUT_ROOT / "slot11_option5_llama32/cogcore_2.15b_s2/final_model",
            card_path=cards / "cogcore_0.1_2.2b_nonuniform.md",
            license_id="llama3.2",
            summary="Early v0.1 non-uniform Llama-3.2-3B prototype (1.66 GB NF4, custom loader)",
        ),
        ReleaseTarget(
            repo_name="CogCore-0.1-1.9B-SmolLM3-NonUniform",
            local_dir=OUT_ROOT / "slot10_smollm3/cogcore_1.86b_s2/final_model",
            card_path=cards / "cogcore_0.1_1.9b_nonuniform.md",
            license_id="apache-2.0",
            summary="Early v0.1 non-uniform SmolLM3-3B prototype (1.31 GB NF4, custom loader)",
        ),
    ]


def validate_target(target: ReleaseTarget, org: str) -> dict[str, Any]:
    """Validate local checkpoint, GGUF (optional) & model card integrity without network calls."""
    errors: list[str] = []
    if not target.local_dir.is_dir():
        errors.append(f"Missing model dir: {target.local_dir}")
    if not target.card_path.is_file():
        errors.append(f"Missing model card: {target.card_path}")

    req_files = ("config.json", "pruning_report.json") if target.require_pruning_report else ("config.json",)
    for fn in req_files:
        if target.local_dir.is_dir() and not (target.local_dir / fn).is_file():
            errors.append(f"Missing {fn}")

    safetensors = sorted(target.local_dir.glob("*.safetensors")) if target.local_dir.is_dir() else []
    if not safetensors:
        errors.append("No *.safetensors weight files found")

    has_tok = target.local_dir.is_dir() and (
        (target.local_dir / "tokenizer.json").is_file() or (target.local_dir / "tokenizer_config.json").is_file()
    )
    if not has_tok:
        errors.append("Missing tokenizer.json / tokenizer_config.json")

    gguf_gb = 0.0
    if target.gguf_path is not None:
        if not target.gguf_path.is_file():
            errors.append(f"Missing GGUF: {target.gguf_path}")
        else:
            gguf_gb = round(target.gguf_path.stat().st_size / (1024**3), 3)

    total_bytes = 0
    file_count = 0
    if target.local_dir.is_dir():
        for p in target.local_dir.rglob("*"):
            if p.is_file():
                file_count += 1
                total_bytes += p.stat().st_size

    return {
        "repo_id": f"{org}/{target.repo_name}",
        "local_dir": str(target.local_dir),
        "card_path": str(target.card_path),
        "gguf_path": str(target.gguf_path) if target.gguf_path else None,
        "gguf_filename": target.gguf_filename,
        "gguf_size_gb": gguf_gb if target.gguf_path else None,
        "license": target.license_id,
        "summary": target.summary,
        "status": "ok" if not errors else "error",
        "errors": errors,
        "file_count": file_count,
        "safetensors_count": len(safetensors),
        "size_gb": round(total_bytes / (1024**3), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", type=str, default="cogcore", help="Target HuggingFace username or organization.")
    parser.add_argument("--execute", action="store_true", help="Actually upload to HuggingFace Hub (default: dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Validate locally and print upload plan (default behavior).")
    parser.add_argument("--private", action="store_true", help="Create private repositories when uploading with --execute.")
    parser.add_argument("--cards-only", action="store_true", help="Upload only README.md model cards (skips weights/GGUFs).")
    parser.add_argument("--ggufs-only", action="store_true", help="Upload only bundled Q4_K_M GGUF files (skips weights/cards).")
    parser.add_argument(
        "--release",
        choices=("v1.3", "v1.2", "v1.1", "v1.0", "all"),
        default="v1.3",
        help="Which release set to validate/upload (default: v1.3).",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    is_execute = bool(args.execute) and not bool(args.dry_run)
    if is_execute and ("<" in args.org or not args.org.strip()):
        raise ValueError("Pass a real --org <HF_USERNAME_OR_ORG> with --execute.")

    if args.release == "v1.3":
        targets = get_v1_3_release_targets()
        default_manifest = OUT_ROOT / "release_v1_3_manifest.json"
    elif args.release == "v1.2":
        targets = get_v1_2_release_targets()
        default_manifest = OUT_ROOT / "release_v1_2_manifest.json"
    elif args.release == "v1.1":
        targets = get_v1_1_release_targets()
        default_manifest = OUT_ROOT / "release_v1_1_manifest.json"
    elif args.release == "v1.0":
        targets = get_release_targets()
        default_manifest = OUT_ROOT / "release_v1_manifest.json"
    else:
        targets = get_v1_3_release_targets() + get_v1_2_release_targets() + get_v1_1_release_targets() + get_release_targets()
        default_manifest = OUT_ROOT / "release_all_manifest.json"
    if args.manifest_out is None:
        args.manifest_out = default_manifest
    entries = [validate_target(t, args.org) for t in targets]
    ok_n = sum(1 for e in entries if e["status"] == "ok")
    gguf_n = sum(1 for e in entries if e["gguf_path"])
    tot_gb = round(sum(e["size_gb"] for e in entries), 3)
    tot_gguf_gb = round(sum(e["gguf_size_gb"] or 0.0 for e in entries), 3)

    manifest = {
        "mode": "execute" if is_execute else "dry_run",
        "org": args.org,
        "valid_count": ok_n,
        "total_targets": len(entries),
        "total_size_gb": tot_gb,
        "gguf_count": gguf_n,
        "total_gguf_gb": tot_gguf_gb,
        "targets": entries,
    }
    out_m = args.manifest_out.expanduser()
    out_m.parent.mkdir(parents=True, exist_ok=True)
    out_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for e in entries:
        ginfo = f", gguf={e['gguf_size_gb']:.3f} GB" if e["gguf_path"] else ""
        print(
            f"[{e['status'].upper()}] {e['repo_id']} | {e['size_gb']:.3f} GB ({e['file_count']} files, "
            f"{e['safetensors_count']} shards, license={e['license']}{ginfo}) <- {e['card_path']}",
            flush=True,
        )
        if e["errors"]:
            raise RuntimeError(f"Validation failed for {e['repo_id']}: {e['errors']}")

    print(
        f"[Manifest] {ok_n}/{len(entries)} targets validated ({tot_gb:.3f} GB weights + "
        f"{gguf_n} GGUFs / {tot_gguf_gb:.3f} GB) -> {out_m}",
        flush=True,
    )

    if not is_execute:
        print("[Dry-Run] No network calls made. Re-run with `--org cogcore --execute` when ready to publish.", flush=True)
        return

    from huggingface_hub import HfApi

    api = HfApi()
    do_weights = not (args.cards_only or args.ggufs_only)
    do_cards = args.cards_only or do_weights
    do_ggufs = args.ggufs_only or do_weights

    for target, e in zip(targets, entries):
        repo_id = e["repo_id"]
        if args.ggufs_only and target.gguf_path is None:
            continue
        print(f"[Upload] Target {repo_id} (private={args.private}, weights={do_weights}, cards={do_cards}, gguf={do_ggufs and target.gguf_path is not None})...", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
        if do_weights:
            api.upload_folder(
                folder_path=str(target.local_dir),
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {target.repo_name} weights and tokenizer",
            )
        if do_ggufs and target.gguf_path is not None and target.gguf_filename:
            api.upload_file(
                path_or_fileobj=str(target.gguf_path),
                path_in_repo=target.gguf_filename,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {target.gguf_filename}",
            )
        if do_cards:
            api.upload_file(
                path_or_fileobj=str(target.card_path),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Update {target.repo_name} model card",
            )
        print(f"[Upload] Done: https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
