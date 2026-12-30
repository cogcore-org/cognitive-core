#!/usr/bin/env python3
"""Validate and optionally upload Cognitive Core v2.0, v1.2, v1.1 & v1.0 checkpoints, cards, GGUFs & probes to HuggingFace Hub.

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
    extra_files: tuple[tuple[Path, str], ...] = ()


def get_v2_0_release_targets() -> list[ReleaseTarget]:
    """Return the staged Cognitive Core v2.0.0 Apache-2.0 model, Q4_K_M GGUF, and portable probes."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    s20 = OUT_ROOT / "v2_0_staging"
    m20 = s20 / "models"
    p20 = s20 / "probes"
    return [
        ReleaseTarget(
            repo_name="CogCore-2.0-3.5B-Qwen3",
            local_dir=m20 / "CogCore-2.0-3.5B-Qwen3",
            card_path=cards / "cogcore_2.0_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="v2.0.0 Modular INT4 .kvcart Core (3.46B, 3.88x INT4 KV, 7.97-11.43x TTFT 4K-8K, 75% LRU hit rate, 100% E2E conflict fix, 2.09 GiB Q4_K_M GGUF, portable L32/L25 probes)",
            require_pruning_report=False,
            gguf_path=s20 / "cogcore-2.0-3.5b-qwen3-q4_k_m.gguf",
            gguf_filename="cogcore-2.0-3.5b-qwen3-q4_k_m.gguf",
            extra_files=(
                (p20 / "CogCore-2.0-3.5B-Qwen3" / "sufficiency_probe.npz", "probes/sufficiency_probe.npz"),
                (p20 / "CogCore-2.0-3.5B-Qwen3" / "precedence_probe_joint.npz", "probes/precedence_probe_joint.npz"),
                (p20 / "CogCore-2.0-3.5B-Qwen3" / "probe_manifest.json", "probes/probe_manifest.json"),
            ),
        ),
    ]


def get_v1_2_release_targets() -> list[ReleaseTarget]:
    """Return the 2 staged Cognitive Core v1.2.0 Apache-2.0 models, 1 GGUF, and portable probes."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    s12 = OUT_ROOT / "v1_2_staging"
    m12 = s12 / "models"
    p12 = s12 / "probes"
    return [
        ReleaseTarget(
            repo_name="CogCore-1.2-7.9B-Qwen3.5",
            local_dir=m12 / "CogCore-1.2-7.9B-Qwen3.5",
            card_path=cards / "cogcore_1.2_7.9b_qwen35.md",
            license_id="apache-2.0",
            summary="v1.2.0 Server Core (7.95B, 3-seed S_swap 66.9%, MATH-500 74.0% [-0.5 pp vs dense], ConFiQA +7.5 pp, SciFact 82.2%/100% FAE, portable <1 ms probes)",
            require_pruning_report=False,
            extra_files=(
                (p12 / "CogCore-1.2-7.9B-Qwen3.5" / "sufficiency_probe.npz", "probes/sufficiency_probe.npz"),
                (p12 / "CogCore-1.2-7.9B-Qwen3.5" / "precedence_probe.npz", "probes/precedence_probe.npz"),
                (p12 / "CogCore-1.2-7.9B-Qwen3.5" / "probe_manifest.json", "probes/probe_manifest.json"),
            ),
        ),
        ReleaseTarget(
            repo_name="CogCore-1.2-3.5B-Qwen3",
            local_dir=m12 / "CogCore-1.2-3.5B-Qwen3",
            card_path=cards / "cogcore_1.2_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="v1.2.0 Laptop/GGUF Core (3.46B, 3-seed S_swap 72.6%, B_abstain 4.0%, GSM8K 83.8%, MBPP 56.8%, BFCL 92.0%, 2.08 GiB Q4_K_M GGUF, portable <1 ms probes)",
            require_pruning_report=False,
            gguf_path=s12 / "cogcore-1.2-3.5b-qwen3-q4_k_m.gguf",
            gguf_filename="cogcore-1.2-3.5b-qwen3-q4_k_m.gguf",
            extra_files=(
                (p12 / "CogCore-1.2-3.5B-Qwen3" / "sufficiency_probe.npz", "probes/sufficiency_probe.npz"),
                (p12 / "CogCore-1.2-3.5B-Qwen3" / "precedence_probe.npz", "probes/precedence_probe.npz"),
                (p12 / "CogCore-1.2-3.5B-Qwen3" / "probe_manifest.json", "probes/probe_manifest.json"),
            ),
        ),
    ]


def get_v1_1_release_targets() -> list[ReleaseTarget]:
    """Return the 2 staged Cognitive Core v1.1.0 clean-room Apache-2.0 models & 1 GGUF."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    m11 = OUT_ROOT / "v1_1_staging" / "models"
    return [
        ReleaseTarget(
            repo_name="CogCore-1.1-7.9B-Qwen3.5",
            local_dir=m11 / "CogCore-1.1-7.9B-Qwen3.5",
            card_path=cards / "cogcore_1.1_7.9b_qwen35.md",
            license_id="apache-2.0",
            summary="v1.1.0 Clean-Room Server Core (7.95B, 66.0% S_swap [+14.1 pp vs dense], 80.1% CONFLICT:, 90.3% spec, 83.3% SciFact w/ 100% FAE, 70.7% ClashEval-Clean, 67.3% FinBench CoT)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1.1-3.5B-Qwen3",
            local_dir=m11 / "CogCore-1.1-3.5B-Qwen3",
            card_path=cards / "cogcore_1.1_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="v1.1.0 Clean-Room Laptop/GGUF Core (3.46B, 73.6% S_swap [+13.1 pp vs matched dense], 4.5% B_abstain, 95.6% spec, 100% SciFact/VitC FAE, 92.0% BFCL, 2.01 GiB Q4_K_M GGUF)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "v1_1_staging" / "cogcore-1.1-3.5b-qwen3-q4_k_m.gguf",
            gguf_filename="cogcore-1.1-3.5b-qwen3-q4_k_m.gguf",
        ),
    ]


def get_v1_0_release_targets() -> list[ReleaseTarget]:
    """Return the 4 shipped Cognitive Core v1.0.0 Apache-2.0 models (2 pruned cores + 2 dense controls)."""
    cards = REPO_ROOT / "docs" / "hf_cards"
    m10 = OUT_ROOT / "v1_0_staging" / "models"
    return [
        ReleaseTarget(
            repo_name="CogCore-1.0-7.9B-Qwen3.5",
            local_dir=m10 / "CogCore-1.0-7.9B-Qwen3.5",
            card_path=cards / "cogcore_1.0_7.9b_qwen35.md",
            license_id="apache-2.0",
            summary="v1.0.0 Multi-Format Server Core (7.95B, 82.2% SciFact w/ 100% FAE, 64.5% FE-Inc, 85.0% FE-CF, 85.3% AbstBench w/ 2.7% FA)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1.0-3.5B-Qwen3",
            local_dir=m10 / "CogCore-1.0-3.5B-Qwen3",
            card_path=cards / "cogcore_1.0_3.5b_qwen3.md",
            license_id="apache-2.0",
            summary="v1.0.0 Multi-Format Laptop/GGUF Core (3.46B, 2.3% ConFiQA override, 100% SciFact FAE, 75.0% AbstBench, 2.01 GiB Q4_K_M GGUF)",
            require_pruning_report=False,
            gguf_path=OUT_ROOT / "v1_0_staging" / "cogcore-1.0-3.5b-qwen3-q4_k_m.gguf",
            gguf_filename="cogcore-1.0-3.5b-qwen3-q4_k_m.gguf",
        ),
        ReleaseTarget(
            repo_name="CogCore-1.0-9B-Qwen3.5-Truth",
            local_dir=m10 / "CogCore-1.0-9B-Qwen3.5-Truth",
            card_path=cards / "cogcore_1.0_9b_qwen35_truth.md",
            license_id="apache-2.0",
            summary="v1.0.0 Unpruned Dense Control (8.95B, 78.5% ConFiQA p_s / 2.7% p_o, 78.7% RAGTruth F1, 94% GSM8K)",
            require_pruning_report=False,
        ),
        ReleaseTarget(
            repo_name="CogCore-1.0-4B-Qwen3-Truth",
            local_dir=m10 / "CogCore-1.0-4B-Qwen3-Truth",
            card_path=cards / "cogcore_1.0_4b_qwen3_truth.md",
            license_id="apache-2.0",
            summary="v1.0.0 Unpruned Dense Control (4.02B, 71.0% ConFiQA p_s, 76.5% SciFact / 100% FAE, 41.0% 2Wiki F1)",
            require_pruning_report=False,
        ),
    ]


get_release_targets = get_v2_0_release_targets


def validate_target(target: ReleaseTarget, org: str) -> dict[str, Any]:
    """Validate local checkpoint, GGUF (optional), extra files & model card integrity without network calls."""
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

    extra_ok: list[str] = []
    for local_p, repo_rel in target.extra_files:
        if not local_p.is_file() or local_p.stat().st_size == 0:
            errors.append(f"Missing/empty extra file: {local_p} -> {repo_rel}")
        else:
            extra_ok.append(repo_rel)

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
        "extra_files": extra_ok,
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
        choices=("v2.0", "v1.2", "v1.1", "v1.0", "all"),
        default="v2.0",
        help="Which release set to validate/upload (default: v2.0).",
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

    if args.release == "v2.0":
        targets = get_v2_0_release_targets()
        default_manifest = OUT_ROOT / "release_v2_0_manifest.json"
    elif args.release == "v1.2":
        targets = get_v1_2_release_targets()
        default_manifest = OUT_ROOT / "release_v1_2_manifest.json"
    elif args.release == "v1.1":
        targets = get_v1_1_release_targets()
        default_manifest = OUT_ROOT / "release_v1_1_manifest.json"
    elif args.release == "v1.0":
        targets = get_v1_0_release_targets()
        default_manifest = OUT_ROOT / "release_v1_0_manifest.json"
    else:
        targets = get_v2_0_release_targets() + get_v1_2_release_targets() + get_v1_1_release_targets() + get_v1_0_release_targets()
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
        if do_weights and target.extra_files:
            for local_p, repo_rel in target.extra_files:
                api.upload_file(
                    path_or_fileobj=str(local_p),
                    path_in_repo=repo_rel,
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"Upload {repo_rel}",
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
