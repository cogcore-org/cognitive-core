#!/usr/bin/env python3
"""Low-RAM shard-by-shard linear safetensors soup merge between two CogCore checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def merge_model_soup(model_a: Path, model_b: Path, out_dir: Path, weight_a: float = 0.60) -> None:
    """Linearly interpolate matching safetensors shards in float32 and save bfloat16."""
    w_a = float(weight_a)
    w_b = 1.0 - w_a
    if not (0.0 <= w_a <= 1.0):
        raise ValueError(f"weight_a must be in [0, 1], got {weight_a}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        "config.json",
        "generation_config.json",
        "pruning_report.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        src = model_a / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)

    shards_a = sorted(model_a.glob("*.safetensors"))
    if not shards_a:
        raise FileNotFoundError(f"No .safetensors shards found in {model_a}")

    # Map every key in model_b to its shard path (handles differing shard splits if any)
    idx_b = model_b / "model.safetensors.index.json"
    if idx_b.exists():
        wmap_b = json.loads(idx_b.read_text(encoding="utf-8")).get("weight_map", {})
    else:
        wmap_b = {}
        for sb in sorted(model_b.glob("*.safetensors")):
            with safe_open(str(sb), framework="pt", device="cpu") as fb:
                for k in fb.keys():
                    wmap_b[k] = sb.name

    open_b: dict[str, object] = {}
    try:
        def _get_tensor_b(key: str) -> torch.Tensor | None:
            shard_name = wmap_b.get(key)
            if not shard_name:
                return None
            if shard_name not in open_b:
                open_b[shard_name] = safe_open(str(model_b / shard_name), framework="pt", device="cpu")
            return open_b[shard_name].get_tensor(key)

        blended_count = 0
        copied_count = 0
        for sa in shards_a:
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(sa), framework="pt", device="cpu") as fa:
                for k in fa.keys():
                    ta = fa.get_tensor(k)
                    tb = _get_tensor_b(k)
                    if tb is not None and tb.shape == ta.shape and ta.is_floating_point():
                        blend = (w_a * ta.float() + w_b * tb.float()).to(ta.dtype)
                        out_tensors[k] = blend
                        blended_count += 1
                    else:
                        out_tensors[k] = ta
                        copied_count += 1
            save_file(out_tensors, str(out_dir / sa.name), metadata={"format": "pt"})
            del out_tensors
            gc.collect()
    finally:
        open_b.clear()

    print(
        json.dumps(
            {
                "model_a": str(model_a),
                "model_b": str(model_b),
                "weight_a": w_a,
                "weight_b": round(w_b, 4),
                "shards": len(shards_a),
                "blended_tensors": blended_count,
                "copied_tensors": copied_count,
                "out_dir": str(out_dir),
            },
            indent=2,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--weight-a", type=float, default=0.60)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    merge_model_soup(
        args.model_a.expanduser(),
        args.model_b.expanduser(),
        args.out_dir.expanduser(),
        weight_a=args.weight_a,
    )


if __name__ == "__main__":
    main()
