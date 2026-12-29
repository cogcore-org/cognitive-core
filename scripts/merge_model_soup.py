#!/usr/bin/env python3
"""Memory-safe linear Model Soup (Wortsman et al., ICML 2022) for two drop-in HF checkpoints.

Computes: W_out = alpha * W_a + (1 - alpha) * W_b tensor-by-tensor on CPU in float32,
casts back to model_a's original dtype, and writes a clean safetensors HF checkpoint.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _resolve_shards(model_dir: Path) -> list[Path]:
    single = model_dir / "model.safetensors"
    if single.is_file():
        return [single]
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        data = json.loads(idx.read_text(encoding="utf-8"))
        names = sorted(set(data["weight_map"].values()))
        return [model_dir / n for n in names]
    raise FileNotFoundError(f"No model.safetensors or index in {model_dir}")


def _load_full_state(model_dir: Path) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for sp in _resolve_shards(model_dir):
        sd.update(load_file(str(sp), device="cpu"))
    return sd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight on model-a (1-alpha on model-b)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser()
    if (out_dir / "config.json").is_file() and (out_dir / "model.safetensors").is_file():
        print(f"[soup] Already exists at {out_dir}, skipping.", flush=True)
        return
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError("--alpha must be in [0, 1]")

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[soup] Loading A={args.model_a} (alpha={args.alpha:.2f})", flush=True)
    sd_a = _load_full_state(args.model_a.expanduser())
    print(f"[soup] Loading B={args.model_b} (1-alpha={1.0 - args.alpha:.2f})", flush=True)
    sd_b = _load_full_state(args.model_b.expanduser())

    keys_a, keys_b = set(sd_a.keys()), set(sd_b.keys())
    if keys_a != keys_b:
        raise KeyError(f"Key mismatch: only_a={len(keys_a - keys_b)}, only_b={len(keys_b - keys_a)}")

    merged: dict[str, torch.Tensor] = {}
    a = float(args.alpha)
    b = 1.0 - a
    for k in sorted(keys_a):
        ta, tb = sd_a[k], sd_b[k]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch on {k}: {ta.shape} vs {tb.shape}")
        if ta.is_floating_point():
            merged[k] = (ta.float() * a + tb.float() * b).to(ta.dtype).contiguous()
        else:
            merged[k] = ta.clone()

    del sd_a, sd_b
    save_file(merged, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for f in args.model_a.expanduser().iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out_dir / f.name)

    meta = {
        "model_a": str(args.model_a),
        "model_b": str(args.model_b),
        "alpha": args.alpha,
        "num_tensors": len(merged),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "soup_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[soup DONE] Saved {out_dir} | {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
