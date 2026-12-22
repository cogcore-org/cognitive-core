#!/usr/bin/env python3
"""Chapter-1-style contrastive SwiGLU pruning + reasoning-only healing on pretrained Dense DualBankCausalLM."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.dualbank.data import MemmapTokenDataset
from cogcore.dualbank.model import DualBankCausalLM

_REASON_SHARDS = ("val_cosmopedia_reason.bin", "val_finemath_reason.bin", "val_code_reason.bin")
_FACT_SHARDS = ("val_wiki_fact.bin", "val_fineweb_fact.bin")


def _resolve_device(arg: str) -> torch.device:
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _collect_mlp_importance(
    model: DualBankCausalLM,
    shard_paths: list[Path],
    *,
    seq_len: int,
    batch_size: int,
    calib_batches: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Compute per-layer mean activation magnitude * down_proj column norm across batches."""
    num_layers = len(model.layers)
    sums = [
        torch.zeros(layer.trunk_mlp.down_proj.in_features, dtype=torch.float64, device=device)
        for layer in model.layers
    ]
    token_counts = [0 for _ in range(num_layers)]
    hooks = []

    def _make_hook(li: int):
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            z = inputs[0].detach().float()
            sums[li] += z.abs().sum(dim=(0, 1)).to(torch.float64)
            token_counts[li] += int(z.shape[0] * z.shape[1])

        return _hook

    for li, layer in enumerate(model.layers):
        hooks.append(layer.trunk_mlp.down_proj.register_forward_pre_hook(_make_hook(li)))

    model.eval()
    try:
        for sp in shard_paths:
            if not sp.exists():
                continue
            ds = MemmapTokenDataset(sp, seq_len=seq_len, seed=42)
            for x, _y in ds.sequential_batches(calib_batches, batch_size=batch_size, device=device):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    model(x, use_fact_bank=False)
    finally:
        for h in hooks:
            h.remove()

    scores: list[torch.Tensor] = []
    for li, layer in enumerate(model.layers):
        mean_act = (sums[li] / float(max(1, token_counts[li]))).float()
        col_norm = layer.trunk_mlp.down_proj.weight.detach().float().norm(dim=0)
        scores.append((mean_act * col_norm).cpu())
    return scores


def _compact_layer_mlp(layer: nn.Module, keep_idx: torch.Tensor) -> None:
    """Physically slice SwiGLU gate/up/down projections to `keep_idx` rows/cols."""
    mlp = layer.trunk_mlp
    hidden_size = int(mlp.gate_proj.in_features)
    new_inter = int(keep_idx.numel())
    dev = mlp.gate_proj.weight.device
    dtype = mlp.gate_proj.weight.dtype
    idx_dev = keep_idx.to(dev)

    new_gate = nn.Linear(hidden_size, new_inter, bias=False, device=dev, dtype=dtype)
    new_up = nn.Linear(hidden_size, new_inter, bias=False, device=dev, dtype=dtype)
    new_down = nn.Linear(new_inter, hidden_size, bias=False, device=dev, dtype=dtype)
    with torch.no_grad():
        new_gate.weight.copy_(mlp.gate_proj.weight.index_select(0, idx_dev))
        new_up.weight.copy_(mlp.up_proj.weight.index_select(0, idx_dev))
        new_down.weight.copy_(mlp.down_proj.weight.index_select(1, idx_dev))

    mlp.gate_proj = new_gate
    mlp.up_proj = new_up
    mlp.down_proj = new_down


def prune_and_heal(
    src_dir: Path,
    corpus_dir: Path,
    out_dir: Path,
    *,
    prune_ratio: float = 0.15,
    alpha: float = 0.35,
    calib_batches: int = 16,
    heal_steps: int = 200,
    batch_size: int = 4,
    grad_accum: int = 8,
    seq_len: int = 1024,
    lr: float = 1e-4,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    seed_everything(seed)
    dev = device or _resolve_device("auto")
    out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = dev.type == "cuda"
    dtype = torch.bfloat16 if use_amp else torch.float32

    model = DualBankCausalLM.load_pretrained(src_dir, device=dev, dtype=dtype, unplug_fact_bank=True)
    params_before = model.count_parameters()
    orig_inter = int(model.cfg.intermediate_size)
    raw_keep = max(1, int(round(orig_inter * (1.0 - float(prune_ratio)))))
    keep_k = max(8, (raw_keep // 8) * 8) if orig_inter >= 16 else raw_keep
    keep_k = min(orig_inter, keep_k)

    reason_paths = [corpus_dir / fn for fn in _REASON_SHARDS if (corpus_dir / fn).exists()]
    fact_paths = [corpus_dir / fn for fn in _FACT_SHARDS if (corpus_dir / fn).exists()]
    if not reason_paths or not fact_paths:
        raise FileNotFoundError(f"Missing calibration shards inside {corpus_dir}")

    imp_reason = _collect_mlp_importance(
        model, reason_paths, seq_len=seq_len, batch_size=batch_size, calib_batches=calib_batches, device=dev
    )
    imp_fact = _collect_mlp_importance(
        model, fact_paths, seq_len=seq_len, batch_size=batch_size, calib_batches=calib_batches, device=dev
    )

    for li, layer in enumerate(model.layers):
        contrast = (imp_reason[li] + 1e-6) / ((imp_fact[li] + 1e-6) ** float(alpha))
        top_idx = torch.topk(contrast, k=keep_k, largest=True).indices.sort().values
        _compact_layer_mlp(layer, top_idx)

    model.cfg.intermediate_size = keep_k
    params_after = model.count_parameters()

    heal_losses: list[float] = []
    reason_train_bin = corpus_dir / "reason_train.bin"
    if heal_steps > 0 and reason_train_bin.exists():
        ds = MemmapTokenDataset(reason_train_bin, seq_len=seq_len, seed=seed)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.95), weight_decay=0.01)

        def _mult(s: int) -> float:
            prog = min(1.0, float(s) / float(max(1, heal_steps)))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _mult)
        model.train()
        cursor = 0
        for step in range(1, heal_steps + 1):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(max(1, grad_accum)):
                rx, ry, cursor = ds.get_batch(cursor, batch_size, device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(rx, labels=ry, use_fact_bank=False)
                    loss = out["loss"] / float(max(1, grad_accum))
                loss.backward()
                step_loss += float(out["loss"].detach().item()) / float(max(1, grad_accum))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            heal_losses.append(round(step_loss, 5))
            if step % 50 == 0 or step == heal_steps:
                print(f"[PruneHeal] step={step}/{heal_steps} reason_loss={step_loss:.4f}", flush=True)

    model.save_pretrained(out_dir / "final_model", unplug_fact_bank=True)
    report = {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "prune_ratio": float(prune_ratio),
        "alpha": float(alpha),
        "orig_intermediate_size": orig_inter,
        "pruned_intermediate_size": keep_k,
        "params_before": params_before,
        "params_after": params_after,
        "heal_steps": int(heal_steps),
        "final_heal_loss": heal_losses[-1] if heal_losses else None,
        "manifest": build_run_manifest({"stage": "option4_dense_contrastive_prune"}, seed=seed),
        "completed_steps": max(1, int(heal_steps)),
        "stop_reason": None,
    }
    (out_dir / "prune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "train_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, required=True, help="Dense final_model directory.")
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prune-ratio", type=float, default=0.15)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--calib-batches", type=int, default=16)
    parser.add_argument("--heal-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = prune_and_heal(
        args.src_dir.expanduser(),
        args.corpus_dir.expanduser(),
        args.out_dir.expanduser(),
        prune_ratio=args.prune_ratio,
        alpha=args.alpha,
        calib_batches=args.calib_batches,
        heal_steps=args.heal_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        seed=args.seed,
        device=_resolve_device(args.device),
    )
    print(
        f"[PruneHeal] Done in {time.perf_counter()-t0:.1f}s: "
        f"inter {report['orig_intermediate_size']}->{report['pruned_intermediate_size']} "
        f"params {report['params_before']['trunk_active']:,}->{report['params_after']['trunk_active']:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
