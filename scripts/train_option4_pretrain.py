#!/usr/bin/env python3
"""From-scratch BF16 SDPA pretrainer for Option 4 Phase-0 (Dense vs Dual-Bank vs Reasoning-Only)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import build_run_manifest, seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.dualbank.data import MemmapTokenDataset
from cogcore.dualbank.model import DualBankCausalLM, DualBankConfig
from cogcore.dualbank.routing import EntityTokenRouter, compute_surprise_mask

DEFAULT_TOKENIZER = (
    str(Path.home() / "llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71")
)

_VAL_SHARDS = [
    ("val_wiki_fact", "val_wiki_fact.bin"),
    ("val_fineweb_fact", "val_fineweb_fact.bin"),
    ("val_cosmopedia_reason", "val_cosmopedia_reason.bin"),
    ("val_finemath_reason", "val_finemath_reason.bin"),
    ("val_code_reason", "val_code_reason.bin"),
    ("val_incontext_qa", "val_incontext_qa.bin"),
]


@torch.no_grad()
def _evaluate_val_splits(
    model: DualBankCausalLM,
    val_datasets: dict[str, MemmapTokenDataset],
    *,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    use_fact_bank: bool,
    entity_router: EntityTokenRouter | None = None,
    surprise_frac: float | None = None,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    use_amp = device.type == "cuda"
    for name, ds in val_datasets.items():
        tot_loss = 0.0
        cnt = 0
        for x, y in ds.sequential_batches(eval_batches, batch_size, device=device):
            f_mask = None
            if entity_router is not None:
                f_mask = entity_router.compute_mask(x, y)
            elif surprise_frac is not None:
                f_mask = compute_surprise_mask(model, x, y, frac=surprise_frac, use_amp=use_amp)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                res = model(x, labels=y, use_fact_bank=use_fact_bank, fact_mask=f_mask)
            tot_loss += float(res["loss"].detach().item())
            cnt += 1
        mean_nll = tot_loss / max(1, cnt)
        out[f"{name}_nll"] = round(mean_nll, 5)
        out[f"{name}_ppl"] = round(math.exp(min(20.0, mean_nll)), 3)
    model.train()
    return out


def _build_optimizer(model: DualBankCausalLM, lr: float, weight_decay: float, device: torch.device) -> torch.optim.Optimizer:
    decay_p, nodecay_p = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name:
            nodecay_p.append(param)
        else:
            decay_p.append(param)
    groups = [
        {"params": decay_p, "weight_decay": weight_decay},
        {"params": nodecay_p, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW([g for g in groups if g["params"]], **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=[
            "dense",
            "dualbank",
            "dualbank_entity",
            "dualbank_surprise",
            "lmlm_mask",
            "engram_vanilla",
            "engram_sgtm",
            "reasoning_only",
        ],
        required=True,
    )
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-id", type=str, default=DEFAULT_TOKENIZER)
    parser.add_argument("--fact-route-frac", type=float, default=0.30)
    parser.add_argument("--total-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--num-layers", type=int, default=22)
    parser.add_argument("--num-heads", type=int, default=12)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--intermediate-size", type=int, default=2560)
    parser.add_argument("--fact-intermediate-size", type=int, default=2560)
    parser.add_argument("--engram-layers", type=str, default="2,7,13,19")
    parser.add_argument("--engram-vocab-size", type=int, default=30727)
    parser.add_argument("--engram-dim", type=int, default=256)
    parser.add_argument("--engram-num-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=1500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--bench-steps", type=int, default=None, help="Run fixed N steps and report throughput.")
    parser.add_argument("--cleanup-ckpts", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-wall-minutes", type=float, default=480.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    corpus_dir = args.corpus_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    c_manifest = json.loads((corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    vocab_size = int(c_manifest.get("vocab_size", 49152))

    tokens_per_step = int(args.micro_batch_size) * int(args.grad_accum) * int(args.seq_len)
    total_steps = max(1, int(math.ceil(args.total_tokens / float(tokens_per_step))))
    target_steps = int(args.bench_steps) if args.bench_steps is not None else total_steps

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    fact_inter = int(args.fact_intermediate_size) if args.mode.startswith("dualbank") else 0
    is_engram_mode = args.mode in {"engram_vanilla", "engram_sgtm"}
    engram_layers = (
        tuple(int(x.strip()) for x in args.engram_layers.split(",") if x.strip())
        if is_engram_mode
        else ()
    )
    cfg = DualBankConfig(
        vocab_size=vocab_size,
        hidden_size=int(args.hidden_size),
        num_hidden_layers=int(args.num_layers),
        num_attention_heads=int(args.num_heads),
        num_key_value_heads=int(args.num_kv_heads),
        intermediate_size=int(args.intermediate_size),
        fact_intermediate_size=fact_inter,
        max_position_embeddings=max(2048, int(args.seq_len)),
        tie_word_embeddings=True,
        isolate_trunk_on_facts=True,
        engram_layers=engram_layers,
        engram_vocab_size=int(args.engram_vocab_size) if is_engram_mode else 0,
        engram_dim=int(args.engram_dim),
        engram_num_heads=int(args.engram_num_heads),
        engram_isolate_trunk=(args.mode == "engram_sgtm"),
    )
    raw_model = DualBankCausalLM(cfg).to(device)
    param_counts = raw_model.count_parameters()

    reason_ds = MemmapTokenDataset(corpus_dir / "reason_train.bin", seq_len=args.seq_len, seed=args.seed)
    fact_ds = MemmapTokenDataset(corpus_dir / "fact_train.bin", seq_len=args.seq_len, seed=args.seed + 1)
    val_datasets: dict[str, MemmapTokenDataset] = {}
    for v_key, v_file in _VAL_SHARDS:
        vp = corpus_dir / v_file
        if vp.exists() and vp.stat().st_size > 2 * (args.seq_len + 1):
            val_datasets[v_key] = MemmapTokenDataset(vp, seq_len=args.seq_len, seed=args.seed + 2)

    optimizer = _build_optimizer(raw_model, lr=float(args.lr), weight_decay=float(args.weight_decay), device=device)

    def _lr_mult(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, max(0.0, float(step_idx - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))))
        min_ratio = float(args.min_lr) / float(max(1e-12, args.lr))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    ckpt = AtomicCheckpointer(out_dir / "checkpoints", keep_last=2, keep_best=1)
    logger = MetricLogger(out_dir / "logs", use_tensorboard=False)
    manifest = build_run_manifest(
        {"stage": f"option4_{args.mode}", "config": cfg.to_dict(), "tokens_per_step": tokens_per_step, "total_steps": total_steps},
        seed=args.seed,
        repo_dir=Path(__file__).resolve().parents[1],
    )

    start_step = 0
    if args.bench_steps is None and (latest := ckpt.latest_checkpoint()) is not None:
        restored = ckpt.load(latest, model=raw_model, optimizer=optimizer, scheduler=scheduler, map_location=device)
        start_step = int(restored["step"])
        print(f"[Pretrain:{args.mode}] Resumed from step {start_step}/{total_steps}", flush=True)

    entity_router: EntityTokenRouter | None = None
    if args.mode in {"dualbank_entity", "lmlm_mask", "engram_sgtm"}:
        entity_router = EntityTokenRouter(args.tokenizer_id, device=device)

    exec_model: Any = raw_model
    if args.compile and device.type == "cuda":
        exec_model = torch.compile(raw_model)

    half_acc = args.grad_accum // 2
    reason_micros = args.grad_accum if args.mode == "reasoning_only" else half_acc
    fact_micros = 0 if args.mode == "reasoning_only" else (args.grad_accum - half_acc)

    print(
        f"[Pretrain:{args.mode}] params={param_counts} total_steps={target_steps} "
        f"tokens/step={tokens_per_step:,} total_tokens={target_steps * tokens_per_step:,} compile={args.compile}",
        flush=True,
    )

    last_step = start_step
    stop_reason: str | None = None
    last_val: dict[str, float] = {}
    t_run0 = time.perf_counter()
    raw_model.train()

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        try:
            for step in range(start_step + 1, target_steps + 1):
                if guard.should_stop():
                    stop_reason = guard.stop_reason()
                    break

                optimizer.zero_grad(set_to_none=True)
                r_cursor = (step - 1) * reason_micros * args.micro_batch_size
                f_cursor = (step - 1) * fact_micros * args.micro_batch_size

                reason_loss_sum = 0.0
                fact_loss_sum = 0.0
                fact_mask_sum = 0.0
                for _ in range(reason_micros):
                    rx, ry, r_cursor = reason_ds.get_batch(r_cursor, args.micro_batch_size, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out_r = exec_model(rx, labels=ry, use_fact_bank=False)
                        loss_r = out_r["loss"] / float(args.grad_accum)
                    loss_r.backward()
                    reason_loss_sum += float(out_r["loss"].detach().item())

                for _ in range(fact_micros):
                    fx, fy, f_cursor = fact_ds.get_batch(f_cursor, args.micro_batch_size, device=device)
                    f_mask = None
                    fy_eff = fy
                    f_mask_fwd = None
                    if args.mode == "dualbank_entity" and entity_router is not None:
                        f_mask = entity_router.compute_mask(fx, fy)
                        f_mask_fwd = f_mask
                        fact_mask_sum += float(f_mask.mean().item())
                    elif args.mode == "lmlm_mask" and entity_router is not None:
                        f_mask = entity_router.compute_mask(fx, fy)
                        fact_mask_sum += float(f_mask.mean().item())
                        masked_fy = fy.masked_fill(f_mask.squeeze(-1).bool(), -100)
                        if (masked_fy >= 0).any():
                            fy_eff = masked_fy
                    elif args.mode == "dualbank_surprise":
                        raw_model.eval()
                        f_mask = compute_surprise_mask(
                            exec_model, fx, fy, frac=float(args.fact_route_frac), use_amp=use_amp
                        )
                        f_mask_fwd = f_mask
                        raw_model.train()
                        fact_mask_sum += float(f_mask.mean().item())
                    elif args.mode == "engram_sgtm" and entity_router is not None:
                        f_mask = entity_router.compute_mask(fx, fy)
                        f_mask_fwd = f_mask
                        fact_mask_sum += float(f_mask.mean().item())
                    elif args.mode in {"dualbank", "engram_vanilla"}:
                        fact_mask_sum += 1.0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out_f = exec_model(
                            fx,
                            labels=fy_eff,
                            use_fact_bank=(args.mode in {"dualbank", "engram_vanilla", "engram_sgtm"}),
                            fact_mask=f_mask_fwd,
                        )
                        loss_f = out_f["loss"] / float(args.grad_accum)
                    loss_f.backward()
                    fact_loss_sum += float(out_f["loss"].detach().item())

                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                last_step = step

                if step % args.log_every == 0 or step == target_steps:
                    elapsed = max(1e-6, time.perf_counter() - t_run0)
                    done_toks = (step - start_step) * tokens_per_step
                    tps = done_toks / elapsed
                    r_mean = reason_loss_sum / float(max(1, reason_micros))
                    f_mean = fact_loss_sum / float(max(1, fact_micros)) if fact_micros > 0 else 0.0
                    fm_mean = fact_mask_sum / float(max(1, fact_micros)) if fact_micros > 0 else 0.0
                    tot_mean = (reason_loss_sum + fact_loss_sum) / float(args.grad_accum)
                    rec = {
                        "loss": round(tot_mean, 5),
                        "reason_loss": round(r_mean, 5),
                        "fact_loss": round(f_mean, 5),
                        "fact_mask_frac": round(fm_mean, 4),
                        "lr": float(scheduler.get_last_lr()[0]),
                        "tok_per_sec": round(tps, 1),
                        "tokens_seen": step * tokens_per_step,
                    }
                    logger.log(step, rec, prefix=args.mode)
                    print(
                        f"[{args.mode}] step={step}/{target_steps} ({step*tokens_per_step/1e6:.1f}M tok) "
                        f"loss={tot_mean:.4f} reason={r_mean:.4f} fact={f_mean:.4f} fmask={fm_mean:.2f} tps={tps:,.0f} ({elapsed:.0f}s)",
                        flush=True,
                    )

                is_final_step = step == target_steps
                should_eval = (args.bench_steps is None) and val_datasets and ((step % args.eval_every == 0) or is_final_step)
                if should_eval:
                    val_m = _evaluate_val_splits(
                        raw_model, val_datasets, batch_size=args.micro_batch_size, eval_batches=args.eval_batches, device=device, use_fact_bank=False
                    )
                    last_val = dict(val_m)
                    if args.mode in {"dualbank", "engram_vanilla"}:
                        val_plugged = _evaluate_val_splits(
                            raw_model, val_datasets, batch_size=args.micro_batch_size, eval_batches=args.eval_batches, device=device, use_fact_bank=True
                        )
                        val_m.update({f"plugged_{k}": v for k, v in val_plugged.items()})
                    elif args.mode in {"dualbank_entity", "dualbank_surprise", "engram_sgtm"}:
                        fact_only_ds = {k: v for k, v in val_datasets.items() if "fact" in k}
                        if fact_only_ds:
                            val_routed = _evaluate_val_splits(
                                raw_model,
                                fact_only_ds,
                                batch_size=args.micro_batch_size,
                                eval_batches=args.eval_batches,
                                device=device,
                                use_fact_bank=True,
                                entity_router=entity_router if args.mode in {"dualbank_entity", "engram_sgtm"} else None,
                                surprise_frac=float(args.fact_route_frac) if args.mode == "dualbank_surprise" else None,
                            )
                            val_m.update({f"plugged_routed_{k}": v for k, v in val_routed.items()})
                    logger.log(step, val_m, prefix=f"{args.mode}_val")
                    print(f"[{args.mode}:VAL@{step}] {val_m}", flush=True)

                should_save = (args.bench_steps is None) and (
                    (step % args.save_every == 0) or is_final_step or guard.should_stop()
                )
                if should_save:
                    mean_r_ppl = round(
                        (last_val.get("val_cosmopedia_reason_nll", 9.9) + last_val.get("val_finemath_reason_nll", 9.9)) * 0.5,
                        5,
                    )
                    ckpt.save(
                        step=step,
                        model=raw_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        data_cursor=step,
                        metrics={"mean_reason_nll": mean_r_ppl, **last_val},
                        manifest=manifest,
                        metric_key="mean_reason_nll" if last_val else None,
                        higher_is_better=False,
                    )
                    if guard.should_stop():
                        stop_reason = guard.stop_reason()
                        break
        finally:
            logger.close()

    elapsed_total = max(1e-6, time.perf_counter() - t_run0)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    tps_overall = round(((last_step - start_step) * tokens_per_step) / elapsed_total, 1)

    if args.bench_steps is not None:
        bench_res = {
            "mode": args.mode,
            "bench_steps": last_step,
            "tokens_per_step": tokens_per_step,
            "elapsed_s": round(elapsed_total, 2),
            "tok_per_sec": tps_overall,
            "peak_vram_gb": peak_vram_gb,
            "compile": bool(args.compile),
            "params": param_counts,
        }
        print(json.dumps(bench_res, indent=2), flush=True)
        return

    if stop_reason is None and last_step == target_steps:
        raw_model.save_pretrained(out_dir / "final_model", unplug_fact_bank=False)
        if args.mode.startswith("dualbank") or args.mode.startswith("engram"):
            raw_model.save_pretrained(out_dir / "final_model_unplugged", unplug_fact_bank=True)
        if args.cleanup_ckpts:
            import shutil

            if (out_dir / "checkpoints").exists():
                shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)

    res = {
        "mode": args.mode,
        "params": param_counts,
        "completed_steps": last_step,
        "target_steps": target_steps,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": last_step * tokens_per_step,
        "tok_per_sec": tps_overall,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(elapsed_total, 1),
        "last_val": last_val,
        "stop_reason": stop_reason,
    }
    (out_dir / "train_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
