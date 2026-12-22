"""Resumable, schedule-guarded trainer for WP2 Recurrent-Depth models."""

from __future__ import annotations

import gc
import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.schedule import ScheduleGuard
from cogcore.pruning.healing import _collate_texts


@dataclass
class WP2TrainConfig:
    max_steps: int = 600
    batch_size: int = 4
    grad_accum_steps: int = 4
    learning_rate: float = 3e-5
    adapter_lr_mult: float = 10.0
    weight_decay: float = 0.01
    warmup_steps: int = 30
    max_length: int = 384
    save_every_steps: int = 150
    log_every_steps: int = 20
    use_8bit_adam: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _collate_wp2_batch(
    tokenizer,
    train_pairs: Sequence[tuple[Any, ...]],
    cursor: int,
    batch_size: int,
    max_length: int,
    max_loops: int,
    device: torch.device,
    include_loop_labels: bool,
) -> tuple[dict[str, torch.Tensor], int]:
    batch, next_cursor = _collate_texts(tokenizer, train_pairs, cursor, batch_size, max_length, device)
    if not include_loop_labels:
        return batch, next_cursor

    n = len(train_pairs)
    selected = [train_pairs[(cursor + i) % n] for i in range(batch_size)]
    if not any(isinstance(item, (tuple, list)) and len(item) >= 3 and item[2] for item in selected):
        return batch, next_cursor

    eos_id = getattr(tokenizer, "eos_token_id", None)
    labels_cpu = batch["labels"].cpu()
    loop_labels = torch.full((batch_size, max_loops, labels_cpu.shape[1]), -100, dtype=torch.long)

    for row_idx, item in enumerate(selected):
        row_lbl = labels_cpu[row_idx]
        valid_pos = (row_lbl != -100).nonzero(as_tuple=False).flatten()
        if isinstance(item, (tuple, list)) and len(item) >= 3 and item[2] and valid_pos.numel() > 0:
            comp_start = int(valid_pos[0].item())
            comp_len = int(valid_pos.numel())
            loop_comps = item[2]
            for t_idx in range(max_loops):
                lc_text = str(loop_comps[min(t_idx, len(loop_comps) - 1)])
                lc_ids = list(tokenizer(lc_text, add_special_tokens=False, truncation=False)["input_ids"])
                if eos_id is not None:
                    lc_ids.append(int(eos_id))
                if len(lc_ids) >= max_length:
                    lc_ids = lc_ids[:max_length]
                if len(lc_ids) == comp_len:
                    loop_labels[row_idx, t_idx, comp_start : comp_start + comp_len] = torch.tensor(
                        lc_ids, dtype=torch.long
                    )
                else:
                    loop_labels[row_idx, t_idx] = row_lbl
        else:
            for t_idx in range(max_loops):
                loop_labels[row_idx, t_idx] = row_lbl

    batch["loop_labels"] = loop_labels.to(device)
    return batch, next_cursor


def run_wp2_training(
    model: torch.nn.Module,
    tokenizer,
    train_pairs: Sequence[tuple[Any, ...]],
    cfg: WP2TrainConfig,
    checkpointer: AtomicCheckpointer,
    schedule_guard: ScheduleGuard,
    logger: MetricLogger,
    manifest: dict[str, Any],
    device: str | torch.device = "cpu",
    fixed_loops: int | None = None,
    resume_from_latest: bool = True,
) -> dict[str, Any]:
    """Train RecurrentDepthCausalLM (or dense control with fixed_loops=1) cleanly."""
    target_device = torch.device(device)
    model.to(target_device)

    adapter_prefixes = ("loop_gates", "input_inject", "loop_norm", "loop_step_embed", "halt_norm", "halt_proj")
    base_decay: list[torch.nn.Parameter] = []
    base_nodecay: list[torch.nn.Parameter] = []
    adapter_decay: list[torch.nn.Parameter] = []
    adapter_nodecay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_adapter = any(name == pref or name.startswith(f"{pref}.") for pref in adapter_prefixes)
        no_decay = name == "loop_gates" or name.endswith(".bias") or "norm" in name or p.ndim < 2
        if is_adapter:
            (adapter_nodecay if no_decay else adapter_decay).append(p)
        else:
            (base_nodecay if no_decay else base_decay).append(p)

    adapter_lr = cfg.learning_rate * cfg.adapter_lr_mult
    raw_groups = [
        {"params": base_decay, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
        {"params": base_nodecay, "lr": cfg.learning_rate, "weight_decay": 0.0},
        {"params": adapter_decay, "lr": adapter_lr, "weight_decay": cfg.weight_decay},
        {"params": adapter_nodecay, "lr": adapter_lr, "weight_decay": 0.0},
    ]
    param_groups = [g for g in raw_groups if g["params"]]
    if cfg.use_8bit_adam and target_device.type == "cuda":
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(param_groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    def _lr_lambda(step: int) -> float:
        if step < cfg.warmup_steps:
            return float(step + 1) / float(max(1, cfg.warmup_steps))
        prog = min(1.0, max(0.0, float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps))))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    start_step = 0
    data_cursor = 0
    if resume_from_latest and (latest := checkpointer.latest_checkpoint()) is not None:
        restored = checkpointer.load(
            latest, model=model, optimizer=optimizer, scheduler=scheduler, map_location=target_device
        )
        start_step = restored["step"]
        data_cursor = restored["data_cursor"]

    model.train()
    losses: list[float] = []
    last_stats: dict[str, Any] = {}
    stop_reason: str | None = None
    last_step = start_step
    use_amp = target_device.type == "cuda"
    max_loops = int(getattr(getattr(model, "rcfg", None), "max_loops", 4))

    for step in range(start_step + 1, cfg.max_steps + 1):
        if schedule_guard.should_stop():
            stop_reason = schedule_guard.stop_reason()
            break

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            batch, data_cursor = _collate_wp2_batch(
                tokenizer,
                train_pairs,
                data_cursor,
                cfg.batch_size,
                cfg.max_length,
                max_loops,
                target_device,
                include_loop_labels=(fixed_loops is None),
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    loop_labels=batch.get("loop_labels"),
                    num_loops=fixed_loops,
                )
                loss = out["loss"] / float(cfg.grad_accum_steps)
            loss.backward()
            step_loss += float(loss.detach().cpu().item())
            ce_loops = [round(float(x), 4) for x in out.get("ce_per_loop", [])]
            last_stats = {
                "expected_ce": out["expected_ce"],
                "ce_per_loop": ce_loops,
                "mean_depth": out["mean_depth"],
                "answer_mean_depth": out["answer_mean_depth"],
                "prompt_mean_depth": out["prompt_mean_depth"],
                "halt_entropy": out["halt_entropy"],
            }
            if "pls_ce" in out:
                last_stats["pls_ce"] = out["pls_ce"]

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_step = step
        losses.append(step_loss)

        if step % cfg.log_every_steps == 0 or step == cfg.max_steps:
            scalar_stats = {k: v for k, v in last_stats.items() if k != "ce_per_loop"}
            for i, ce_val in enumerate(last_stats.get("ce_per_loop", []), start=1):
                scalar_stats[f"ce_loop_{i}"] = ce_val
            logger.log(
                step,
                {"loss": step_loss, "lr": float(scheduler.get_last_lr()[0]), **scalar_stats},
                prefix="wp2",
            )

        if step % cfg.save_every_steps == 0 or step == cfg.max_steps or schedule_guard.should_stop():
            checkpointer.save(
                step=step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                data_cursor=data_cursor,
                metrics={"loss": step_loss, **last_stats},
                manifest=manifest,
                metric_key="expected_ce",
                higher_is_better=False,
            )
            if schedule_guard.should_stop():
                stop_reason = schedule_guard.stop_reason()
                break

    del optimizer, scheduler
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "completed_steps": last_step,
        "data_cursor": data_cursor,
        "losses": losses,
        "last_stats": last_stats,
        "stopped_early": stop_reason is not None,
        "stop_reason": stop_reason,
    }
