"""Resumable post-pruning healing SFT loop (WP1)."""

from __future__ import annotations

import gc
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.schedule import ScheduleGuard


@dataclass
class HealConfig:
    max_steps: int = 200
    batch_size: int = 4
    grad_accum_steps: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 20
    max_length: int = 512
    save_every_steps: int = 50
    log_every_steps: int = 10
    use_8bit_adam: bool = False
    gradient_checkpointing: bool = False
    kl_weight: float = 0.0
    kl_temperature: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_optimizer(model: nn.Module, cfg: HealConfig, device: torch.device) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.use_8bit_adam and device.type == "cuda":
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def _build_cosine_scheduler(optimizer: torch.optim.Optimizer, cfg: HealConfig):
    def _lr_lambda(step: int) -> float:
        if step < cfg.warmup_steps:
            return float(step + 1) / float(max(1, cfg.warmup_steps))
        progress = float(step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _collate_texts(
    tokenizer,
    texts: Sequence[str] | Sequence[tuple[str, str]] | Sequence[list[str]],
    cursor: int,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    n = len(texts)
    selected = [texts[(cursor + i) % n] for i in range(batch_size)]
    next_cursor = (cursor + batch_size) % n

    if isinstance(selected[0], (tuple, list)):
        pad_id = getattr(tokenizer, "pad_token_id", 0)
        if pad_id is None:
            pad_id = 0
        eos_id = getattr(tokenizer, "eos_token_id", None)
        seq_ids: list[list[int]] = []
        seq_labels: list[list[int]] = []
        for item in selected:
            prompt, completion = str(item[0]), str(item[1])
            p_ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
            c_ids = tokenizer(completion, add_special_tokens=False, truncation=False)["input_ids"]
            if eos_id is not None:
                c_ids = list(c_ids) + [int(eos_id)]
            if len(c_ids) >= max_length:
                c_ids = c_ids[:max_length]
                p_ids = []
            elif len(p_ids) + len(c_ids) > max_length:
                keep_p = max_length - len(c_ids)
                p_ids = p_ids[-keep_p:] if keep_p > 0 else []
            seq_ids.append(list(p_ids) + list(c_ids))
            seq_labels.append([-100] * len(p_ids) + list(c_ids))

        width = max(len(s) for s in seq_ids)
        input_ids = torch.full((len(seq_ids), width), int(pad_id), dtype=torch.long)
        attention_mask = torch.zeros((len(seq_ids), width), dtype=torch.long)
        labels = torch.full((len(seq_ids), width), -100, dtype=torch.long)
        for row_idx, (ids, lbls) in enumerate(zip(seq_ids, seq_labels)):
            length = len(ids)
            input_ids[row_idx, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row_idx, :length] = 1
            labels[row_idx, :length] = torch.tensor(lbls, dtype=torch.long)
        return {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "labels": labels.to(device),
        }, next_cursor

    enc = tokenizer(
        [str(x) for x in selected],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}, next_cursor


def run_healing_sft(
    model: nn.Module,
    tokenizer,
    train_texts: Sequence[str],
    cfg: HealConfig,
    checkpointer: AtomicCheckpointer,
    schedule_guard: ScheduleGuard,
    logger: MetricLogger,
    manifest: dict[str, Any],
    device: str | torch.device = "cpu",
    resume_from_latest: bool = True,
    teacher_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Run resumable, schedule-guarded healing SFT (with optional forward-KL teacher distillation)."""
    if not train_texts:
        raise ValueError("train_texts must be non-empty.")

    target_device = torch.device(device)
    model.to(target_device)
    if cfg.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    use_kl = teacher_model is not None and cfg.kl_weight > 0.0
    if use_kl:
        assert teacher_model is not None
        teacher_model.requires_grad_(False)
        teacher_model.eval()
        if not getattr(teacher_model, "is_loaded_in_4bit", False) and not getattr(teacher_model, "is_loaded_in_8bit", False):
            if target_device.type == "cuda":
                teacher_model.to(device=target_device, dtype=torch.bfloat16)
            else:
                teacher_model.to(device=target_device)

    optimizer = _build_optimizer(model, cfg, target_device)
    scheduler = _build_cosine_scheduler(optimizer, cfg)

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
    kl_losses: list[float] = []
    stop_reason: str | None = None
    last_step = start_step
    can_mask_hidden = (
        use_kl
        and hasattr(model, "model")
        and hasattr(model, "lm_head")
        and hasattr(teacher_model, "model")
        and hasattr(teacher_model, "lm_head")
    )

    for step in range(start_step + 1, cfg.max_steps + 1):
        if schedule_guard.should_stop():
            stop_reason = schedule_guard.stop_reason()
            break

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_kl = 0.0
        use_amp = target_device.type == "cuda"
        for _ in range(cfg.grad_accum_steps):
            batch, data_cursor = _collate_texts(
                tokenizer, train_texts, data_cursor, cfg.batch_size, cfg.max_length, target_device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                shift_labels = batch["labels"][:, 1:].contiguous()
                mask = shift_labels != -100
                already_backwarded = False
                if can_mask_hidden and mask.any():
                    assert teacher_model is not None
                    h_s = model.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        use_cache=False,
                    ).last_hidden_state[:, :-1, :]
                    h_s_valid = h_s[mask]
                    y_valid = shift_labels[mask]
                    with torch.no_grad():
                        h_t = teacher_model.model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            use_cache=False,
                        ).last_hidden_state[:, :-1, :]
                        h_t_valid = h_t[mask]
                    n_val = int(y_valid.numel())
                    h_s_det = h_s_valid.detach().requires_grad_(True)
                    ce_accum = 0.0
                    kl_accum = 0.0
                    # Chunked backward over 64 tokens prevents keeping multiple [chunk, vocab_size] graphs in VRAM!
                    for c0 in range(0, n_val, 64):
                        c1 = min(n_val, c0 + 64)
                        s_log = model.lm_head(h_s_det[c0:c1]).float()
                        with torch.no_grad():
                            t_log = teacher_model.lm_head(h_t_valid[c0:c1]).float()
                        c_ce_sum = torch.nn.functional.cross_entropy(s_log, y_valid[c0:c1], reduction="sum")
                        c_kl_sum = torch.nn.functional.kl_div(
                            torch.nn.functional.log_softmax(s_log / cfg.kl_temperature, dim=-1),
                            torch.nn.functional.softmax(t_log / cfg.kl_temperature, dim=-1),
                            reduction="sum",
                        ) * (cfg.kl_temperature ** 2)
                        c_loss = (cfg.kl_weight * c_kl_sum + (1.0 - cfg.kl_weight) * c_ce_sum) / float(n_val * cfg.grad_accum_steps)
                        c_loss.backward()
                        ce_accum += float(c_ce_sum.detach().item())
                        kl_accum += float(c_kl_sum.detach().item())
                        del s_log, t_log, c_ce_sum, c_kl_sum, c_loss
                    assert h_s_det.grad is not None
                    h_s_valid.backward(h_s_det.grad)
                    already_backwarded = True
                    ce_mean_val = ce_accum / float(n_val)
                    kl_mean_val = kl_accum / float(n_val)
                    step_loss += (cfg.kl_weight * kl_mean_val + (1.0 - cfg.kl_weight) * ce_mean_val) / float(cfg.grad_accum_steps)
                    step_kl += kl_mean_val / float(cfg.grad_accum_steps)
                    del h_s, h_s_valid, h_s_det, h_t, h_t_valid
                else:
                    out = model(**batch)
                    raw_loss = out.loss
                    if use_kl and mask.any():
                        assert teacher_model is not None
                        with torch.no_grad():
                            t_out = teacher_model(
                                input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                            )
                            teacher_logits = t_out.logits[:, :-1, :]
                        student_logits = out.logits[:, :-1, :]
                        s_sel = student_logits[mask].float() / cfg.kl_temperature
                        t_sel = teacher_logits[mask].float() / cfg.kl_temperature
                        kl_val = torch.nn.functional.kl_div(
                            torch.nn.functional.log_softmax(s_sel, dim=-1),
                            torch.nn.functional.softmax(t_sel, dim=-1),
                            reduction="batchmean",
                        ) * (cfg.kl_temperature ** 2)
                        raw_loss = cfg.kl_weight * kl_val + (1.0 - cfg.kl_weight) * out.loss
                        step_kl += float(kl_val.detach().cpu().item()) / float(cfg.grad_accum_steps)
                    loss = raw_loss / float(cfg.grad_accum_steps)
            if not already_backwarded:
                loss.backward()
                step_loss += float(loss.detach().cpu().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_step = step
        losses.append(step_loss)
        if use_kl:
            kl_losses.append(step_kl)

        if step % cfg.log_every_steps == 0 or step == cfg.max_steps:
            log_metrics = {"train_loss": step_loss, "lr": float(scheduler.get_last_lr()[0])}
            if use_kl:
                log_metrics["kl_loss"] = step_kl
            logger.log(step, log_metrics, prefix="heal")

        if step % cfg.save_every_steps == 0 or step == cfg.max_steps or schedule_guard.should_stop():
            ckpt_metrics = {"train_loss": step_loss}
            if use_kl:
                ckpt_metrics["kl_loss"] = step_kl
            checkpointer.save(
                step=step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                data_cursor=data_cursor,
                metrics=ckpt_metrics,
                manifest=manifest,
                metric_key="train_loss",
                higher_is_better=False,
            )
            if schedule_guard.should_stop():
                stop_reason = schedule_guard.stop_reason()
                break

    del optimizer, scheduler
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "completed_steps": last_step,
        "data_cursor": data_cursor,
        "losses": losses,
        "stopped_early": stop_reason is not None,
        "stop_reason": stop_reason,
    }
    if use_kl:
        res["kl_losses"] = kl_losses
    return res


def run_cached_kl_healing(
    model: nn.Module,
    cached_logits_dir: Path | str,
    cfg: HealConfig,
    checkpointer: AtomicCheckpointer,
    schedule_guard: ScheduleGuard,
    logger: MetricLogger,
    manifest: dict[str, Any],
    device: str | torch.device = "cpu",
    resume_from_latest: bool = True,
    lora_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Run schedule-guarded healing SFT + Forward-KL using precomputed top-K teacher logit shards."""
    shards_dir = Path(cached_logits_dir).expanduser()
    shard_paths = sorted(shards_dir.glob("shard_*.pt"))
    if not shard_paths:
        raise FileNotFoundError(f"No shard_*.pt files found under {shards_dir}")

    target_device = torch.device(device)
    model.to(target_device)
    if cfg.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    tot_params = sum(p.numel() for p in model.parameters())
    tr_params = sum(p.numel() for _, p in trainable_params)
    lightweight_ckpt = lora_ckpt_path is not None and tr_params <= max(1, int(0.25 * tot_params))

    optimizer = _build_optimizer(model, cfg, target_device)
    scheduler = _build_cosine_scheduler(optimizer, cfg)

    start_step = 0
    global_idx = 0
    if resume_from_latest:
        if lightweight_ckpt and lora_ckpt_path is not None and lora_ckpt_path.exists():
            ckpt_obj = torch.load(str(lora_ckpt_path), map_location="cpu", weights_only=False)
            p_map = dict(trainable_params)
            for k, v in ckpt_obj.get("trainable_state", {}).items():
                if k in p_map:
                    p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
            optimizer.load_state_dict(ckpt_obj["optimizer"])
            scheduler.load_state_dict(ckpt_obj["scheduler"])
            start_step = int(ckpt_obj.get("step", 0))
            global_idx = int(ckpt_obj.get("data_cursor", 0))
        elif not lightweight_ckpt and (latest := checkpointer.latest_checkpoint()) is not None:
            restored = checkpointer.load(
                latest, model=model, optimizer=optimizer, scheduler=scheduler, map_location=target_device
            )
            start_step = restored["step"]
            global_idx = restored["data_cursor"]

    shard_lens: list[int] = []
    for sp in shard_paths:
        rows_s = torch.load(str(sp), map_location="cpu", weights_only=True)
        shard_lens.append(len(rows_s))
        del rows_s
    total_seqs = sum(shard_lens)
    if total_seqs == 0:
        raise ValueError(f"Cached logit shards in {shards_dir} contain 0 sequences.")

    # Precompute cumulative offsets for O(1) shard lookup
    cum_offsets: list[int] = []
    acc = 0
    for ln_s in shard_lens:
        cum_offsets.append(acc)
        acc += ln_s

    loaded_shard_idx = -1
    loaded_shard: list[dict[str, torch.Tensor]] = []

    def _get_seq(seq_idx: int) -> dict[str, torch.Tensor]:
        nonlocal loaded_shard_idx, loaded_shard
        pos = seq_idx % total_seqs
        # Locate shard matching pos
        s_idx = 0
        for i in range(len(cum_offsets) - 1, -1, -1):
            if pos >= cum_offsets[i]:
                s_idx = i
                break
        if s_idx != loaded_shard_idx:
            loaded_shard = torch.load(str(shard_paths[s_idx]), map_location="cpu", weights_only=True)
            loaded_shard_idx = s_idx
        return loaded_shard[pos - cum_offsets[s_idx]]

    backbone = getattr(model, "model", model)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("Cached KL healing requires model.lm_head.")

    model.train()
    losses: list[float] = []
    kl_losses: list[float] = []
    stop_reason: str | None = None
    last_step = start_step
    use_amp = target_device.type == "cuda"
    temp = float(cfg.kl_temperature)

    for step in range(start_step + 1, cfg.max_steps + 1):
        if schedule_guard.should_stop():
            stop_reason = schedule_guard.stop_reason()
            break

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_kl = 0.0
        eff_micros = cfg.grad_accum_steps * max(1, cfg.batch_size)
        for _ in range(eff_micros):
            rec = _get_seq(global_idx)
            global_idx = (global_idx + 1) % total_seqs
            input_ids = rec["input_ids"].unsqueeze(0).to(device=target_device, dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            labels = rec["labels"].to(device=target_device, dtype=torch.long)
            shift_labels = labels[1:].contiguous()
            mask = shift_labels != -100
            if not mask.any():
                continue

            top_idx = rec["top_idx"].to(device=target_device, dtype=torch.long)
            top_logp = rec["top_logp"].to(device=target_device)
            y_valid = shift_labels[mask]
            n_val = int(y_valid.numel())
            if int(top_idx.shape[0]) != n_val:
                n_val = min(n_val, int(top_idx.shape[0]))
                top_idx = top_idx[:n_val]
                top_logp = top_logp[:n_val]
                y_valid = y_valid[:n_val]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h_s = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state[0, :-1, :]
                h_s_valid = h_s[mask][:n_val]

            h_s_det = h_s_valid.detach().requires_grad_(True)
            ce_accum = 0.0
            kl_accum = 0.0
            for c0 in range(0, n_val, 64):
                c1 = min(n_val, c0 + 64)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    s_logits = lm_head(h_s_det[c0:c1]).float()
                s_logp_t = F.log_softmax(s_logits / temp, dim=-1)
                s_logp_k = s_logp_t.gather(-1, top_idx[c0:c1])
                t_scaled = top_logp[c0:c1].float() / temp
                t_probs = F.softmax(t_scaled, dim=-1)
                t_logp_norm = F.log_softmax(t_scaled, dim=-1)
                c_kl_sum = (t_probs * (t_logp_norm - s_logp_k)).sum() * (temp ** 2)
                c_ce_sum = F.cross_entropy(s_logits, y_valid[c0:c1], reduction="sum")
                c_loss = (cfg.kl_weight * c_kl_sum + (1.0 - cfg.kl_weight) * c_ce_sum) / float(n_val * eff_micros)
                c_loss.backward()
                ce_accum += float(c_ce_sum.detach().item())
                kl_accum += float(c_kl_sum.detach().item())
                del s_logits, s_logp_t, s_logp_k, t_scaled, t_probs, t_logp_norm, c_kl_sum, c_ce_sum, c_loss
            assert h_s_det.grad is not None
            h_s_valid.backward(h_s_det.grad)
            ce_mean = ce_accum / float(n_val)
            kl_mean = kl_accum / float(n_val)
            step_loss += (cfg.kl_weight * kl_mean + (1.0 - cfg.kl_weight) * ce_mean) / float(eff_micros)
            step_kl += kl_mean / float(eff_micros)
            del h_s, h_s_valid, h_s_det, input_ids, attention_mask, labels, shift_labels, top_idx, top_logp

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_params], 1.0)
        optimizer.step()
        scheduler.step()
        last_step = step
        losses.append(step_loss)
        kl_losses.append(step_kl)

        if step % cfg.log_every_steps == 0 or step == cfg.max_steps:
            logger.log(step, {"train_loss": step_loss, "lr": float(scheduler.get_last_lr()[0]), "kl_loss": step_kl}, prefix="heal")

        if step % cfg.save_every_steps == 0 or step == cfg.max_steps or schedule_guard.should_stop():
            if lightweight_ckpt and lora_ckpt_path is not None:
                tmp_ckpt = lora_ckpt_path.with_suffix(".tmp")
                torch.save(
                    {
                        "step": step,
                        "data_cursor": global_idx,
                        "trainable_state": {k: v.detach().cpu().clone() for k, v in trainable_params},
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    str(tmp_ckpt),
                )
                tmp_ckpt.replace(lora_ckpt_path)
            elif not lightweight_ckpt:
                checkpointer.save(
                    step=step,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    data_cursor=global_idx,
                    metrics={"train_loss": step_loss, "kl_loss": step_kl},
                    manifest=manifest,
                    metric_key="train_loss",
                    higher_is_better=False,
                )
            if schedule_guard.should_stop():
                stop_reason = schedule_guard.stop_reason()
                break

    del optimizer, scheduler, loaded_shard
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "completed_steps": last_step,
        "data_cursor": global_idx,
        "losses": losses,
        "kl_losses": kl_losses,
        "stopped_early": stop_reason is not None,
        "stop_reason": stop_reason,
    }
