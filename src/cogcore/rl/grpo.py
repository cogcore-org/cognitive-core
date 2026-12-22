"""WP3: Joint token + adaptive-halting GRPO trainer with Dr. GRPO fixed normalization."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.unified_env import UnifiedEnvRunner, UnifiedEpisodeItem


@dataclass(slots=True)
class GRPOConfig:
    max_steps: int = 40
    group_size: int = 4
    prompts_per_step: int = 4
    learning_rate: float = 1.0e-5
    adapter_lr_mult: float = 5.0
    weight_decay: float = 0.01
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    halt_kl_coef: float = 0.05
    adv_std_floor: float = 0.25
    entropy_coef: float = 0.005
    temperature: float = 0.8
    max_new_tokens: int = 36
    save_every_steps: int = 20
    log_every_steps: int = 5
    use_8bit_adam: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_grpo_optimizer(model: torch.nn.Module, cfg: GRPOConfig, device: torch.device) -> torch.optim.Optimizer:
    adapter_prefixes = ("loop_gates", "input_inject", "loop_norm", "loop_step_embed", "halt_norm", "halt_proj")
    base_decay, base_nodecay, adapter_decay, adapter_nodecay = [], [], [], []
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
    if cfg.use_8bit_adam and device.type == "cuda":
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(param_groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(param_groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def make_frozen_reference(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Create a lightweight BF16 (on CUDA) frozen reference copy for KL regularization."""
    ref = copy.deepcopy(model)
    ref.requires_grad_(False)
    ref.eval()
    if device.type == "cuda":
        ref.to(device=device, dtype=torch.bfloat16)
    else:
        ref.to(device=device)
    return ref


def run_grpo_training(
    model,
    ref_model,
    tokenizer,
    env_runner: UnifiedEnvRunner,
    train_items: Sequence[UnifiedEpisodeItem],
    cfg: GRPOConfig,
    checkpointer: AtomicCheckpointer,
    schedule_guard: ScheduleGuard,
    logger: MetricLogger,
    manifest: dict[str, Any],
    device: str | torch.device = "cpu",
    seed: int = 42,
    resume_from_latest: bool = True,
) -> dict[str, Any]:
    """Run joint discrete-token + stochastic-halting GRPO with Dr. GRPO fixed normalization."""
    target_device = torch.device(device)
    model.to(target_device)
    optimizer = _build_grpo_optimizer(model, cfg, target_device)

    start_step = 0
    if resume_from_latest and (latest := checkpointer.latest_checkpoint()) is not None:
        restored = checkpointer.load(latest, model=model, optimizer=optimizer, scheduler=None, map_location=target_device)
        start_step = restored["step"]

    # Build task-stratified pools so batches balance across all active RLVR tasks.
    pools: dict[str, list[UnifiedEpisodeItem]] = {}
    for it in train_items:
        pools.setdefault(it.task, []).append(it)
    rng = random.Random(seed)
    for rows in pools.values():
        rng.shuffle(rows)
    task_names = sorted(pools.keys())
    task_cursors = {t: 0 for t in task_names}
    task_rr_offset = 0

    def _sample_prompts(k: int) -> list[UnifiedEpisodeItem]:
        nonlocal task_rr_offset
        chosen: list[UnifiedEpisodeItem] = []
        for idx in range(k):
            t = task_names[(task_rr_offset + idx) % len(task_names)]
            c = task_cursors[t]
            rows = pools[t]
            chosen.append(rows[c % len(rows)])
            task_cursors[t] = (c + 1) % len(rows)
        task_rr_offset = (task_rr_offset + k) % len(task_names)
        return chosen

    use_amp = target_device.type == "cuda"
    history: list[dict[str, Any]] = []
    stop_reason: str | None = None
    last_step = start_step

    for step in range(start_step + 1, cfg.max_steps + 1):
        if schedule_guard.should_stop():
            stop_reason = schedule_guard.stop_reason()
            break

        batch_items = _sample_prompts(cfg.prompts_per_step)
        active_episodes: list[tuple[dict[str, Any], float]] = []
        step_rewards: list[float] = []
        step_correct: list[float] = []
        step_depths: list[float] = []
        step_rets: list[int] = []
        step_abstain = 0
        skipped_groups = 0
        task_pass: dict[str, list[float]] = {}

        model.eval()
        for item in batch_items:
            group_eps: list[dict[str, Any]] = []
            for _ in range(cfg.group_size):
                ep = env_runner.run_episode(
                    model,
                    tokenizer,
                    item,
                    stochastic=True,
                    device=target_device,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    use_bf16_amp=use_amp,
                    collect_replay_tensors=True,
                )
                group_eps.append(ep)
                r_tot = ep["reward"].total
                c_val = ep["reward"].correct
                step_rewards.append(r_tot)
                step_correct.append(c_val)
                step_depths.append(ep["trace"]["mean_gen_depth"])
                step_rets.append(ep["trace"]["n_retrievals"])
                if ep["trace"]["final_action"]["kind"] == "abstain":
                    step_abstain += 1
                task_pass.setdefault(item.task, []).append(c_val)

            g_rewards = [e["reward"].total for e in group_eps]
            has_success = any(
                e["reward"].correct > 0.0 or getattr(e["reward"], "doc_bonus", 0.0) > 0.0 for e in group_eps
            )
            mean_r = sum(g_rewards) / len(g_rewards)
            var_r = sum((r - mean_r) ** 2 for r in g_rewards) / len(g_rewards)
            std_r = math.sqrt(var_r)
            if not has_success or std_r < 1e-5:
                skipped_groups += 1
                continue
            denom = max(std_r, float(cfg.adv_std_floor))
            for ep, r in zip(group_eps, g_rewards):
                adv = max(-3.0, min(3.0, (r - mean_r) / denom))
                if abs(adv) > 1e-6:
                    active_episodes.append((ep, adv))

        # Fixed Dr. GRPO token normalizer across the whole step's active trajectories
        total_active_tokens = sum(t["n_tokens"] for ep, _ in active_episodes for t in ep["turns"])
        normalizer = max(1, total_active_tokens)

        optimizer.zero_grad(set_to_none=True)
        model.train()
        total_pg_loss = 0.0
        total_kl_val = 0.0
        total_ent_val = 0.0
        max_replay_delta = 0.0

        if active_episodes:
            for ep, adv in active_episodes:
                adv_t = float(adv)
                for turn in ep["turns"]:
                    gen_ids = turn["generated_ids"]
                    if not gen_ids:
                        continue
                    p_ids = turn["prompt_ids"].to(target_device)
                    t_depths = turn["token_depths"]
                    old_tok = torch.tensor(turn["old_token_logprobs"], device=target_device, dtype=torch.float32)
                    old_hlt = torch.tensor(turn["old_halt_logprobs"], device=target_device, dtype=torch.float32)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        new_tok, new_hlt, tok_ent = model.score_rollout_trajectory(
                            p_ids, gen_ids, t_depths, temperature=cfg.temperature
                        )
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        ref_tok, ref_hlt, _ = ref_model.score_rollout_trajectory(
                            p_ids, gen_ids, t_depths, temperature=cfg.temperature
                        )

                    delta_tok = float((new_tok.detach() - old_tok).abs().max().item())
                    delta_hlt = float((new_hlt.detach() - old_hlt).abs().max().item())
                    max_replay_delta = max(max_replay_delta, delta_tok, delta_hlt)

                    diff_log = (ref_tok - new_tok).clamp(-10.0, 10.0)
                    kl_tok = torch.exp(diff_log) - diff_log - 1.0
                    diff_hlt = (ref_hlt - new_hlt).clamp(-8.0, 8.0)
                    kl_hlt = torch.exp(diff_hlt) - diff_hlt - 1.0
                    log_ratio = ((new_tok - old_tok) + (new_hlt - old_hlt)).clamp(-5.0, 5.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                    pg = -torch.min(surr1, surr2)

                    turn_loss = (
                        pg + cfg.kl_coef * kl_tok + cfg.halt_kl_coef * kl_hlt - cfg.entropy_coef * tok_ent
                    ).sum() / float(normalizer)
                    turn_loss.backward()

                    total_pg_loss += float(pg.detach().sum().item()) / float(normalizer)
                    total_kl_val += float(kl_tok.detach().sum().item()) / float(normalizer)
                    total_ent_val += float(tok_ent.detach().sum().item()) / float(normalizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        last_step = step
        n_eps = max(1, len(step_rewards))
        row_stats = {
            "step": step,
            "mean_reward": round(sum(step_rewards) / n_eps, 4),
            "pass_rate": round(sum(step_correct) / n_eps, 4),
            "skipped_group_frac": round(skipped_groups / float(max(1, len(batch_items))), 4),
            "mean_gen_depth": round(sum(step_depths) / n_eps, 4),
            "mean_retrievals": round(sum(step_rets) / n_eps, 4),
            "abstain_rate": round(step_abstain / n_eps, 4),
            "pg_loss": round(total_pg_loss, 5),
            "kl": round(total_kl_val, 5),
            "entropy": round(total_ent_val, 4),
            "max_replay_delta": round(max_replay_delta, 5),
            "per_task_pass": {t: round(sum(v) / len(v), 4) for t, v in sorted(task_pass.items())},
        }
        history.append(row_stats)

        if step % cfg.log_every_steps == 0 or step == cfg.max_steps:
            flat_log = {k: v for k, v in row_stats.items() if k not in {"step", "per_task_pass"}}
            for t_name, p_val in row_stats["per_task_pass"].items():
                flat_log[f"pass_{t_name}"] = p_val
            logger.log(step, flat_log, prefix="wp3")

        if step % cfg.save_every_steps == 0 or step == cfg.max_steps or schedule_guard.should_stop():
            checkpointer.save(
                step=step,
                model=model,
                optimizer=optimizer,
                scheduler=None,
                data_cursor=step,
                metrics={
                    "mean_reward": row_stats["mean_reward"],
                    "pass_rate": row_stats["pass_rate"],
                    "mean_gen_depth": row_stats["mean_gen_depth"],
                },
                manifest=manifest,
                metric_key="mean_reward",
                higher_is_better=True,
            )
            if schedule_guard.should_stop():
                stop_reason = schedule_guard.stop_reason()
                break

    return {
        "completed_steps": last_step,
        "stop_reason": stop_reason,
        "history": history,
        "final_stats": history[-1] if history else {},
    }
