"""Tests for atomic checkpointing, disk hygiene, ScheduleGuard, and exact resume determinism."""

from datetime import datetime, timedelta
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.pruning.healing import HealConfig, run_healing_sft


class _TinyTok:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, texts, return_tensors=None, padding=True, truncation=True, max_length=32, **_kwargs):
        if isinstance(texts, str):
            return {"input_ids": [1 + (ord(c) % 120) for c in texts[:max_length]]}
        rows = [[1 + (ord(c) % 120) for c in t[:max_length]] for t in texts]
        width = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[i, : len(r)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def _make_tiny_model() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    return Qwen3ForCausalLM(cfg)


def test_atomic_checkpointer_retention_and_schedule_guard(tmp_path: Path) -> None:
    model = _make_tiny_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt = AtomicCheckpointer(tmp_path / "ckpts", keep_last=2, keep_best=2)

    for step, loss in [(1, 3.0), (2, 2.0), (3, 1.0), (4, 2.5)]:
        ckpt.save(
            step=step,
            model=model,
            optimizer=opt,
            scheduler=None,
            data_cursor=step * 2,
            metrics={"train_loss": loss},
            manifest={"step": step},
            metric_key="train_loss",
            higher_is_better=False,
        )

    step_dirs = sorted(p.name for p in (tmp_path / "ckpts").iterdir() if p.name.startswith("step_"))
    best_dirs = sorted(p.name for p in (tmp_path / "ckpts" / "best").iterdir() if p.name.startswith("best_step_"))
    assert step_dirs == ["step_000003", "step_000004"]
    assert best_dirs == ["best_step_000002", "best_step_000003"]

    # ScheduleGuard wall clock and local deadline triggers
    now_values = [
        datetime(2026, 11, 23, 18, 44, 0),  # __init__ start_local
        datetime(2026, 11, 23, 18, 44, 30), # first check: before 18:45
        datetime(2026, 11, 23, 18, 45, 5),  # second check: past 18:45
    ]
    idx = {"i": 0}

    def _fake_now():
        val = now_values[min(idx["i"], len(now_values) - 1)]
        idx["i"] += 1
        return val

    guard = ScheduleGuard(max_wall_minutes=None, stop_before_local="18:45", now_fn=_fake_now)
    assert not guard.should_stop()
    assert guard.should_stop()
    assert guard.stop_reason() == "stop_before_local:18:45"

    t = {"m": 0.0}
    wall_guard = ScheduleGuard(max_wall_minutes=5.0, mono_fn=lambda: t["m"])
    assert not wall_guard.should_stop()
    t["m"] = 301.0
    assert wall_guard.should_stop()
    assert wall_guard.stop_reason() == "max_wall_minutes:5.0"


def test_exact_resume_determinism(tmp_path: Path) -> None:
    texts = [f"Sample trajectory number {i} for healing SFT." for i in range(10)]
    tok = _TinyTok()

    # Run 1: uninterrupted 6 steps
    seed_everything(123)
    m_full = _make_tiny_model()
    ckpt_full = AtomicCheckpointer(tmp_path / "full_ckpts", keep_last=2, keep_best=1)
    log_full = MetricLogger(tmp_path / "full_logs", use_tensorboard=False)
    res_full = run_healing_sft(
        model=m_full,
        tokenizer=tok,
        train_texts=texts,
        cfg=HealConfig(max_steps=6, batch_size=2, save_every_steps=6, log_every_steps=1, warmup_steps=2),
        checkpointer=ckpt_full,
        schedule_guard=ScheduleGuard(),
        logger=log_full,
        manifest={"run": "full"},
        device="cpu",
        resume_from_latest=False,
    )
    log_full.close()

    # Run 2: same 6-step schedule stopped after 3 steps by ScheduleGuard -> reload -> remaining 3 steps
    seed_everything(123)
    m_part = _make_tiny_model()
    ckpt_split = AtomicCheckpointer(tmp_path / "split_ckpts", keep_last=2, keep_best=1)
    log_split = MetricLogger(tmp_path / "split_logs", use_tensorboard=False)

    # Trigger ScheduleGuard right after step 3 saves (checks happen at start and end of each step).
    mono_ticks = iter([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 999.0])
    stop_at_3_guard = ScheduleGuard(max_wall_minutes=5.0, mono_fn=lambda: next(mono_ticks, 999.0))
    res_part1 = run_healing_sft(
        model=m_part,
        tokenizer=tok,
        train_texts=texts,
        cfg=HealConfig(max_steps=6, batch_size=2, save_every_steps=3, log_every_steps=1, warmup_steps=2),
        checkpointer=ckpt_split,
        schedule_guard=stop_at_3_guard,
        logger=log_split,
        manifest={"run": "part1"},
        device="cpu",
        resume_from_latest=False,
    )
    assert res_part1["completed_steps"] == 3
    assert res_part1["stopped_early"] is True

    m_resumed = _make_tiny_model()
    res_part2 = run_healing_sft(
        model=m_resumed,
        tokenizer=tok,
        train_texts=texts,
        cfg=HealConfig(max_steps=6, batch_size=2, save_every_steps=3, log_every_steps=1, warmup_steps=2),
        checkpointer=ckpt_split,
        schedule_guard=ScheduleGuard(),
        logger=log_split,
        manifest={"run": "part2"},
        device="cpu",
        resume_from_latest=True,
    )
    log_split.close()

    combined_losses = res_part1["losses"] + res_part2["losses"]
    assert len(combined_losses) == len(res_full["losses"]) == 6
    for l1, l2 in zip(res_full["losses"], combined_losses):
        assert abs(l1 - l2) < 1e-6

    for (n1, p1), (n2, p2) in zip(m_full.state_dict().items(), m_resumed.state_dict().items()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6), f"Mismatch in {n1}"


def test_pair_prompt_masked_healing_runs_cleanly(tmp_path: Path) -> None:
    seed_everything(7)
    m = _make_tiny_model()
    tok = _TinyTok()
    pairs = [(f"Question {i}\nAction:", f" <answer>Ans{i}</answer>") for i in range(6)]
    ckpt = AtomicCheckpointer(tmp_path / "pair_ckpts", keep_last=1, keep_best=1)
    logger = MetricLogger(tmp_path / "pair_logs", use_tensorboard=False)
    out = run_healing_sft(
        model=m,
        tokenizer=tok,
        train_texts=pairs,
        cfg=HealConfig(max_steps=3, batch_size=2, save_every_steps=3, log_every_steps=1, warmup_steps=1, max_length=64),
        checkpointer=ckpt,
        schedule_guard=ScheduleGuard(),
        logger=logger,
        manifest={"run": "pairs"},
        device="cpu",
        resume_from_latest=False,
    )
    logger.close()
    assert out["completed_steps"] == 3
    assert all(torch.isfinite(torch.tensor(loss)) for loss in out["losses"])
