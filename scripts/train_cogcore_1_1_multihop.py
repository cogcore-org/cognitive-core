#!/usr/bin/env python3
"""Train CogCore-1.1: Cartridge-native multi-hop CPU via Search-R1 masked SFT + AWA-RL/ZeroSearch GRPO.

Features:
  - Stage 1: Search-R1 retrieved-token masked cold-start SFT (loss=0 on prompt & <result>...</result>).
  - Stage 2: Multi-turn GRPO against ephemeral :memory: SQLite FTS5 EpisodeCartridge with:
      * ZeroSearch progressive distractor curriculum
      * AWA-RL annealed courage_factor for calibrated abstention
      * Heavy (-1.5) counterfactual old-prior override penalty
      * Dr. GRPO fixed denominator + KL anchor via set_lora_enabled(model, False) (zero extra ref VRAM)
  - Atomic resumable checkpoints + SIGINT/SIGTERM / --stop-before-local / --max-wall-minutes via ScheduleGuard.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.multihop_cartridge import (
    EpisodeCartridge,
    build_search_r1_loss_mask,
    compute_ra_f1,
    extract_last_search_query,
    grade_multihop_episode,
)
from cogcore.pruning.lora import LoRALinear, inject_lora_layers, merge_lora_layers, set_lora_enabled

_SYSTEM_PROMPT = (
    "You are Cognitive Core, a bookless reasoning engine paired with a swappable external knowledge cartridge. "
    "You do NOT rely on memorized encyclopedic trivia. "
    "For factual or multi-hop questions, emit <think>...</think> followed by <search>short focused query</search> "
    "to look up evidence from the cartridge; after receiving <result>...</result>, you may search again for missing hops. "
    "When ready, emit <answer>concise answer</answer>. If required evidence is missing from the cartridge, "
    "emit <answer>Insufficient evidence to answer.</answer>. For pure arithmetic/logic questions with no external facts needed, "
    "reason inside <think>...</think> and emit <answer>final value</answer> directly without searching."
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def render_episode_prompt(tok: Any, question: str) -> str:
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{_SYSTEM_PROMPT}\n\nUser: {question}\nAssistant: "


def apply_search_r1_label_mask(
    input_ids: Sequence[int],
    full_text: str,
    offsets: Sequence[tuple[int, int]],
    prompt_end_char: int,
) -> list[int]:
    """Return causal LM labels with -100 on prompt prefix and <result>...</result> spans."""
    mask = build_search_r1_loss_mask(full_text, offsets, prompt_end_char=prompt_end_char)
    return [int(tid) if m == 1 else -100 for tid, m in zip(input_ids, mask)]


def compute_dr_grpo_advantages(rewards: Sequence[float], adv_std_floor: float = 0.25) -> list[float]:
    """Dr. GRPO group-relative advantages with fixed floor to avoid blowing up near-tie groups."""
    if not rewards:
        return []
    n = len(rewards)
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < 1e-8:
        return [0.0 for _ in rewards]
    denom = max(std_r, float(adv_std_floor))
    return [(r - mean_r) / denom for r in rewards]


def select_curriculum_passages(
    passages: Sequence[dict[str, Any]],
    *,
    progress: float,
    rng: random.Random,
    min_distractors: int = 2,
) -> list[dict[str, Any]]:
    """ZeroSearch-style distractor curriculum: ramp number of passages from compact to full."""
    items = list(passages)
    if len(items) <= min_distractors:
        return items
    frac = max(0.0, min(1.0, float(progress)))
    if frac >= 0.85:
        return items
    # Retain first items (often gold/relevant in mixed lists) + ramped slice of remaining distractors
    keep_n = max(min_distractors, int(round(min_distractors + (len(items) - min_distractors) * (0.4 + 0.6 * frac))))
    if keep_n >= len(items):
        return items
    head = items[:min_distractors]
    tail = items[min_distractors:]
    rng.shuffle(tail)
    out = head + tail[: keep_n - min_distractors]
    rng.shuffle(out)
    return out


def _annealed_courage(step: int, total_steps: int, c_start: float, c_end: float) -> float:
    if total_steps <= 1:
        return float(c_end)
    frac = max(0.0, min(1.0, step / float(total_steps - 1)))
    return float(c_start + (c_end - c_start) * frac)


def _save_atomic_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    state: dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_state = {
        name: p.detach().cpu()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    tmp_pt = ckpt_dir / "adapter_latest.pt.tmp"
    final_pt = ckpt_dir / "adapter_latest.pt"
    torch.save(adapter_state, tmp_pt)
    os.replace(tmp_pt, final_pt)

    tmp_st = ckpt_dir / "trainer_state.json.tmp"
    final_st = ckpt_dir / "trainer_state.json"
    tmp_st.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp_st, final_st)


def _load_atomic_checkpoint(ckpt_dir: Path, model: torch.nn.Module) -> dict[str, Any] | None:
    pt = ckpt_dir / "adapter_latest.pt"
    st = ckpt_dir / "trainer_state.json"
    if not pt.is_file() or not st.is_file():
        return None
    saved = torch.load(pt, map_location="cpu", weights_only=True)
    param_map = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in saved.items():
            if name in param_map:
                param_map[name].copy_(tensor.to(device=param_map[name].device, dtype=param_map[name].dtype))
    return json.loads(st.read_text(encoding="utf-8"))


def _rollout_group_episodes(
    model: torch.nn.Module,
    tok: Any,
    *,
    prompt: str,
    passages: Sequence[dict[str, Any]],
    group_size: int,
    max_turns: int = 4,
    max_new_per_turn: int = 192,
    temperature: float = 0.75,
    do_sample: bool = True,
) -> list[tuple[str, int]]:
    """Batched multi-turn rollout for all group_size samples sharing one EpisodeCartridge."""
    prev_side = tok.padding_side
    tok.padding_side = "left"
    states = [{"trace": "", "n_searches": 0, "done": False} for _ in range(group_size)]
    try:
        with EpisodeCartridge(passages) as cart:
            for _turn in range(max_turns):
                active = [s for s in states if not s["done"]]
                if not active:
                    break
                inputs = [prompt + s["trace"] for s in active]
                enc = tok(
                    inputs,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                ).to(model.device)
                in_len = int(enc["input_ids"].shape[1])
                with torch.no_grad():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_per_turn,
                        do_sample=do_sample,
                        temperature=temperature if do_sample else None,
                        top_p=0.95 if do_sample else None,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                for s, row_ids in zip(active, out_ids):
                    gen_text = tok.decode(row_ids[in_len:], skip_special_tokens=True)
                    m_ans = re.search(r"</answer>", gen_text, re.IGNORECASE)
                    m_src = re.search(r"</search>", gen_text, re.IGNORECASE)
                    if m_ans and (not m_src or m_ans.start() <= m_src.start()):
                        s["trace"] += gen_text[: m_ans.end()]
                        s["done"] = True
                    elif m_src:
                        piece = gen_text[: m_src.end()]
                        s["trace"] += piece
                        q = extract_last_search_query(piece)
                        if q:
                            s["n_searches"] += 1
                            s["trace"] += "\n" + cart.format_result_block(q, top_k=3, max_chars=1200) + "\n"
                        else:
                            s["done"] = True
                    else:
                        s["trace"] += gen_text
                        s["done"] = True
    finally:
        tok.padding_side = prev_side
    return [(s["trace"], s["n_searches"]) for s in states]


def _sequence_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probs on shifted assistant positions where loss_mask[1:] == 1."""
    logits = model(input_ids=input_ids).logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    logp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = loss_mask[:, 1:].float()
    return logp, mask


def _build_optimizer(model: torch.nn.Module, lr: float, use_8bit: bool = True) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if use_8bit and torch.cuda.is_available():
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=0.01)
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CogCore-1.1 multi-hop cartridge reasoning core.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sft-steps", type=int, default=200)
    parser.add_argument("--grpo-steps", type=int, default=120)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--lr-sft", type=float, default=1.5e-4)
    parser.add_argument("--lr-grpo", type=float, default=2.0e-5)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--courage-start", type=float, default=0.15)
    parser.add_argument("--courage-end", type=float, default=0.45)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=128.0)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--stop-before-local", default=None)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed_everything(args.seed)
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output_dir / "checkpoints"

    rows = _read_jsonl(args.train_jsonl)
    if not rows:
        raise RuntimeError(f"Empty training dataset: {args.train_jsonl}")
    print(f"[data] Loaded {len(rows)} verified trajectories from {args.train_jsonl}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    n_trainable = inject_lora_layers(model, rank=args.lora_r, alpha=args.lora_alpha)
    print(f"[lora] Injected r={args.lora_r}, alpha={args.lora_alpha} ({n_trainable / 1e6:.2f}M trainable params)", flush=True)

    state: dict[str, Any] = {"stage": "sft", "sft_step": 0, "grpo_step": 0, "sft_losses": [], "grpo_rewards": []}
    if args.resume:
        loaded = _load_atomic_checkpoint(ckpt_dir, model)
        if loaded is not None:
            state = loaded
            print(f"[resume] Restored state: stage={state['stage']} sft={state['sft_step']} grpo={state['grpo_step']}", flush=True)

    stop_reason: str | None = None
    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        # ---------------- Stage 1: Search-R1 Masked Cold-Start SFT ----------------
        if state["stage"] == "sft" and state["sft_step"] < args.sft_steps:
            model.train()
            opt_sft = _build_optimizer(model, lr=args.lr_sft)
            order = list(range(len(rows)))
            rng.shuffle(order)

            for step in range(state["sft_step"], args.sft_steps):
                if guard.should_stop():
                    stop_reason = guard.stop_reason()
                    _save_atomic_checkpoint(ckpt_dir, model, state)
                    break
                rec = rows[order[step % len(order)]]
                prompt = rec.get("prompt") or render_episode_prompt(tok, rec["question"])
                trace = str(rec["trace"])
                full = prompt + trace
                enc = tok(
                    full,
                    return_offsets_mapping=True,
                    truncation=True,
                    max_length=args.max_seq_len,
                    add_special_tokens=False,
                )
                labels_list = apply_search_r1_label_mask(
                    enc["input_ids"], full, enc["offset_mapping"], prompt_end_char=len(prompt)
                )
                if not any(lb != -100 for lb in labels_list):
                    continue
                input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=model.device)
                labels = torch.tensor([labels_list], dtype=torch.long, device=model.device)

                opt_sft.zero_grad(set_to_none=True)
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt_sft.step()

                lval = float(loss.detach().cpu())
                state["sft_step"] = step + 1
                state["sft_losses"].append(round(lval, 5))
                if (step + 1) % 10 == 0 or step == 0:
                    print(f"[SFT {step + 1}/{args.sft_steps}] loss={lval:.4f}", flush=True)
                if (step + 1) % args.save_every == 0:
                    _save_atomic_checkpoint(ckpt_dir, model, state)

            if stop_reason is None:
                state["stage"] = "grpo"
                _save_atomic_checkpoint(ckpt_dir, model, state)
            del opt_sft
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ---------------- Stage 2: AWA-RL + ZeroSearch + Counterfactual GRPO ----------------
        if stop_reason is None and state["stage"] == "grpo" and state["grpo_step"] < args.grpo_steps:
            opt_grpo = _build_optimizer(model, lr=args.lr_grpo)
            for step in range(state["grpo_step"], args.grpo_steps):
                if guard.should_stop():
                    stop_reason = guard.stop_reason()
                    _save_atomic_checkpoint(ckpt_dir, model, state)
                    break

                progress = step / max(1, args.grpo_steps - 1)
                courage = _annealed_courage(step, args.grpo_steps, args.courage_start, args.courage_end)
                batch_eps = rng.sample(rows, k=min(args.prompts_per_step, len(rows)))

                step_rewards: list[float] = []
                step_outcomes = []
                opt_grpo.zero_grad(set_to_none=True)
                total_loss_val = 0.0
                used_seqs = 0

                for ep in batch_eps:
                    prompt = ep.get("prompt") or render_episode_prompt(tok, ep["question"])
                    passages = select_curriculum_passages(ep.get("passages") or [], progress=progress, rng=rng)
                    model.eval()
                    model.config.use_cache = True
                    group_traces = _rollout_group_episodes(
                        model,
                        tok,
                        prompt=prompt,
                        passages=passages,
                        group_size=args.group_size,
                        max_turns=args.max_turns,
                        do_sample=True,
                        temperature=0.75,
                    )
                    outcomes = []
                    for tr, _n_src in group_traces:
                        outc = grade_multihop_episode(
                            tr,
                            regime=ep["regime"],
                            gold_answer=ep.get("gold_answer"),
                            old_answer=ep.get("old_answer"),
                            courage_factor=courage,
                        )
                        outcomes.append(outc)
                        step_rewards.append(outc.reward)
                        step_outcomes.append(outc)

                    advs = compute_dr_grpo_advantages([o.reward for o in outcomes])
                    model.train()
                    model.config.use_cache = False

                    for (tr, _), adv in zip(group_traces, advs):
                        if abs(adv) < 1e-6:
                            continue
                        full = prompt + tr
                        enc = tok(
                            full,
                            return_offsets_mapping=True,
                            truncation=True,
                            max_length=args.max_seq_len,
                            add_special_tokens=False,
                        )
                        mask_list = build_search_r1_loss_mask(full, enc["offset_mapping"], prompt_end_char=len(prompt))
                        if not any(m == 1 for m in mask_list):
                            continue
                        inp = torch.tensor([enc["input_ids"]], dtype=torch.long, device=model.device)
                        msk = torch.tensor([mask_list], dtype=torch.long, device=model.device)

                        # Reference log-probs with LoRA disabled (zero extra ref-model VRAM)
                        with torch.no_grad():
                            set_lora_enabled(model, False)
                            ref_lp, shifted_mask = _sequence_token_logprobs(model, inp, msk)
                            set_lora_enabled(model, True)

                        pol_lp, _ = _sequence_token_logprobs(model, inp, msk)
                        denom = shifted_mask.sum().clamp_min(1.0)
                        pg_loss = -(pol_lp * shifted_mask).sum() / denom * float(adv)
                        approx_kl = (torch.exp((ref_lp - pol_lp).clamp(-10.0, 10.0)) - (ref_lp - pol_lp) - 1.0)
                        kl_loss = (approx_kl * shifted_mask).sum() / denom
                        loss = (pg_loss + args.kl_coef * kl_loss) / float(max(1, args.prompts_per_step * args.group_size))
                        loss.backward()
                        total_loss_val += float(loss.detach().cpu())
                        used_seqs += 1

                if used_seqs > 0:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt_grpo.step()

                mean_r = sum(step_rewards) / len(step_rewards) if step_rewards else 0.0
                ra = compute_ra_f1(step_outcomes)
                state["grpo_step"] = step + 1
                state["grpo_rewards"].append(round(mean_r, 4))
                if (step + 1) % 5 == 0 or step == 0:
                    print(
                        f"[GRPO {step + 1}/{args.grpo_steps}] r={mean_r:.3f} ra_f1={ra['ra_f1']:.3f} "
                        f"ovr={ra['old_override_rate']:.2f} courage={courage:.2f} seqs={used_seqs}",
                        flush=True,
                    )
                if (step + 1) % args.save_every == 0:
                    _save_atomic_checkpoint(ckpt_dir, model, state)

            if stop_reason is None:
                state["stage"] = "done"
                _save_atomic_checkpoint(ckpt_dir, model, state)

    metrics = {
        "base_model": args.base_model,
        "train_jsonl": str(args.train_jsonl),
        "stop_reason": stop_reason,
        "stage": state["stage"],
        "sft_step": state["sft_step"],
        "grpo_step": state["grpo_step"],
        "final_sft_loss": state["sft_losses"][-1] if state["sft_losses"] else None,
        "final_grpo_reward": state["grpo_rewards"][-1] if state["grpo_rewards"] else None,
    }
    (args.output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if stop_reason is not None:
        print(f"[exit] Stopped cleanly due to {stop_reason}. Resume with --resume.", flush=True)
        return

    print("[merge] Merging LoRA adapters and saving drop-in BF16 checkpoint...", flush=True)
    merge_lora_layers(model)
    model.config.use_cache = True
    final_dir = args.output_dir / "final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir, safe_serialization=True)
    tok.save_pretrained(final_dir)
    print(f"[done] Saved drop-in model -> {final_dir}", flush=True)


if __name__ == "__main__":
    main()
