#!/usr/bin/env python3
"""Direct T=1 (No-Loop) Stage 2 Alignment (Prompt-Masked SFT + LoRA-Toggled GRPO) for CogCore-6.5B."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.logging_utils import MetricLogger
from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.envs.multidomain_verifier import MultiDomainRewardConfig, grade_multidomain_response
from cogcore.envs.protocol_strict import format_safe_evidence, parse_strict_action
from cogcore.envs.unified_env import UnifiedEnvRunner
from cogcore.envs.verifier import RewardConfig
from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.memory.protocol import build_rag_prompt
from cogcore.pruning.compact import load_pruned_model, save_pruned_model
from cogcore.pruning.lora import inject_lora_layers, merge_lora_layers, set_lora_enabled
from cogcore.recurrent.tasks import generate_wp2_suite
from slot2_instruct_wp2_multidomain_rlvr import _format_chat, _read_jsonl, build_slot2_datasets

_SYS_ABSTAIN = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)
_SYS_EXTRACTIVE = "Answer the question concisely using ONLY the provided context. For numeric answers, state the exact number and unit."


def _build_synthetic_finance_legal_pairs(tok, seed: int = 42, n_fin: int = 160, n_leg: int = 60) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    sft_pairs: list[tuple[str, str]] = []
    rlvr_items: list[dict[str, Any]] = []
    companies = ["Apex Components", "Boreal Logistics", "Crestline Bio", "Delta Precision", "Evergreen Retail", "Frontier Grid"]
    metrics = [
        ("revenue", "$M", lambda a, b: (f"${b:.1f} million", b)),
        ("operating income", "$M", lambda a, b: (f"${b:.1f} million", b)),
        ("R&D expense", "$M", lambda a, b: (f"${b:.1f} million", b)),
    ]
    for i in range(n_fin):
        co = companies[i % len(companies)]
        m_name, _unit, _fn = metrics[i % len(metrics)]
        v_prev = round(rng.uniform(120.0, 950.0), 1)
        v_curr = round(v_prev * rng.uniform(0.82, 1.35), 1)
        if i % 3 == 0:
            pct = round(((v_curr - v_prev) / v_prev) * 100.0, 1)
            q = f"What was {co}'s year-over-year percentage change in {m_name} in FY2024?"
            ans = f"{pct:.1f}%"
            aliases = [ans, f"{pct:.1f}"]
        else:
            q = f"What was {co}'s {m_name} in FY2024?"
            ans = f"${v_curr:.1f} million"
            aliases = [ans, f"${v_curr:.1f}M", f"{v_curr:.1f}"]
        ctx = f"{co} Consolidated Statement (in USD millions): FY2023 {m_name} was ${v_prev:.1f} million; FY2024 {m_name} was ${v_curr:.1f} million."
        prompt = _format_chat(tok, f"Context:\n{ctx}\n\nQuestion: {q}", system_msg=_SYS_EXTRACTIVE)
        sft_pairs.append((prompt, f" {ans}"))
        rlvr_items.append({
            "uid": f"syn_fin_{i}",
            "task_type": "vertical_qa",
            "prompt": prompt,
            "answer": ans,
            "aliases": aliases,
            "max_new_tokens": 48,
        })

    pos_clauses = [
        ("termination for convenience with 30 days written notice", "Does this contract allow termination for convenience? Answer with Yes or No.", "Yes"),
        ("liability cap equal to twelve months of fees paid", "Is there a cap on liability in this agreement? Answer with Yes or No.", "Yes"),
        ("non-compete restriction for 12 months post-termination", "Does the clause contain a non-compete obligation? Answer with Yes or No.", "Yes"),
    ]
    neg_clauses = [
        ("entire agreement superseding all prior proposals", "Does this clause contain a non-compete obligation? Answer with Yes or No.", "No"),
        ("severability preserving remaining enforceable provisions", "Does this clause grant termination for convenience? Answer with Yes or No.", "No"),
        ("execution in multiple counterparts", "Does this clause impose liquidated damages? Answer with Yes or No.", "No"),
    ]
    for j in range(n_leg):
        spec = pos_clauses[(j // 2) % len(pos_clauses)] if j % 2 == 0 else neg_clauses[(j // 2) % len(neg_clauses)]
        cl_txt, q, ans = spec
        ctx = f"Section {j + 1}. The Parties agree that this Agreement includes {cl_txt}, binding on all successors and assigns."
        prompt = _format_chat(tok, f"Context:\n{ctx}\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN)
        sft_pairs.append((prompt, f" {ans}"))
        rlvr_items.append({
            "uid": f"syn_leg_{j}",
            "task_type": "vertical_qa",
            "prompt": prompt,
            "answer": ans,
            "aliases": [ans],
            "max_new_tokens": 16,
        })
    return sft_pairs, rlvr_items


def _load_sft_pairs_from_jsonl(tok, path: Path, seed: int = 42) -> list[tuple[str, str]]:
    """Load pre-built Stage-2 v2 SFT JSONL into tokenized prompt/completion tuples."""
    pairs: list[tuple[str, str]] = []
    for rec in _read_jsonl(path):
        cmp = str(rec.get("completion") or "")
        if not cmp.strip():
            continue
        if not cmp.startswith((" ", "\n")):
            cmp = f" {cmp}"
        rp = rec.get("raw_prompt")
        if rp:
            pairs.append((str(rp), cmp))
        else:
            pairs.append((_format_chat(tok, str(rec["user_msg"]), system_msg=rec.get("system_msg")), cmp))
    random.Random(seed).shuffle(pairs)
    return pairs


def _build_direct_sft_pairs(
    tok,
    *,
    slot1_dir: Path,
    bake_dir: Path,
    wp1_dir: Path,
    teacher_cot_jsonl: Path | None,
    corpus_v2_jsonl: Path | None,
    seed: int = 42,
) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    suite = load_phase0_suite(wp1_dir)
    wp2_suite = generate_wp2_suite(train_per_bucket=60, eval_per_bucket=10, seed=seed + 5)

    # 1. Search / protocol trajectories (<search>, <answer>, <abstain/>)
    pairs.extend((str(p), f" {str(c).strip()}") for p, c in suite.healing_sft_pairs[:300])
    pairs.extend((str(it.prompt), f" {it.answer}") for it in wp2_suite["train"][:400])

    # 2. Concise single-letter MCQ (SciQ train only -> fixes 64-tok truncation on ARC/MMLU)
    try:
        from datasets import load_dataset

        sciq_tr = list(load_dataset("allenai/sciq", split="train"))
        rng.shuffle(sciq_tr)
        letters = ("A", "B", "C", "D")
        n_mcq = 0
        for row in sciq_tr[:1400]:
            opts = [
                (str(row["correct_answer"]), True),
                (str(row["distractor1"]), False),
                (str(row["distractor2"]), False),
                (str(row["distractor3"]), False),
            ]
            rng.shuffle(opts)
            gold_l = next(letters[i] for i, (_, ok) in enumerate(opts) if ok)
            opts_str = "\n".join(f"({letters[i]}) {txt}" for i, (txt, _) in enumerate(opts))
            sup = str(row.get("support") or "").strip()
            if sup and n_mcq % 2 == 0:
                q_msg = f"Use the reference evidence if helpful and reply with ONLY the single option letter.\n{row['question']}\n{opts_str}"
                pairs.append((_format_chat(tok, f"Context:\n{sup[:600]}\n\nQuestion: {q_msg}", system_msg=_SYS_EXTRACTIVE), f" {gold_l}"))
            else:
                q_msg = f"Choose the best option and reply with ONLY the single option letter.\n{row['question']}\n{opts_str}"
                pairs.append((_format_chat(tok, q_msg), f" {gold_l}"))
            n_mcq += 1
    except Exception as exc:
        print(f"[DirectS2A] SciQ MCQ skipped ({exc})", flush=True)

    # 3. Balanced extractive QA vs true abstention + synthetic finance/legal positives
    syn_sft, _ = _build_synthetic_finance_legal_pairs(tok, seed=seed)
    pairs.extend(syn_sft)
    if corpus_v2_jsonl is not None and corpus_v2_jsonl.exists():
        sq_a, sq_u, pm_a, pm_u = 0, 0, 0, 0
        for r in _read_jsonl(corpus_v2_jsonl):
            dom = r.get("domain")
            if dom == "squad_ans" and sq_a < 700:
                pairs.append((_format_chat(tok, r["user_msg"], system_msg=r.get("system_msg")), f" {r['completion']}"))
                sq_a += 1
            elif dom == "squad_unans" and sq_u < 220:
                pairs.append((_format_chat(tok, r["user_msg"], system_msg=r.get("system_msg")), f" {r['completion']}"))
                sq_u += 1
            elif dom == "pubmed_ans" and pm_a < 150:
                pairs.append((_format_chat(tok, r["user_msg"], system_msg=r.get("system_msg")), f" {r['completion']}"))
                pm_a += 1
            elif dom == "pubmed_unans" and pm_u < 120:
                pairs.append((_format_chat(tok, r["user_msg"], system_msg=r.get("system_msg")), f" {r['completion']}"))
                pm_u += 1

    # 4. Reasoning, Math, Code, IFEval, Tool Calls anchor
    if teacher_cot_jsonl is not None and teacher_cot_jsonl.exists():
        for tc in _read_jsonl(teacher_cot_jsonl):
            if tc.get("user_msg") and tc.get("completion"):
                pairs.append((_format_chat(tok, str(tc["user_msg"]), system_msg=tc.get("system_msg")), f" {str(tc['completion']).strip()}"))
    for r in _read_jsonl(bake_dir / "gsm8k_train.jsonl", 600):
        pairs.append((_format_chat(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), f" {r['answer']}"))
    for r in _read_jsonl(slot1_dir / "math_train_rlvr.jsonl", 450):
        sol = str(r.get("solution") or f"\\boxed{{{r['answer']}}}")
        pairs.append((_format_chat(tok, f"Solve step-by-step and put your final answer inside \\boxed{{}}.\nProblem: {r['problem']}"), f" {sol}"))
    typing_hdr = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"
    for idx_c, r in enumerate(_read_jsonl(slot1_dir / "mbpp_train_rlvr.jsonl", 400)):
        if idx_c % 2 == 0 and r.get("entry_point") and f"def {r['entry_point']}" in str(r.get("code", "")):
            sig_line = next((ln for ln in str(r["code"]).splitlines() if ln.strip().startswith(f"def {r['entry_point']}")), f"def {r['entry_point']}():")
            he_prompt = f"{typing_hdr}\n{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
            pairs.append((_format_chat(tok, f"Write clean Python code to solve the following task. Keep imports and output inside ```python``` fences.\n{he_prompt}"), f"\n```python\n{typing_hdr}{r['code']}\n```"))
        else:
            sample_t = (r.get("test_list") or [""])[0]
            pairs.append((_format_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}"), f"\n```python\n{r['code']}\n```"))
    for r in _read_jsonl(slot1_dir / "tool_use_train_rlvr.jsonl", 400):
        tools_js = json.dumps(r["tools"], ensure_ascii=True)
        pairs.append((_format_chat(tok, f"Available functions:\n{tools_js}\n\nUser request: {r['question']}\nRespond with JSON function call [{{\"name\": ..., \"arguments\": {{...}}}}]."), f" {r['completion_json']}"))
    for r in _read_jsonl(slot1_dir / "general_instruct_replay.jsonl", 500):
        pairs.append((_format_chat(tok, r["prompt"]), f" {r['completion']}"))

    rng.shuffle(pairs)
    return pairs


def _build_adam8bit(model, lr: float):
    import bitsandbytes as bnb

    params = [p for p in model.parameters() if p.requires_grad]
    return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=0.01)


def _load_report(healed_dir: Path) -> dict[str, Any]:
    rp = healed_dir / "pruning_report.json"
    if rp.exists():
        return json.loads(rp.read_text(encoding="utf-8"))
    return {}


def _run_sft_stage(args, device: torch.device, guard: ScheduleGuard) -> dict[str, Any]:
    healed_dir = args.healed_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()

    load_dev = "cuda:0" if device.type == "cuda" else None
    model, tok = load_pruned_model(healed_dir, torch_dtype=torch.bfloat16, device_map=load_dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    eff_alpha = float(args.lora_alpha) if args.lora_alpha > 0 else float(2 * args.lora_rank)
    tr_n = inject_lora_layers(model, rank=int(args.lora_rank), alpha=eff_alpha)
    print(f"[DirectS2A] Loaded {healed_dir}, LoRA r={args.lora_rank} alpha={eff_alpha:.0f} trainable={tr_n:,}", flush=True)

    if getattr(args, "sft_jsonl", None) and args.sft_jsonl.expanduser().exists():
        pairs = _load_sft_pairs_from_jsonl(tok, args.sft_jsonl.expanduser(), seed=42)
    else:
        pairs = _build_direct_sft_pairs(
            tok,
            slot1_dir=slot1_dir,
            bake_dir=bake_dir,
            wp1_dir=wp1_dir,
            teacher_cot_jsonl=args.teacher_cot_jsonl.expanduser() if args.teacher_cot_jsonl else None,
            corpus_v2_jsonl=(slot1_dir / "distill_corpus_v2.jsonl") if (slot1_dir / "distill_corpus_v2.jsonl").exists() else None,
            seed=42,
        )
    if getattr(args, "extra_sft_jsonl", None) and args.extra_sft_jsonl.expanduser().exists():
        extra_pairs = _load_sft_pairs_from_jsonl(tok, args.extra_sft_jsonl.expanduser(), seed=43)
        rep_n = max(1, int(getattr(args, "extra_sft_repeat", 2)))
        pairs.extend(extra_pairs * rep_n)
        random.Random(43).shuffle(pairs)
        print(f"[DirectS2A] Appended {len(extra_pairs):,} extra SFT pairs x{rep_n}", flush=True)
    print(f"[DirectS2A] SFT dataset pairs={len(pairs):,}", flush=True)

    # Optional cached teacher top-K shard stream for KL anchoring
    shard_paths = sorted(args.cached_logits_dir.expanduser().glob("shard_*.pt")) if args.cached_logits_dir else []
    shard_idx = 0
    shard_rows = torch.load(str(shard_paths[0]), map_location="cpu", weights_only=True) if shard_paths else []
    shard_pos = 0
    kl_anchor_w = float(args.kl_anchor_weight) if shard_paths else 0.0

    backbone = getattr(model, "model", model)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model
    lm_head = model.lm_head

    opt = _build_adam8bit(model, args.sft_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.sft_steps), eta_min=args.sft_lr * 0.1)
    logger = MetricLogger(out_dir / "s2a_logs", use_tensorboard=False)

    model.train()
    cursor = 0
    n_pairs = len(pairs)
    kl_micros = max(1, args.sft_grad_accum // 2) if kl_anchor_w > 0.0 else 0
    losses: list[float] = []
    t0 = time.perf_counter()

    try:
        for step in range(1, args.sft_steps + 1):
            if guard.should_stop():
                break
            opt.zero_grad(set_to_none=True)
            step_sft = 0.0
            step_kl = 0.0
            sft_w = 1.0 - kl_anchor_w

            for _ in range(args.sft_grad_accum):
                prm, cmp = pairs[cursor % n_pairs]
                cursor += 1
                p_ids = list(tok(prm, add_special_tokens=True, truncation=False)["input_ids"])
                c_ids = list(tok(cmp, add_special_tokens=False, truncation=False)["input_ids"])
                if tok.eos_token_id is not None:
                    c_ids.append(int(tok.eos_token_id))
                max_len = int(getattr(args, "max_seq_len", 1024))
                if len(c_ids) >= max_len:
                    c_ids = c_ids[:max_len]
                    p_ids = []
                elif len(p_ids) + len(c_ids) > max_len:
                    p_ids = p_ids[-(max_len - len(c_ids)) :]
                full = p_ids + c_ids
                lbls = [-100] * len(p_ids) + c_ids
                inp_t = torch.tensor([full], dtype=torch.long, device=device)
                lbl_t = torch.tensor(lbls[1:], dtype=torch.long, device=device)
                mask = lbl_t != -100
                if not mask.any():
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h_s = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, :-1, :]
                h_val = h_s[mask]
                y_val = lbl_t[mask]
                n_val = int(y_val.numel())
                h_det = h_val.detach().requires_grad_(True)
                ce_acc = 0.0
                for c0 in range(0, n_val, 64):
                    c1 = min(n_val, c0 + 64)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits_c = lm_head(h_det[c0:c1]).float()
                    ce_sum = F.cross_entropy(logits_c, y_val[c0:c1], reduction="sum")
                    loss_c = (sft_w * ce_sum) / float(n_val * args.sft_grad_accum)
                    loss_c.backward()
                    ce_acc += float(ce_sum.detach().item())
                assert h_det.grad is not None
                h_val.backward(h_det.grad)
                step_sft += (ce_acc / float(n_val)) / float(args.sft_grad_accum)
                del inp_t, lbl_t, h_s, h_val, h_det

            for _ in range(kl_micros):
                if not shard_rows:
                    break
                if shard_pos >= len(shard_rows):
                    shard_idx = (shard_idx + 1) % len(shard_paths)
                    shard_rows = torch.load(str(shard_paths[shard_idx]), map_location="cpu", weights_only=True)
                    shard_pos = 0
                rec = shard_rows[shard_pos]
                shard_pos += 1
                inp_t = rec["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
                lbl_t = rec["labels"].to(device=device, dtype=torch.long)[1:]
                mask = lbl_t != -100
                if not mask.any():
                    continue
                t_idx = rec["top_idx"].to(device=device, dtype=torch.long)
                t_lp = rec["top_logp"].to(device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h_s = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, :-1, :]
                n_val = min(int(mask.sum().item()), int(t_idx.shape[0]))
                h_val = h_s[mask][:n_val]
                h_det = h_val.detach().requires_grad_(True)
                kl_acc = 0.0
                for c0 in range(0, n_val, 64):
                    c1 = min(n_val, c0 + 64)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        s_logits = lm_head(h_det[c0:c1]).float()
                    s_lp = F.log_softmax(s_logits, dim=-1).gather(-1, t_idx[c0:c1])
                    t_f = t_lp[c0:c1].float()
                    t_pr = F.softmax(t_f, dim=-1)
                    t_nm = F.log_softmax(t_f, dim=-1)
                    kl_sum = (t_pr * (t_nm - s_lp)).sum()
                    (kl_anchor_w * kl_sum / float(n_val * kl_micros)).backward()
                    kl_acc += float(kl_sum.detach().item())
                assert h_det.grad is not None
                h_val.backward(h_det.grad)
                step_kl += (kl_acc / float(n_val)) / float(kl_micros)
                del inp_t, lbl_t, h_s, h_val, h_det, t_idx, t_lp

            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            tot_l = sft_w * step_sft + kl_anchor_w * step_kl
            losses.append(tot_l)
            if step % 25 == 0 or step == args.sft_steps:
                logger.log(step, {"loss": tot_l, "sft_ce": step_sft, "kl_anchor": step_kl, "lr": float(sched.get_last_lr()[0])}, prefix="s2a")
                print(f"[DirectS2A] step={step}/{args.sft_steps} loss={tot_l:.4f} sft={step_sft:.4f} kl={step_kl:.4f} elapsed={time.perf_counter()-t0:.0f}s", flush=True)
    finally:
        logger.close()

    merge_lora_layers(model)
    merged_dir = out_dir / "s2a_merged"
    rep = _load_report(healed_dir)
    save_pruned_model(model, tok, rep, merged_dir)
    del model, opt, sched, shard_rows
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {"stage": "sft_only", "completed_steps": len(losses), "final_loss": losses[-1] if losses else None, "s2a_merged": str(merged_dir), "stop_reason": guard.stop_reason()}
    (out_dir / "s2a_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return res


@torch.no_grad()
def _sample_direct_rollouts(
    model,
    tok,
    item: dict[str, Any],
    env_runner: UnifiedEnvRunner,
    device: torch.device,
    group_size: int,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    is_search = str(item.get("task_type", "")).lower() == "search_qa"
    eff_max = max(max_new_tokens, int(item.get("max_new_tokens", max_new_tokens)))
    if not is_search:
        enc = tok(item["prompt"], return_tensors="pt", truncation=True, max_length=1536).to(device)
        p_len = int(enc["input_ids"].shape[1])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            seqs = model.generate(
                **enc,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                max_new_tokens=eff_max,
                num_return_sequences=group_size,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        rollouts: list[dict[str, Any]] = []
        eos_id = tok.eos_token_id
        for b in range(seqs.shape[0]):
            gen_part = seqs[b, p_len:].tolist()
            if eos_id is not None and eos_id in gen_part:
                gen_part = gen_part[: gen_part.index(eos_id) + 1]
            full_ids = seqs[b, : p_len + len(gen_part)].cpu()
            txt = tok.decode(gen_part, skip_special_tokens=True).strip()
            if "</think>" in txt:
                txt = txt.split("</think>", 1)[-1].strip()
            rollouts.append({
                "full_ids": full_ids,
                "prompt_len": p_len,
                "text": txt,
                "meta": {"n_retrievals": 0, "mean_gen_depth": 1.0, "total_gen_tokens": max(1, len(gen_part))},
            })
        return rollouts

    # Multi-turn 2-hop search rollout for search_qa (items wrap UnifiedEpisodeItem)
    ep_it = item.get("episode_item")
    init_prompt = str(ep_it.prompt if ep_it is not None else item["prompt"])
    gold_src = ep_it.gold_doc_titles if ep_it is not None else item.get("supporting_titles", [])
    gold_titles = {t.strip().lower() for t in gold_src if t and t.strip()}
    rollouts = []
    for _ in range(group_size):
        cur_p = init_prompt
        seen_q: set[str] = set()
        n_ret = 0
        hit_titles: set[str] = set()
        last_ids: torch.Tensor | None = None
        last_plen = 0
        final_txt = ""
        tot_tok = 0
        final_action: dict[str, Any] = {"kind": "raw", "content": "", "is_valid": False}
        for turn in range(3):
            enc = tok(cur_p, return_tensors="pt", truncation=True, max_length=1536).to(device)
            p_len = int(enc["input_ids"].shape[1])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                seq = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    max_new_tokens=48,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )[0]
            txt = tok.decode(seq[p_len:], skip_special_tokens=True).strip()
            if "</think>" in txt:
                txt = txt.split("</think>", 1)[-1].strip()
            for tag in ("</answer>", "</search>", "<abstain/>"):
                if tag in txt:
                    txt = txt[: txt.find(tag) + len(tag)].strip()
                    break
            last_ids = seq.cpu()
            last_plen = p_len
            tot_tok += max(1, int(seq.shape[0] - p_len))
            act = parse_strict_action(txt)
            if act.kind == "search" and act.is_valid and turn < 2 and n_ret < 2:
                n_ret += 1
                qk = act.content.lower()
                if qk in seen_q:
                    ev = "<evidence>DUPLICATE_QUERY</evidence>"
                else:
                    seen_q.add(qk)
                    hits = env_runner.fts_index.search(act.content, top_k=2) if env_runner.fts_index is not None else []
                    hit_titles.update(h.title.strip().lower() for h in hits if h.title and h.title.strip())
                    ev = format_safe_evidence(hits, max_chars_per_hit=360) if hits else "<evidence>NO_RESULTS</evidence>"
                cur_p = f"{cur_p} {txt}\n{ev}\nAction:"
                final_txt = txt
                final_action = {"kind": act.kind, "content": act.content, "is_valid": False}
                continue
            final_txt = txt
            final_action = {
                "kind": act.kind,
                "content": act.content,
                "is_valid": bool(act.is_valid and act.kind in {"answer", "abstain"}),
            }
            break
        rec_hit = (len(gold_titles & hit_titles) / float(len(gold_titles))) if gold_titles else 0.0
        assert last_ids is not None
        rollouts.append({
            "full_ids": last_ids,
            "prompt_len": last_plen,
            "text": final_txt,
            "meta": {
                "final_action": final_action,
                "n_retrievals": n_ret,
                "mean_gen_depth": 1.0,
                "total_gen_tokens": tot_tok,
                "gold_doc_recall": rec_hit,
            },
        })
    return rollouts


def _seq_token_logps_no_grad(backbone, lm_head, full_ids: torch.Tensor, prompt_len: int, device: torch.device) -> torch.Tensor:
    inp = full_ids.unsqueeze(0).to(device=device, dtype=torch.long)
    targets = inp[0, prompt_len:]
    n_gen = int(targets.numel())
    if n_gen <= 0:
        return torch.zeros(0, device=device, dtype=torch.float32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        h = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, prompt_len - 1 : prompt_len - 1 + n_gen, :]
    out_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for c0 in range(0, n_gen, 64):
            c1 = min(n_gen, c0 + 64)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits_c = lm_head(h[c0:c1]).float()
            lp_c = F.log_softmax(logits_c, dim=-1).gather(-1, targets[c0:c1].unsqueeze(-1)).squeeze(-1)
            out_chunks.append(lp_c)
    return torch.cat(out_chunks, dim=0)


def _grpo_backward_seq(
    backbone,
    lm_head,
    full_ids: torch.Tensor,
    prompt_len: int,
    adv: float,
    ref_lp: torch.Tensor,
    kl_coef: float,
    denom: float,
    device: torch.device,
) -> float:
    inp = full_ids.unsqueeze(0).to(device=device, dtype=torch.long)
    targets = inp[0, prompt_len:]
    n_gen = min(int(targets.numel()), int(ref_lp.numel()))
    if n_gen <= 0:
        return 0.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        h = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, prompt_len - 1 : prompt_len - 1 + n_gen, :]
    h_det = h.detach().requires_grad_(True)
    kl_sum = 0.0
    for c0 in range(0, n_gen, 64):
        c1 = min(n_gen, c0 + 64)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits_c = lm_head(h_det[c0:c1]).float()
        lp_c = F.log_softmax(logits_c, dim=-1).gather(-1, targets[c0:c1].unsqueeze(-1)).squeeze(-1)
        ref_c = ref_lp[c0:c1]
        kl_approx = (torch.exp(ref_c - lp_c) - (ref_c - lp_c) - 1.0).clamp(min=0.0, max=20.0)
        loss_c = ((-float(adv) * lp_c) + float(kl_coef) * kl_approx).sum() / float(denom * n_gen)
        loss_c.backward()
        kl_sum += float(kl_approx.detach().sum().item())
    assert h_det.grad is not None
    h.backward(h_det.grad)
    return kl_sum / float(max(1, n_gen))


def _run_grpo_stage(args, device: torch.device, guard: ScheduleGuard) -> dict[str, Any]:
    healed_dir = args.healed_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    merged_dir = out_dir / "s2a_merged"
    if not (merged_dir / "pruning_report.json").exists():
        raise FileNotFoundError(f"--stage grpo_only requires {merged_dir} to exist.")

    slot1_dir = args.slot1_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()
    wp1_dir = args.wp1_dir.expanduser()

    load_dev = "cuda:0" if device.type == "cuda" else None
    model, tok = load_pruned_model(merged_dir, torch_dtype=torch.bfloat16, device_map=load_dev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    ds = build_slot2_datasets(
        tok,
        slot1_dir,
        bake_dir,
        wp1_dir,
        seed=42,
        teacher_cot_jsonl=args.teacher_cot_jsonl.expanduser() if args.teacher_cot_jsonl else None,
    )
    pools = ds["rlvr_pools"]
    _, syn_fin_items = _build_synthetic_finance_legal_pairs(tok, seed=42)
    pools["vertical_qa"].extend(syn_fin_items)
    if getattr(args, "extra_code_rlvr_jsonl", None) and args.extra_code_rlvr_jsonl.expanduser().exists():
        typing_hdr = "from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union\n"
        added_ec = 0
        for idx_ec, r in enumerate(_read_jsonl(args.extra_code_rlvr_jsonl.expanduser())):
            ep = r.get("entry_point")
            code_str = str(r.get("code") or "")
            if ep and f"def {ep}" in code_str and idx_ec % 2 == 0:
                sig_line = next((ln for ln in code_str.splitlines() if ln.strip().startswith(f"def {ep}")), f"def {ep}():")
                he_prompt = f"{typing_hdr}\n{sig_line}\n    \"\"\"{r['prompt']}\"\"\"\n"
                prm = _format_chat(tok, f"Write clean Python code to solve the following task. Keep required typing imports and output inside ```python``` fences.\n{he_prompt}")
            else:
                sample_t = (r.get("test_list") or [""])[0]
                prm = _format_chat(tok, f"Write clean Python code inside ```python``` fences to pass the tests.\nTask: {r['prompt']}\nExample test: {sample_t}")
            pools["code"].append({
                "uid": r.get("uid", f"extra_code_{idx_ec}"),
                "task_type": "code",
                "prompt": prm,
                "prompt_header": typing_hdr,
                "test_code": r["test_code"],
                "entry_point": ep,
                "max_new_tokens": 512,
            })
            added_ec += 1
        print(f"[DirectS2B] Appended {added_ec} extra verified code RLVR items", flush=True)

    eff_alpha = float(args.lora_alpha) if args.lora_alpha > 0 else float(2 * args.lora_rank)
    tr_n = inject_lora_layers(model, rank=int(args.lora_rank), alpha=eff_alpha)
    print(f"[DirectS2B] GRPO on {merged_dir} LoRA r={args.lora_rank} trainable={tr_n:,}", flush=True)

    backbone = getattr(model, "model", model)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model
    lm_head = model.lm_head

    opt = _build_adam8bit(model, args.grpo_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.grpo_steps), eta_min=args.grpo_lr * 0.2)
    logger = MetricLogger(out_dir / "s2b_logs", use_tensorboard=False)
    env_runner = UnifiedEnvRunner(db_path=wp1_dir / "memory.db", reward_cfg=RewardConfig(r_gold_doc_hit=0.25))
    rcfg = MultiDomainRewardConfig()
    rng = random.Random(42)

    raw_sched = str(getattr(args, "grpo_domain_schedule", "") or "math,code,ifeval,vertical_qa,faitheval,search_qa,tool_call")
    domain_order = [d.strip() for d in raw_sched.split(",") if d.strip() and pools.get(d.strip())]
    print(f"[DirectS2B] GRPO domain schedule={domain_order}", flush=True)
    step_stats: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for step in range(1, args.grpo_steps + 1):
            if guard.should_stop():
                break
            model.eval()
            set_lora_enabled(model, True)
            batch_groups: list[tuple[dict[str, Any], list[dict[str, Any]], list[float], list[float]]] = []
            rewards_all: list[float] = []
            passes_all: list[float] = []
            dom_passes: dict[str, list[float]] = {}

            for p_i in range(args.prompts_per_step):
                dom = domain_order[((step - 1) * args.prompts_per_step + p_i) % len(domain_order)]
                it = rng.choice(pools[dom])
                rollouts = _sample_direct_rollouts(model, tok, it, env_runner, device, args.group_size, args.grpo_max_new_tokens)
                g_rew, g_pas = [], []
                grade_item = it["episode_item"].to_dict() if (dom == "search_qa" and it.get("episode_item") is not None) else it
                for ro in rollouts:
                    rb = grade_multidomain_response(grade_item, ro["text"], ro["meta"], cfg=rcfg)
                    g_rew.append(float(rb.total))
                    g_pas.append(float(rb.correct))
                    rewards_all.append(float(rb.total))
                    passes_all.append(float(rb.correct))
                    dom_passes.setdefault(dom, []).append(float(rb.correct))
                mean_r = sum(g_rew) / max(1, len(g_rew))
                var_r = sum((r - mean_r) ** 2 for r in g_rew) / max(1, len(g_rew))
                std_r = max(0.25, var_r ** 0.5)
                advs = [(r - mean_r) / std_r for r in g_rew]
                if max(abs(a) for a in advs) >= 1e-4:
                    batch_groups.append((it, rollouts, advs, g_rew))

            skipped = args.prompts_per_step - len(batch_groups)
            mean_kl = 0.0
            if batch_groups:
                model.train()
                opt.zero_grad(set_to_none=True)
                denom = float(sum(len(ros) for _, ros, _, _ in batch_groups))
                kls: list[float] = []
                for _it, ros, advs, _rews in batch_groups:
                    set_lora_enabled(model, False)
                    ref_lps = [_seq_token_logps_no_grad(backbone, lm_head, ro["full_ids"], ro["prompt_len"], device) for ro in ros]
                    set_lora_enabled(model, True)
                    for ro, adv, r_lp in zip(ros, advs, ref_lps):
                        kls.append(
                            _grpo_backward_seq(
                                backbone, lm_head, ro["full_ids"], ro["prompt_len"], adv, r_lp, args.kl_coef, denom, device
                            )
                        )
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                mean_kl = sum(kls) / max(1, len(kls))

            st = {
                "step": step,
                "mean_reward": round(sum(rewards_all) / max(1, len(rewards_all)), 4),
                "pass_rate": round(sum(passes_all) / max(1, len(passes_all)), 4),
                "skipped_frac": round(skipped / max(1, args.prompts_per_step), 4),
                "kl": round(mean_kl, 5),
                "per_domain_pass": {k: round(sum(v) / len(v), 4) for k, v in sorted(dom_passes.items())},
            }
            step_stats.append(st)
            if step % 5 == 0 or step == args.grpo_steps:
                logger.log(step, {"mean_reward": st["mean_reward"], "pass_rate": st["pass_rate"], "kl": st["kl"]}, prefix="s2b")
                print(f"[DirectS2B] step={step}/{args.grpo_steps} rew={st['mean_reward']:.3f} pass={st['pass_rate']:.3f} kl={st['kl']:.5f} dom={st['per_domain_pass']} ({time.perf_counter()-t0:.0f}s)", flush=True)
    finally:
        env_runner.close()
        logger.close()

    set_lora_enabled(model, True)
    merge_lora_layers(model)
    final_dir = out_dir / "final_model"
    rep = _load_report(healed_dir)
    save_pruned_model(model, tok, rep, final_dir)
    if args.cleanup_ckpts and not guard.should_stop() and merged_dir.exists():
        import shutil

        shutil.rmtree(merged_dir, ignore_errors=True)

    res = {
        "stage": "grpo_only",
        "completed_steps": len(step_stats),
        "final_stats": step_stats[-1] if step_stats else {},
        "final_model": str(final_dir),
        "stop_reason": guard.stop_reason(),
    }
    (out_dir / "s2b_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--healed-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["sft_only", "grpo_only"], required=True)
    parser.add_argument("--cached-logits-dir", type=Path, default=None)
    parser.add_argument("--teacher-cot-jsonl", type=Path, default=None)
    parser.add_argument("--sft-jsonl", type=Path, default=None)
    parser.add_argument("--extra-sft-jsonl", type=Path, default=None)
    parser.add_argument("--extra-sft-repeat", type=int, default=2)
    parser.add_argument("--extra-code-rlvr-jsonl", type=Path, default=None)
    parser.add_argument(
        "--grpo-domain-schedule",
        type=str,
        default="math,code,math,code,ifeval,math,code,ifeval,vertical_qa,search_qa,faitheval,tool_call",
    )
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--slot1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--wp1-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/wp1_1.7b"))
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=128.0)
    parser.add_argument("--sft-steps", type=int, default=450)
    parser.add_argument("--sft-lr", type=float, default=6e-5)
    parser.add_argument("--sft-grad-accum", type=int, default=16)
    parser.add_argument("--kl-anchor-weight", type=float, default=0.35)
    parser.add_argument("--grpo-steps", type=int, default=45)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-coef", type=float, default=0.15)
    parser.add_argument("--grpo-max-new-tokens", type=int, default=512)
    parser.add_argument("--cleanup-ckpts", action="store_true")
    parser.add_argument("--max-wall-minutes", type=float, default=120.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        if args.stage == "sft_only":
            _run_sft_stage(args, device, guard)
        else:
            _run_grpo_stage(args, device, guard)


if __name__ == "__main__":
    main()
