#!/usr/bin/env python3
"""Precompute top-K teacher log-probabilities into disk shards for memory-free KL distillation."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard


def _encode_pair(tok, user_msg: str, completion: str, system_msg: str | None, max_length: int) -> tuple[list[int], list[int]]:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": str(system_msg)})
    msgs.append({"role": "user", "content": str(user_msg)})
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{system_msg}\n\n{user_msg}\nAssistant:" if system_msg else f"User: {user_msg}\nAssistant:"

    p_ids = list(tok(prompt, add_special_tokens=True, truncation=False)["input_ids"])
    c_ids = list(tok(f" {str(completion).strip()}", add_special_tokens=False, truncation=False)["input_ids"])
    if tok.eos_token_id is not None:
        c_ids.append(int(tok.eos_token_id))
    if len(c_ids) >= max_length:
        c_ids = c_ids[:max_length]
        p_ids = []
    elif len(p_ids) + len(c_ids) > max_length:
        keep_p = max_length - len(c_ids)
        p_ids = p_ids[-keep_p:] if keep_p > 0 else []
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-id", type=str, required=True)
    parser.add_argument("--corpus-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=640)
    parser.add_argument("--max-samples", type=int, default=24000)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--max-wall-minutes", type=float, default=60.0)
    parser.add_argument("--stop-before-local", type=str, default=None)
    args = parser.parse_args()

    seed_everything(42)
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_p = args.corpus_jsonl.expanduser()
    rows = [json.loads(ln) for ln in corpus_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = rows[: int(args.max_samples)]

    # Count already written shards for clean resume
    existing_shards = sorted(out_dir.glob("shard_*.pt"))
    already_cached = 0
    for sp in existing_shards:
        payload = torch.load(str(sp), map_location="cpu", weights_only=True)
        already_cached += len(payload)
    next_shard_idx = len(existing_shards)
    if already_cached >= len(rows):
        print(f"[CacheLogits] Already cached {already_cached}/{len(rows)} sequences; nothing to do.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.teacher_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.teacher_id, dtype=torch.bfloat16, local_files_only=True).to(device).eval()

    backbone = getattr(model, "model", model)
    lm_head = model.lm_head
    top_k = int(args.top_k)
    buf: list[dict[str, torch.Tensor]] = []
    tot_tokens = 0
    tot_seqs = already_cached
    t0 = time.perf_counter()

    def _flush_shard() -> None:
        nonlocal next_shard_idx, buf
        if not buf:
            return
        tmp_p = out_dir / f".tmp_shard_{next_shard_idx:05d}.pt"
        dst_p = out_dir / f"shard_{next_shard_idx:05d}.pt"
        torch.save(buf, str(tmp_p))
        tmp_p.replace(dst_p)
        print(
            f"[CacheLogits] Saved {dst_p.name} ({len(buf)} seqs | total {tot_seqs}/{len(rows)} | {tot_tokens:,} target toks | {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        next_shard_idx += 1
        buf.clear()
        gc.collect()

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        for row in rows[already_cached:]:
            if guard.should_stop():
                break
            ids, lbls = _encode_pair(tok, row["user_msg"], row["completion"], row.get("system_msg"), args.max_length)
            if len(ids) < 2:
                continue
            inp_t = torch.tensor([ids], dtype=torch.long, device=device)
            lbl_t = torch.tensor(lbls[1:], dtype=torch.long, device=device)
            mask = lbl_t != -100
            if not mask.any():
                continue

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, :-1, :]
            h_val = h[mask]
            n_val = int(h_val.shape[0])
            idx_chunks: list[torch.Tensor] = []
            logp_chunks: list[torch.Tensor] = []
            for c0 in range(0, n_val, 64):
                c1 = min(n_val, c0 + 64)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits_c = lm_head(h_val[c0:c1]).float()
                    logp_c = F.log_softmax(logits_c, dim=-1)
                vals, inds = torch.topk(logp_c, k=top_k, dim=-1)
                idx_chunks.append(inds.to(torch.int32).cpu())
                logp_chunks.append(vals.to(torch.float16).cpu())
            buf.append({
                "input_ids": torch.tensor(ids, dtype=torch.int32),
                "labels": torch.tensor(lbls, dtype=torch.int32),
                "top_idx": torch.cat(idx_chunks, dim=0),
                "top_logp": torch.cat(logp_chunks, dim=0),
            })
            tot_tokens += n_val
            tot_seqs += 1
            if len(buf) >= int(args.shard_size):
                _flush_shard()

        _flush_shard()
        manifest: dict[str, Any] = {
            "teacher_id": args.teacher_id,
            "corpus_jsonl": str(corpus_p),
            "top_k": top_k,
            "max_length": int(args.max_length),
            "num_shards": next_shard_idx,
            "total_sequences": tot_seqs,
            "new_target_tokens_this_run": tot_tokens,
            "stop_reason": guard.stop_reason(),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
