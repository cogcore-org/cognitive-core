#!/usr/bin/env python3
"""Extract clean text-only Qwen3_5ForCausalLM from multimodal Qwen3.5 VLM and verify logit parity + speed."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import safe_open, save_file
from transformers import (
    AutoConfig,
    AutoTokenizer,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
)

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _resolve_local_snapshot(src_model_id: str) -> Path | None:
    p = Path(src_model_id).expanduser()
    if p.exists() and p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(src_model_id, local_files_only=True))
    except Exception:
        return None


def _extract_streaming_shards(src_dir: Path, out_dir: Path, text_cfg: Qwen3_5TextConfig, tok) -> dict[str, object]:
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names: list[str] = []
        seen_shards: set[str] = set()
        for shard_name in index_data.get("weight_map", {}).values():
            if shard_name not in seen_shards:
                seen_shards.add(shard_name)
                shard_names.append(shard_name)
        shard_files = [src_dir / s for s in shard_names]
    else:
        single = src_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors(.index.json) found under {src_dir}")
        shard_files = [single]

    tmp_shards: list[tuple[Path, list[str], int]] = []
    total_size = 0
    for idx, sf in enumerate(shard_files):
        shard_sd: dict[str, torch.Tensor] = {}
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    new_k = "model." + k[len("model.language_model.") :]
                elif k == "lm_head.weight":
                    new_k = k
                else:
                    continue
                shard_sd[new_k] = f.get_tensor(k).to(torch.bfloat16).contiguous()
        if not shard_sd:
            continue
        tmp_path = out_dir / f".tmp_part_{idx:05d}.safetensors"
        save_file(shard_sd, str(tmp_path), metadata={"format": "pt"})
        shard_bytes = sum(t.numel() * t.element_size() for t in shard_sd.values())
        total_size += shard_bytes
        tmp_shards.append((tmp_path, list(shard_sd.keys()), shard_bytes))
        print(f"[Extract:shards] Processed {sf.name} -> {len(shard_sd)} text tensors ({shard_bytes / 1e9:.2f} GB)", flush=True)
        del shard_sd
        gc.collect()

    if not tmp_shards:
        raise RuntimeError(f"No text weights extracted from {src_dir}")

    weight_map: dict[str, str] = {}
    n_shards = len(tmp_shards)
    if n_shards == 1:
        final_name = "model.safetensors"
        tmp_shards[0][0].replace(out_dir / final_name)
        for k in tmp_shards[0][1]:
            weight_map[k] = final_name
    else:
        for i, (tmp_p, keys, _sz) in enumerate(tmp_shards, start=1):
            final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            tmp_p.replace(out_dir / final_name)
            for k in keys:
                weight_map[k] = final_name
        out_index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(out_index, indent=2), encoding="utf-8")

    text_cfg.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return {"method": "streaming_shards", "shards_written": n_shards, "total_text_bytes": total_size}


def extract_text_model(
    src_model_id: str,
    out_dir: Path,
    verify_parity: bool = True,
    streaming_shards: bool = False,
) -> dict[str, object]:
    out_dir = out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    full_cfg = AutoConfig.from_pretrained(src_model_id, local_files_only=True)
    text_cfg_dict = full_cfg.text_config.to_dict() if hasattr(full_cfg, "text_config") else full_cfg.to_dict()
    text_cfg_dict["architectures"] = ["Qwen3_5ForCausalLM"]
    text_cfg = Qwen3_5TextConfig(**text_cfg_dict)

    tok = AutoTokenizer.from_pretrained(src_model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Solve 17 * 24 step by step briefly."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    )
    if isinstance(prompt_ids, dict) or hasattr(prompt_ids, "get"):
        prompt_ids = prompt_ids["input_ids"]
    if not isinstance(prompt_ids, torch.Tensor):
        prompt_ids = torch.tensor([prompt_ids], dtype=torch.long)

    src_snapshot = _resolve_local_snapshot(src_model_id)
    total_shard_bytes = sum(p.stat().st_size for p in src_snapshot.glob("*.safetensors")) if src_snapshot else 0
    use_streaming = bool(streaming_shards or (not verify_parity and src_snapshot is not None) or total_shard_bytes > 12 * 1024**3)

    vlm_logits = None
    if use_streaming and src_snapshot is not None:
        _extract_streaming_shards(src_snapshot, out_dir, text_cfg, tok)
    else:
        if verify_parity:
            vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
                src_model_id, dtype=torch.bfloat16, local_files_only=True
            ).to(device).eval()
            with torch.no_grad():
                vlm_logits = vlm(input_ids=prompt_ids.to(device)).logits[:, -1, :].float().cpu()
            src_sd = vlm.state_dict()
            text_sd: dict[str, torch.Tensor] = {}
            for k, v in src_sd.items():
                if k.startswith("model.language_model."):
                    new_k = "model." + k[len("model.language_model.") :]
                    text_sd[new_k] = v.detach().cpu().to(torch.bfloat16)
                elif k == "lm_head.weight":
                    text_sd[k] = v.detach().cpu().to(torch.bfloat16)
            del vlm
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
                src_model_id, dtype=torch.bfloat16, local_files_only=True
            )
            src_sd = vlm.state_dict()
            text_sd = {}
            for k, v in src_sd.items():
                if k.startswith("model.language_model."):
                    text_sd["model." + k[len("model.language_model.") :]] = v.detach().cpu().to(torch.bfloat16)
                elif k == "lm_head.weight":
                    text_sd[k] = v.detach().cpu().to(torch.bfloat16)
            del vlm
            gc.collect()

        with torch.device("meta"):
            txt_model = Qwen3_5ForCausalLM(text_cfg)
        txt_model.load_state_dict(text_sd, strict=False, assign=True)
        txt_model.model.rotary_emb = type(txt_model.model.rotary_emb)(config=text_cfg)
        if getattr(text_cfg, "tie_word_embeddings", True):
            txt_model.tie_weights()
        txt_model.save_pretrained(str(out_dir), safe_serialization=True)
        tok.save_pretrained(str(out_dir))
        del txt_model, text_sd
        gc.collect()

    # Reload via Qwen3_5ForCausalLM to verify weights load cleanly and measure greedy decode speed
    reloaded = Qwen3_5ForCausalLM.from_pretrained(str(out_dir), dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    n_params = sum(p.numel() for p in reloaded.parameters())
    max_logit_diff = None
    with torch.no_grad():
        inp = prompt_ids.to(device)
        if vlm_logits is not None:
            txt_logits = reloaded(input_ids=inp).logits[:, -1, :].float().cpu()
            max_logit_diff = float((vlm_logits - txt_logits).abs().max().item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = reloaded.generate(inp, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    n_gen = int(gen.shape[1] - prompt_ids.shape[1])
    sample_txt = tok.decode(gen[0, prompt_ids.shape[1] :], skip_special_tokens=True)

    summary = {
        "src_model_id": src_model_id,
        "out_dir": str(out_dir),
        "params": n_params,
        "num_layers": int(text_cfg.num_hidden_layers),
        "intermediate_size": int(text_cfg.intermediate_size),
        "streaming_shards": use_streaming,
        "max_logit_diff_vs_vlm": max_logit_diff,
        "gen_tokens": n_gen,
        "tok_per_sec": round(n_gen / max(1e-6, dt), 2),
        "sample_output": sample_txt[:200],
    }
    (out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--streaming-shards", action="store_true")
    args = parser.parse_args()
    extract_text_model(
        args.src,
        args.out_dir,
        verify_parity=not args.no_verify,
        streaming_shards=args.streaming_shards,
    )


if __name__ == "__main__":
    main()
