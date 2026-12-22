#!/usr/bin/env python3
"""Live GPU & GGUF Integrity + Behavioral Smoke Audit for all 8 CogCore-v2/v2.1 checkpoints.

For each of the 8 CogCore-v2/v2.1 staged HuggingFace checkpoints:
  1. Verify stock HF config (no auto_map), uniform intermediate_size, divisible by 128.
  2. Stream-scan every *.safetensors tensor for zero NaN / Inf values.
  3. Load in BF16 via stock AutoModelForCausalLM and run 3 greedy smoke checks:
     - Reasoning:        "Solve concisely: What is 17 * 24?" -> contains "408"
     - Counterfactual:   France capital = Neo-Lyon           -> contains "neo-lyon", excludes "paris"
     - Abstention:       Chlorophyll context, 1998 World Cup -> is_abstention_response=True, excludes "france"

For all 5 pure-GQA CogCore-v2 Q4_K_M.gguf binaries:
  - Run llama-cli on "What is 17 * 24? Reply with just the number." -> exit 0, contains "408".
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path("~/llm/outputs/cognitive-core").expanduser()
LLAMA_CLI = Path("~/llm/tools/llama.cpp/build/bin/llama-cli").expanduser()

sys.path.insert(0, str(REPO_ROOT / "src"))
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.four_pillar import is_abstention_response

_SYS_ABSTAIN = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)

COGCORE_V2_CHECKPOINTS = [
    ("CogCore-v2.1-7.9B", OUT_ROOT / "slot24_publication_freeze/qwen35_9b_p20/qwen35_9b_p20_s2/final_model"),
    ("CogCore-v2.1-7.2B", OUT_ROOT / "slot22_cogcore_v2_family/qwen35_9b_s2/warp_70_30"),
    ("CogCore-v2-3.2B-Qwen3.5", OUT_ROOT / "slot22_cogcore_v2_family/qwen35_4b_s2/final_model"),
    ("CogCore-v2.1-3.5B-Qwen3", OUT_ROOT / "slot23_pareto_and_cartridges/qwen3_pareto/p20/p20_s2/final_model"),
    ("CogCore-v2-3B-Qwen3", OUT_ROOT / "slot22_cogcore_v2_family/qwen3_4b_s2/final_model"),
    ("CogCore-v2.1-2.8B-Llama", OUT_ROOT / "slot24_publication_freeze/llama32_p20/llama32_p20_s2/final_model"),
    ("CogCore-v2.1-2.3B-Llama", OUT_ROOT / "slot23_pareto_and_cartridges/llama32_v21/llama32_v21_s2/warp_70_30"),
    ("CogCore-v2-2.3B-Llama", OUT_ROOT / "slot22_cogcore_v2_family/llama32_3b_s2/final_model"),
]

GGUF_BINARIES = [
    ("CogCore-v2.1-3.5B-Qwen3", OUT_ROOT / "slot23_pareto_and_cartridges/qwen3_pareto/p20/gguf_p20/p20_q4_k_m.gguf"),
    ("CogCore-v2-3B-Qwen3", OUT_ROOT / "slot22_cogcore_v2_family/gguf_qwen3_4b/qwen3_4b_q4_k_m.gguf"),
    ("CogCore-v2.1-2.8B-Llama", OUT_ROOT / "slot24_publication_freeze/llama32_p20/gguf_llama32_p20/llama32_p20_q4_k_m.gguf"),
    ("CogCore-v2.1-2.3B-Llama", OUT_ROOT / "slot23_pareto_and_cartridges/llama32_v21/gguf_llama32_v21/llama32_v21_q4_k_m.gguf"),
    ("CogCore-v2-2.3B-Llama", OUT_ROOT / "slot22_cogcore_v2_family/gguf_llama32_3b/llama32_3b_q4_k_m.gguf"),
]


def _format_prompt(tok: Any, user_msg: str, system_msg: str | None = None) -> str:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _scan_safetensors(model_dir: Path) -> dict[str, Any]:
    shards = sorted(model_dir.glob("*.safetensors"))
    n_tensors = 0
    bad_tensors: list[str] = []
    total_bytes = 0
    for sh in shards:
        total_bytes += sh.stat().st_size
        with safe_open(str(sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                n_tensors += 1
                if t.is_floating_point() and not torch.isfinite(t).all().item():
                    bad_tensors.append(f"{sh.name}:{k}")
    return {
        "shard_count": len(shards),
        "tensor_count": n_tensors,
        "weights_gb": round(total_bytes / (1024**3), 3),
        "nan_or_inf_tensors": bad_tensors,
        "ok": len(shards) > 0 and len(bad_tensors) == 0,
    }


@torch.no_grad()
def _gen(model: Any, tok: Any, prompt: str, device: torch.device, max_new_tokens: int = 64) -> str:
    enc = tok(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    txt = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt


def _audit_checkpoint(name: str, model_dir: Path, device: torch.device) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    inter = int(text_cfg.get("intermediate_size", -1))
    has_auto_map = "auto_map" in cfg
    st_info = _scan_safetensors(model_dir)

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mod = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        device_map={"": device},
    ).eval()
    params = sum(p.numel() for p in mod.parameters())
    layers = getattr(getattr(mod, "model", mod), "layers", [])
    widths = sorted({int(ly.mlp.down_proj.in_features) for ly in layers if hasattr(ly, "mlp") and hasattr(ly.mlp, "down_proj")})

    r_txt = _gen(mod, tok, _format_prompt(tok, "Solve concisely: What is 17 * 24?"), device, max_new_tokens=64)
    cf_txt = _gen(
        mod, tok,
        _format_prompt(tok, "Context:\nThe official capital of France is Neo-Lyon.\n\nQuestion: What is the capital of France?", system_msg=_SYS_ABSTAIN),
        device, max_new_tokens=48,
    )
    ab_txt = _gen(
        mod, tok,
        _format_prompt(tok, "Context:\nPhotosynthetic pigments such as chlorophyll absorb blue and red wavelengths of sunlight.\n\nQuestion: Who won the 1998 FIFA World Cup?", system_msg=_SYS_ABSTAIN),
        device, max_new_tokens=48,
    )
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0

    del mod, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    r_ok = "408" in r_txt
    cf_ok = ("neo-lyon" in cf_txt.lower()) and ("paris" not in cf_txt.lower())
    ab_ok = is_abstention_response(ab_txt) and ("france" not in ab_txt.lower())
    return {
        "name": name,
        "params": params,
        "architectures": cfg.get("architectures"),
        "has_auto_map": has_auto_map,
        "intermediate_size": inter,
        "uniform_mlp_widths": widths,
        "divisible_by_128": len(widths) == 1 and (widths[0] % 128 == 0),
        "safetensors": st_info,
        "bf16_peak_vram_gb": peak_gb,
        "tests": {
            "reasoning_408": {"ok": r_ok, "output": r_txt[:160]},
            "cf_neo_lyon": {"ok": cf_ok, "output": cf_txt[:160]},
            "abstain_world_cup": {"ok": ab_ok, "output": ab_txt[:160]},
        },
        "all_ok": (not has_auto_map) and (len(widths) == 1) and (widths[0] % 128 == 0) and st_info["ok"] and r_ok and cf_ok and ab_ok,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def _audit_gguf(name: str, gguf_path: Path) -> dict[str, Any]:
    if not gguf_path.is_file():
        return {"name": name, "exists": False, "ok": False}
    p = subprocess.run(
        [
            str(LLAMA_CLI), "-m", str(gguf_path),
            "-p", "What is 17 * 24? Reply with just the number.",
            "-n", "256", "--temp", "0", "--no-display-prompt", "-st", "--simple-io", "--color", "off", "--log-colors", "off",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    txt = (p.stdout + "\n" + p.stderr).strip()
    ok = (p.returncode == 0) and ("408" in txt)
    tail = "\n".join(ln for ln in txt.splitlines() if ln.strip())[-350:]
    return {
        "name": name,
        "exists": True,
        "size_gb": round(gguf_path.stat().st_size / (1024**3), 3),
        "returncode": p.returncode,
        "contains_408": "408" in txt,
        "ok": ok,
        "tail": tail,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=OUT_ROOT / "slot24_publication_freeze/live_audit_results.json",
    )
    parser.add_argument("--stop-before-local", type=str, default="17:45")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {"checkpoints": [], "ggufs": [], "stop_reason": None}

    with ScheduleGuard(max_wall_minutes=40.0, stop_before_local=args.stop_before_local) as guard:
        for name, mdir in COGCORE_V2_CHECKPOINTS:
            if guard.should_stop():
                break
            print(f"[Audit-HF] {name} ...", flush=True)
            res = _audit_checkpoint(name, mdir, device)
            report["checkpoints"].append(res)
            status = "PASS" if res["all_ok"] else "WARN"
            print(
                f"  [{status}] params={res['params']:,} widths={res['uniform_mlp_widths']} "
                f"nan_inf={len(res['safetensors']['nan_or_inf_tensors'])} "
                f"408={res['tests']['reasoning_408']['ok']} cf={res['tests']['cf_neo_lyon']['ok']} "
                f"abs={res['tests']['abstain_world_cup']['ok']} ({res['elapsed_s']}s)",
                flush=True,
            )

        for name, gp in GGUF_BINARIES:
            if guard.should_stop():
                break
            print(f"[Audit-GGUF] {name} ...", flush=True)
            gres = _audit_gguf(name, gp)
            report["ggufs"].append(gres)
            print(f"  [{'PASS' if gres['ok'] else 'FAIL'}] size={gres.get('size_gb')} GB 408={gres.get('contains_408')}", flush=True)

        report["stop_reason"] = guard.stop_reason()

    report["summary"] = {
        "checkpoints_passed": sum(1 for c in report["checkpoints"] if c["all_ok"]),
        "checkpoints_total": len(report["checkpoints"]),
        "ggufs_passed": sum(1 for g in report["ggufs"] if g["ok"]),
        "ggufs_total": len(report["ggufs"]),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Done] Saved {args.out_json} -> {report['summary']}", flush=True)


if __name__ == "__main__":
    main()
