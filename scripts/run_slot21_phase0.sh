#!/usr/bin/env bash
# Slot 21 Phase-0: Uniform Contrastive Fact-Stripping Sweep & Controlled Minitron Ablation
set -euo pipefail

STOP_BEFORE="${1:-15:45}"

export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
TEACHER="/home/moy/llm/models/cognitive-core/qwen3.5_9b_text"
LOGITS_DIR="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b/teacher_logits_k64"
OUT="/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2"

mkdir -p "$OUT" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "$OUT/phase0.log"
}

run_p0_candidate() {
    local name="$1"
    local method="$2"
    local alpha="$3"
    local sched="$4"
    local max_wall="$5"
    local cand_dir="$OUT/$name"
    local healed="$cand_dir/healed_model"
    local eval_json="$OUT/eval_${name}_n50.json"

    if [ -f "$healed/pruning_report.json" ]; then
        log_msg "[SKIP-PRUNE] $name already built at $healed"
    else
        log_msg "[START-PRUNE] $name (method=$method alpha=$alpha schedule=$sched)"
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
            --teacher-id "$TEACHER" \
            --prune-method "$method" \
            --contrastive-alpha "$alpha" \
            --schedule "$sched" \
            --align-multiple 128 \
            --cached-logits-dir "$LOGITS_DIR" \
            --lora-rank 64 --lora-alpha 128 \
            --kl-weight 0.85 --learning-rate 1.5e-4 \
            --batch-size 1 --grad-accum 8 --max-length 640 \
            --code-calib-weight 2 --cleanup-ckpts \
            --out-dir "$cand_dir" \
            --max-wall-minutes "$max_wall" \
            --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$OUT/phase0.log"
    fi

    if [ -f "$eval_json" ] && "$PYTHON" -c "import json; d=json.loads(open('$eval_json').read()); assert 'pillar_a' in d and 'pillar_d' in d" 2>/dev/null; then
        log_msg "[SKIP-EVAL] $name already evaluated at $eval_json"
    else
        log_msg "[START-EVAL] $name n=50 gate slice + vanilla drop-in verify"
        "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$healed" \
            --pillars A,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
            --max-per-task 50 --code-max-tokens 512 --math-max-tokens 1024 \
            --out-json "$eval_json" \
            --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$OUT/phase0.log"
    fi
}

# 1. Contrastive Uniform 35% (intermediate=7936)
run_p0_candidate "p0_u35_contrastive" "ratio_wanda_contrastive" "0.35" "0.35:150" "90"

# 2. Contrastive Uniform 45% (intermediate=6656)
run_p0_candidate "p0_u45_contrastive" "ratio_wanda_contrastive" "0.35" "0.25:75,0.45:150" "120"

# 3. Controlled Minitron-Style Ablation at 35% (no contrastive trivia penalty)
run_p0_candidate "p0_u35_wanda_reason" "wanda_reason" "0.35" "0.35:150" "90"

# Evaluate winner gate and run fallback probe if needed
"$PYTHON" - <<'PY'
import json
from pathlib import Path
import subprocess, sys, os
import torch
from transformers import AutoModelForCausalLM

OUT = Path("/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2")
cands = ["p0_u35_contrastive", "p0_u45_contrastive", "p0_u35_wanda_reason"]

def verify_vanilla_and_read(name: str) -> dict:
    healed = OUT / name / "healed_model"
    ev = json.loads((OUT / f"eval_{name}_n50.json").read_text())
    rep = json.loads((healed / "pruning_report.json").read_text())
    # Pure vanilla HF AutoModelForCausalLM check directly on GPU (zero cogcore imports, zero host RAM spike!)
    m = AutoModelForCausalLM.from_pretrained(str(healed), dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cuda:0")
    widths = sorted({int(l.mlp.down_proj.in_features) for l in m.model.layers})
    params = sum(p.numel() for p in m.parameters())
    del m
    torch.cuda.empty_cache()
    pa = ev.get("pillar_a", {})
    pd = ev.get("pillar_d", {})
    return {
        "name": name,
        "healed_model": str(healed),
        "params": params,
        "uniform": len(widths) == 1,
        "width": widths[0] if len(widths) == 1 else widths,
        "div_128": len(widths) == 1 and (widths[0] % 128 == 0),
        "triviaqa": pa.get("triviaqa_closed", {}).get("em"),
        "nq": pa.get("nq_closed", {}).get("em"),
        "gsm8k": pd.get("gsm8k", {}).get("acc"),
        "math500": pd.get("math500", {}).get("acc"),
        "humaneval_plus": pd.get("humaneval_plus", {}).get("pass@1"),
    }

results = [verify_vanilla_and_read(c) for c in cands]

u35 = results[0]
u45 = results[1]

def passes_gate(r: dict) -> bool:
    return (
        r["uniform"]
        and r["div_128"]
        and (r["triviaqa"] is not None and r["triviaqa"] <= 0.15)
        and (r["math500"] is not None and r["math500"] >= 0.64)
    )

winner = None
# Prefer most compact contrastive candidate passing gate (u45 > u35)
if passes_gate(u45):
    winner = u45
elif passes_gate(u35):
    winner = u35
elif (u35["triviaqa"] or 1.0) > 0.18 and (u45["math500"] or 0.0) < 0.62:
    # Run fallback u40 probe as specified in plan
    subprocess.run([
        "/home/moy/llm/envs/train/bin/python",
        "scripts/slot1_pareto_iterative_prune.py",
        "--teacher-id", "/home/moy/llm/models/cognitive-core/qwen3.5_9b_text",
        "--prune-method", "ratio_wanda_contrastive",
        "--contrastive-alpha", "0.50",
        "--schedule", "0.25:75,0.40:150",
        "--align-multiple", "128",
        "--cached-logits-dir", "/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b/teacher_logits_k64",
        "--lora-rank", "64", "--lora-alpha", "128",
        "--kl-weight", "0.85", "--learning-rate", "1.5e-4",
        "--batch-size", "1", "--grad-accum", "8", "--max-length", "640",
        "--code-calib-weight", "2", "--cleanup-ckpts",
        "--out-dir", str(OUT / "p0_u40_contrastive"),
        "--max-wall-minutes", "120",
        "--stop-before-local", "15:45",
    ], check=True)
    subprocess.run([
        "/home/moy/llm/envs/train/bin/python",
        "scripts/slot1_eval_4pillar.py",
        "--model-type", "stock_instruct", "--model-id", str(OUT / "p0_u40_contrastive/healed_model"),
        "--pillars", "A,D", "--tasks", "triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus",
        "--max-per-task", "50", "--code-max-tokens", "512", "--math-max-tokens", "1024",
        "--out-json", str(OUT / "eval_p0_u40_contrastive_n50.json"),
        "--max-wall-minutes", "45",
        "--stop-before-local", "15:45",
    ], check=True)
    results.append(verify_vanilla_and_read("p0_u40_contrastive"))

if winner is None:
    contrastive_only = [r for r in results if "wanda_reason" not in r["name"]]
    # Choose best trade-off if strict gate not hit yet before deep KL healing
    viable = [r for r in contrastive_only if (r["triviaqa"] or 1.0) <= 0.22 and (r["math500"] or 0.0) >= 0.55]
    if viable:
        # Rank by lowest params among viable contrastive candidates, breaking ties on math500
        winner = sorted(viable, key=lambda r: (r["params"], -(r["math500"] or 0.0)))[0]
    else:
        winner = sorted(contrastive_only, key=lambda r: ((r["triviaqa"] or 1.0) - (r["math500"] or 0.0)))[0]

summary = {"candidates": results, "winner": winner}
(OUT / "phase0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("=== PHASE-0 SUMMARY ===", flush=True)
print(json.dumps(summary, indent=2), flush=True)
PY
