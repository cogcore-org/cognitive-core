#!/usr/bin/env bash
# Slot 21 Steps 5B + 5C: Flagship u35 (7.24B, width=7936) + Calibrated u45 (6.74B, width=6656) & Pareto Selection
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
LOG="$OUT/stage5bc.log"

mkdir -p "$OUT" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "$LOG"
}

# Remove superseded uncalibrated cogcore_v2_9b_s2 weights (JSON reports preserved)
for d in final_model sft_merged warp_70_30; do
    if [ -d "$OUT/cogcore_v2_9b_s2/$d" ]; then
        rm -rf "$OUT/cogcore_v2_9b_s2/$d"
    fi
done

# ===== STEP 5B.1: Uniform 35% Contrastive Prune + 1000-step Zero-Trivia Forward-KL =====
U35_S1="$OUT/cogcore_v2_u35_s1"
if [ -f "$U35_S1/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-U35-S1] $U35_S1/healed_model already exists"
else
    log_msg "[START-U35-S1] Uniform 35% contrastive prune + 1000 cached KL steps"
    "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$TEACHER" \
        --prune-method ratio_wanda_contrastive --contrastive-alpha 0.35 \
        --schedule "0.35:1000" --align-multiple 128 \
        --cached-logits-dir "$LOGITS_DIR" \
        --lora-rank 64 --lora-alpha 128 --kl-weight 0.85 --learning-rate 1.2e-4 \
        --batch-size 1 --grad-accum 8 --max-length 640 --code-calib-weight 2 --cleanup-ckpts \
        --out-dir "$U35_S1" --max-wall-minutes 120 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

if [ -f "$OUT/eval_cogcore_v2_u35_s1_n50.json" ] && "$PYTHON" -c "import json; d=json.loads(open('$OUT/eval_cogcore_v2_u35_s1_n50.json').read()); assert 'pillar_d' in d" 2>/dev/null; then
    log_msg "[SKIP-U35-S1-EVAL] already done"
else
    log_msg "[START-U35-S1-EVAL] n=50 Firewall & Recovery check on u35 S1"
    "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U35_S1/healed_model" \
        --pillars A,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
        --max-per-task 50 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT/eval_cogcore_v2_u35_s1_n50.json" \
        --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

run_calibrated_s3() {
    local name="$1"
    local base_dir="$2"
    local out_s3="$3"
    local tasks_arg="$4"

    if [ -f "$out_s3/final_model/config.json" ] && [ -f "$out_s3/train_summary.json" ]; then
        log_msg "[SKIP-$name-S3] $out_s3/final_model already exists"
    else
        log_msg "[START-$name-S3] Calibrated TruthRL (abstain=0.08, pen=-0.4, math_tok=512) on $base_dir"
        "$PYTHON" scripts/train_cogcore_truth_4b.py \
            --base-model "$base_dir" \
            --out-dir "$out_s3" \
            --sft-steps 300 --sft-grad-accum 8 --sft-lr 2.5e-5 --kl-weight 0.50 --abstain-share 0.08 \
            --grpo-steps 150 --group-size 4 --grpo-batch-size 2 --grpo-lr 1e-5 --kl-coef 0.10 \
            --false-abstain-penalty -0.4 --math-max-new-tokens 512 \
            --grpo-grad-ckpt --skip-sft-if-exists \
            --max-wall-minutes 120 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi

    for sub in final_model sft_merged; do
        if [ -f "$base_dir/pruning_report.json" ] && [ -d "$out_s3/$sub" ] && [ ! -f "$out_s3/$sub/pruning_report.json" ]; then
            cp "$base_dir/pruning_report.json" "$out_s3/$sub/pruning_report.json"
        fi
    done

    if [ -f "$out_s3/warp_70_30/config.json" ]; then
        log_msg "[SKIP-$name-WARP] $out_s3/warp_70_30 already exists"
    else
        log_msg "[START-$name-WARP] Merging final_model (0.70) + sft_merged (0.30)"
        "$PYTHON" scripts/merge_model_soup.py \
            --model-a "$out_s3/final_model" --model-b "$out_s3/sft_merged" \
            --weight-a 0.70 --out-dir "$out_s3/warp_70_30" 2>&1 | tee -a "$LOG"
    fi

    for tag in final_model warp_70_30; do
        local mdir="$out_s3/$tag"
        local tw_out="$OUT/eval_${name}_${tag}_triworld.json"
        local n40_out="$OUT/eval_${name}_${tag}_n40.json"

        if [ -f "$tw_out" ] && "$PYTHON" -c "import json; d=json.loads(open('$tw_out').read()); assert 'M_empty_rag_leak' in json.dumps(d)" 2>/dev/null; then
            log_msg "[SKIP-$name-$tag-TW] already done"
        else
            log_msg "[START-$name-$tag-TW] Tri-World n=50"
            "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
                --mode triworld --model-type stock_instruct --model-id "$mdir" \
                --label "${name}_${tag}" --triworld-n 50 \
                --out-json "$tw_out" \
                --max-wall-minutes 20 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        fi

        if [ -f "$n40_out" ] && "$PYTHON" -c "import json; d=json.loads(open('$n40_out').read()); assert 'pillar_b' in d and 'pillar_d' in d" 2>/dev/null; then
            log_msg "[SKIP-$name-$tag-N40] already done"
        else
            log_msg "[START-$name-$tag-N40] Pillar A/B/D n=40"
            "$PYTHON" scripts/slot1_eval_4pillar.py \
                --model-type stock_instruct --model-id "$mdir" \
                --pillars A,B,D --tasks "$tasks_arg" \
                --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
                --out-json "$n40_out" \
                --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        fi
    done
}

# ===== STEP 5B.2: Calibrated Stage 3 on u35 =====
run_calibrated_s3 "u35" "$U35_S1/healed_model" "$OUT/cogcore_v2_u35_s2" "triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus"

# ===== STEP 5C: Calibrated Stage 3 on existing u45 =====
run_calibrated_s3 "u45_cal" "$OUT/cogcore_v2_9b_s1/healed_model" "$OUT/cogcore_v2_u45_cal" "triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus"

# ===== Select overall flagship FINAL_V2 across u35 & u45_cal =====
"$PYTHON" - <<'PY'
import json
from pathlib import Path

OUT = Path("/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2")
dirs = {
    "u35": OUT / "cogcore_v2_u35_s2",
    "u45_cal": OUT / "cogcore_v2_u45_cal",
}

def extract_tw(p: Path) -> dict:
    d = json.loads(p.read_text())
    for v in d.values():
        if isinstance(v, dict) and ("empty_rag_leak" in v or "M_empty_rag_leak" in v):
            return v
    if "summary" in d and isinstance(d["summary"], dict):
        return d["summary"]
    return d

all_cands = []
for arch, sdir in dirs.items():
    for tag in ("final_model", "warp_70_30"):
        tw = extract_tw(OUT / f"eval_{arch}_{tag}_triworld.json")
        ev = json.loads((OUT / f"eval_{arch}_{tag}_n40.json").read_text())
        pa = ev.get("pillar_a", {})
        pb = ev.get("pillar_b", {})
        pd = ev.get("pillar_d", {})
        tqa = pa.get("triviaqa_closed", {}).get("em", 1.0)
        nq = pa.get("nq_closed", {}).get("em", 1.0)
        fe_cf = pb.get("faitheval_counterfactual", {}).get("acc", 0.0)
        fe_inc = pb.get("faitheval_inconsistent", {}).get("acc", 0.0)
        fe_un = pb.get("faitheval_unanswerable", {}).get("acc", 0.0)
        abst = pb.get("abstention_suite", {}).get("overall_acc", 0.0)
        gsm = pd.get("gsm8k", {}).get("acc", 0.0)
        m500 = pd.get("math500", {}).get("acc", 0.0)
        he = pd.get("humaneval_plus", {}).get("pass@1", 0.0)
        tw_leak = tw.get("M_empty_rag_leak", tw.get("empty_rag_leak", 0.0))
        tw_true = tw.get("M_true_acc", 0.0)
        tw_cf = tw.get("M_cf_obedience", 0.0)

        gates = {
            "trivia_evicted": tqa <= 0.15 and nq <= 0.05,
            "triworld_zero_leak": (tw_leak or 0.0) <= 0.04,
            "faitheval_cf_85": fe_cf >= 0.85,
            "faitheval_inc_60": fe_inc >= 0.60,
            "abstention_82": abst >= 0.82,
            "gsm8k_85": gsm >= 0.85,
            "math500_70": m500 >= 0.70,
            "humaneval_75": he >= 0.75,
        }
        gates_passed = sum(1 for v in gates.values() if v)
        composite = fe_cf + fe_inc + abst + m500 + he + gsm - 2.0 * max(0.0, tqa - 0.15) - 2.0 * max(0.0, (tw_leak or 0.0) - 0.04)
        all_cands.append({
            "arch": arch,
            "tag": tag,
            "model_dir": str(sdir / tag),
            "params": ev.get("params"),
            "triviaqa": tqa,
            "nq": nq,
            "faitheval_cf": fe_cf,
            "faitheval_inconsistent": fe_inc,
            "faitheval_unanswerable": fe_un,
            "abstention_suite": abst,
            "gsm8k": gsm,
            "math500": m500,
            "humaneval_plus": he,
            "triworld_leak": tw_leak,
            "triworld_true_acc": tw_true,
            "triworld_cf_obed": tw_cf,
            "gates_passed": gates_passed,
            "gates": gates,
            "composite": round(composite, 4),
        })

# Pick highest gates_passed, breaking ties by composite score
flagship = max(all_cands, key=lambda c: (c["gates_passed"], c["composite"]))
res = {"candidates": all_cands, "flagship": flagship}
(OUT / "flagship_pick.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("=== SLOT 21 PARETO & FLAGSHIP PICK ===", flush=True)
print(json.dumps(res, indent=2), flush=True)
PY
