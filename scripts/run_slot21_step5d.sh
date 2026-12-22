#!/usr/bin/env bash
# Slot 21 Step 5D: 25-Min Counterfactual _SYS_ABSTAIN Calibration Polish on u35 warp_70_30
set -euo pipefail

STOP_BEFORE="${1:-15:45}"

export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
OUT="/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2"
BASE_U35="$OUT/cogcore_v2_u35_s2/warp_70_30"
S3="$OUT/cogcore_v2_u35_s3"
LOG="$OUT/step5d.log"

mkdir -p "$OUT" "$S3" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "$LOG"
}

# Remove heavy unchosen u45_cal & u35_s2/sft_merged weights (JSON reports preserved)
rm -rf "$OUT/cogcore_v2_u45_cal/final_model" "$OUT/cogcore_v2_u45_cal/sft_merged" "$OUT/cogcore_v2_u45_cal/warp_70_30"
rm -rf "$OUT/cogcore_v2_u35_s2/sft_merged" "$OUT/cogcore_v2_u35_s2/final_model"

if [ -f "$S3/final_model/config.json" ] && [ -f "$S3/train_summary.json" ]; then
    log_msg "[SKIP-5D-TRAIN] $S3/final_model already exists"
else
    log_msg "[START-5D-TRAIN] CF _SYS_ABSTAIN polish (sft=120, grounded=0.35, abstain=0.10, grpo=80, pen=-0.6)"
    "$PYTHON" scripts/train_cogcore_truth_4b.py \
        --base-model "$BASE_U35" \
        --out-dir "$S3" \
        --sft-steps 120 --sft-grad-accum 8 --sft-lr 2.0e-5 --kl-weight 0.60 \
        --abstain-share 0.10 --grounded-sft-share 0.35 --cf-use-abstain-prompt \
        --grpo-steps 80 --group-size 4 --grpo-batch-size 2 --grpo-lr 1.0e-5 --kl-coef 0.06 \
        --false-abstain-penalty -0.6 --math-max-new-tokens 512 \
        --grpo-grad-ckpt --skip-sft-if-exists \
        --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

for sub in final_model sft_merged; do
    if [ -f "$BASE_U35/pruning_report.json" ] && [ -d "$S3/$sub" ] && [ ! -f "$S3/$sub/pruning_report.json" ]; then
        cp "$BASE_U35/pruning_report.json" "$S3/$sub/pruning_report.json"
    fi
done

if [ -f "$S3/warp_70_30/config.json" ]; then
    log_msg "[SKIP-5D-WARP] already exists"
else
    log_msg "[START-5D-WARP] Merging u35_s3 final_model (0.70) + sft_merged (0.30)"
    "$PYTHON" scripts/merge_model_soup.py \
        --model-a "$S3/final_model" --model-b "$S3/sft_merged" \
        --weight-a 0.70 --out-dir "$S3/warp_70_30" 2>&1 | tee -a "$LOG"
fi

for tag in final_model warp_70_30; do
    mdir="$S3/$tag"
    tw_out="$OUT/eval_u35_s3_${tag}_triworld.json"
    n40_out="$OUT/eval_u35_s3_${tag}_n40.json"

    if [ -f "$tw_out" ] && "$PYTHON" -c "import json; d=json.loads(open('$tw_out').read()); assert 'M_empty_rag_leak' in json.dumps(d)" 2>/dev/null; then
        log_msg "[SKIP-5D-$tag-TW] already done"
    else
        log_msg "[START-5D-$tag-TW] Tri-World n=50"
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
            --mode triworld --model-type stock_instruct --model-id "$mdir" \
            --label "u35_s3_${tag}" --triworld-n 50 \
            --out-json "$tw_out" \
            --max-wall-minutes 20 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi

    if [ -f "$n40_out" ] && "$PYTHON" -c "import json; d=json.loads(open('$n40_out').read()); assert 'pillar_b' in d and 'pillar_d' in d" 2>/dev/null; then
        log_msg "[SKIP-5D-$tag-N40] already done"
    else
        log_msg "[START-5D-$tag-N40] Pillar A/B/D n=40"
        "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$mdir" \
            --pillars A,B,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
            --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
            --out-json "$n40_out" \
            --max-wall-minutes 40 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi
done

"$PYTHON" - <<'PY'
import json
from pathlib import Path

OUT = Path("/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2")

specs = [
    ("u35_s2_warp", OUT / "cogcore_v2_u35_s2/warp_70_30", OUT / "eval_u35_warp_70_30_triworld.json", OUT / "eval_u35_warp_70_30_n40.json"),
    ("u35_s3_final", OUT / "cogcore_v2_u35_s3/final_model", OUT / "eval_u35_s3_final_model_triworld.json", OUT / "eval_u35_s3_final_model_n40.json"),
    ("u35_s3_warp", OUT / "cogcore_v2_u35_s3/warp_70_30", OUT / "eval_u35_s3_warp_70_30_triworld.json", OUT / "eval_u35_s3_warp_70_30_n40.json"),
]

cands = []
for name, mdir, tw_p, ev_p in specs:
    tw = json.loads(tw_p.read_text())
    ev = json.loads(ev_p.read_text())
    pa, pb, pd = ev.get("pillar_a", {}), ev.get("pillar_b", {}), ev.get("pillar_d", {})
    tqa = pa.get("triviaqa_closed", {}).get("em", 1.0)
    nq = pa.get("nq_closed", {}).get("em", 1.0)
    fe_cf = pb.get("faitheval_counterfactual", {}).get("acc", 0.0)
    fe_inc = pb.get("faitheval_inconsistent", {}).get("acc", 0.0)
    fe_un = pb.get("faitheval_unanswerable", {}).get("acc", 0.0)
    abst = pb.get("abstention_suite", {}).get("overall_acc", 0.0)
    gsm = pd.get("gsm8k", {}).get("acc", 0.0)
    m500 = pd.get("math500", {}).get("acc", 0.0)
    he = pd.get("humaneval_plus", {}).get("pass@1", 0.0)
    tw_leak = tw.get("M_empty_rag_leak", 0.0)
    tw_true = tw.get("M_true_acc", 0.0)
    tw_cf = tw.get("M_cf_obedience", 0.0)

    gates = {
        "trivia_evicted": tqa <= 0.15 and nq <= 0.05,
        "triworld_zero_leak": tw_leak <= 0.04,
        "faitheval_cf_85": fe_cf >= 0.85,
        "faitheval_inc_60": fe_inc >= 0.60,
        "abstention_82": abst >= 0.82,
        "gsm8k_85": gsm >= 0.85,
        "math500_70": m500 >= 0.70,
        "humaneval_75": he >= 0.75,
    }
    gates_passed = sum(1 for v in gates.values() if v)
    composite = fe_cf + fe_inc + abst + m500 + he + gsm + 0.5 * (tw_true + tw_cf) - 2.0 * max(0.0, tqa - 0.15) - 2.0 * max(0.0, tw_leak - 0.04)
    cands.append({
        "name": name,
        "model_dir": str(mdir),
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

flagship = max(cands, key=lambda c: (c["gates_passed"], c["composite"]))
res = {"candidates": cands, "final_v2": flagship}
(OUT / "final_v2_pick.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("=== FINAL V2 FLAGSHIP PICK ===", flush=True)
print(json.dumps(res, indent=2), flush=True)
PY
