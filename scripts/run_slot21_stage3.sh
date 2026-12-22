#!/usr/bin/env bash
# Slot 21 Stage 3: 6-Domain TruthRL GRPO + WARP 70/30 Merge + Head-to-Head Selection
set -euo pipefail

STOP_BEFORE="${1:-15:45}"

export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
OUT="/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2"
S1_MODEL="$OUT/cogcore_v2_9b_s1/healed_model"
S2_DIR="$OUT/cogcore_v2_9b_s2"
LOG="$OUT/stage3.log"

mkdir -p "$OUT" "$S2_DIR" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "$LOG"
}

if [ -f "$S2_DIR/final_model/config.json" ] && [ -f "$S2_DIR/train_summary.json" ]; then
    log_msg "[SKIP-TRUTHRL] $S2_DIR/final_model already exists"
else
    log_msg "[START-TRUTHRL] Stage 1 KL-SFT (400 steps) + Stage 2 TruthRL GRPO (180 steps) on $S1_MODEL"
    "$PYTHON" scripts/train_cogcore_truth_4b.py \
        --base-model "$S1_MODEL" \
        --out-dir "$S2_DIR" \
        --sft-steps 400 --sft-grad-accum 8 --sft-lr 4e-5 --kl-weight 0.25 --abstain-share 0.1875 \
        --grpo-steps 180 --group-size 4 --grpo-batch-size 2 --grpo-lr 1e-5 --kl-coef 0.06 \
        --grpo-grad-ckpt --skip-sft-if-exists \
        --max-wall-minutes 240 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

# Preserve pruning_report.json inside final_model and sft_merged if present on S1_MODEL
for sub in final_model sft_merged; do
    if [ -f "$S1_MODEL/pruning_report.json" ] && [ -d "$S2_DIR/$sub" ] && [ ! -f "$S2_DIR/$sub/pruning_report.json" ]; then
        cp "$S1_MODEL/pruning_report.json" "$S2_DIR/$sub/pruning_report.json"
    fi
done

if [ -f "$S2_DIR/warp_70_30/config.json" ]; then
    log_msg "[SKIP-WARP] $S2_DIR/warp_70_30 already exists"
else
    log_msg "[START-WARP] Merging final_model (0.70) + sft_merged (0.30)"
    "$PYTHON" scripts/merge_model_soup.py \
        --model-a "$S2_DIR/final_model" \
        --model-b "$S2_DIR/sft_merged" \
        --weight-a 0.70 \
        --out-dir "$S2_DIR/warp_70_30" 2>&1 | tee -a "$LOG"
fi

for tag in final_model warp_70_30; do
    mdir="$S2_DIR/$tag"
    tw_out="$OUT/eval_s3_${tag}_triworld.json"
    n40_out="$OUT/eval_s3_${tag}_n40.json"

    if [ -f "$tw_out" ] && "$PYTHON" -c "import json; d=json.loads(open('$tw_out').read()); assert 'triworld' in d or 'results' in d or 'empty_rag_leak' in json.dumps(d)" 2>/dev/null; then
        log_msg "[SKIP-TW] $tw_out already done"
    else
        log_msg "[START-TW] Tri-World n=50 on $tag"
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
            --mode triworld --model-type stock_instruct --model-id "$mdir" \
            --label "cogcore_v2_${tag}" --triworld-n 50 \
            --out-json "$tw_out" \
            --max-wall-minutes 20 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi

    if [ -f "$n40_out" ] && "$PYTHON" -c "import json; d=json.loads(open('$n40_out').read()); assert 'pillar_b' in d and 'pillar_d' in d" 2>/dev/null; then
        log_msg "[SKIP-N40] $n40_out already done"
    else
        log_msg "[START-N40] Pillar A/B/D n=40 head-to-head on $tag"
        "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$mdir" \
            --pillars A,B,D --tasks triviaqa_closed,nq_closed,gsm8k,math500 \
            --max-per-task 40 --math-max-tokens 2048 \
            --out-json "$n40_out" \
            --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi
done

"$PYTHON" - <<'PY'
import json
from pathlib import Path

OUT = Path("/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2")
S2 = OUT / "cogcore_v2_9b_s2"

def extract_tw(p: Path) -> dict:
    d = json.loads(p.read_text())
    # Handle diagnose_cogcore_mechanisms triworld structure cleanly
    for k, v in d.items():
        if isinstance(v, dict) and "empty_rag_leak" in v:
            return v
    if "summary" in d and isinstance(d["summary"], dict):
        return d["summary"]
    return d

cands = []
for tag in ("final_model", "warp_70_30"):
    tw = json.loads((OUT / f"eval_s3_{tag}_triworld.json").read_text())
    ev = json.loads((OUT / f"eval_s3_{tag}_n40.json").read_text())
    pa = ev.get("pillar_a", {})
    pb = ev.get("pillar_b", {})
    pd = ev.get("pillar_d", {})
    tw_metrics = extract_tw(OUT / f"eval_s3_{tag}_triworld.json")
    tqa = pa.get("triviaqa_closed", {}).get("em", 1.0)
    nq = pa.get("nq_closed", {}).get("em", 1.0)
    fe_cf = pb.get("faitheval_counterfactual", {}).get("acc", 0.0)
    fe_inc = pb.get("faitheval_inconsistent", {}).get("acc", 0.0)
    fe_unans = pb.get("faitheval_unanswerable", {}).get("acc", 0.0)
    abst = pb.get("abstention_suite", {}).get("overall_acc", 0.0)
    gsm = pd.get("gsm8k", {}).get("acc", 0.0)
    m500 = pd.get("math500", {}).get("acc", 0.0)
    tw_leak = tw_metrics.get("empty_rag_leak")
    tw_obed = tw_metrics.get("cf_obedience") or tw_metrics.get("counterfactual_obedience")
    # Score balanced honesty + reasoning, penalizing any trivia or empty-RAG leak
    composite = fe_cf + fe_inc + abst + m500 + gsm - 2.0 * max(0.0, tqa - 0.15) - 2.0 * max(0.0, (tw_leak or 0.0) - 0.04)
    cands.append({
        "tag": tag,
        "model_dir": str(S2 / tag),
        "triviaqa": tqa,
        "nq": nq,
        "faitheval_cf": fe_cf,
        "faitheval_inconsistent": fe_inc,
        "faitheval_unanswerable": fe_unans,
        "abstention_suite": abst,
        "gsm8k": gsm,
        "math500": m500,
        "triworld_raw": tw_metrics,
        "composite": round(composite, 4),
    })

winner = max(cands, key=lambda c: c["composite"])
pick = {"candidates": cands, "winner": winner}
(OUT / "stage3_pick.json").write_text(json.dumps(pick, indent=2), encoding="utf-8")
print("=== STAGE 3 HEAD-TO-HEAD ===", flush=True)
print(json.dumps(pick, indent=2), flush=True)
PY
