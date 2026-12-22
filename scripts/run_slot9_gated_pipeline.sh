#!/usr/bin/env bash
# Gate-driven, resumable, time-guarded Slot 9 pipeline:
# Phase 1: Micro-ablation gates (Scalpel + Simultaneous Layer-Drop + 4-bit NF4 parity/VRAM + Optional Dense OpenBook)
# Phase 2: Focused p5 build (50% MLP max + winning scalpel + safe layer drop + protected S2 + 0.25 S1 / 0.75 S2 soup + NF4 & TriWorld eval)

set -euo pipefail

STOP_BEFORE="15:45"
DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --dry-run)
            DRY_RUN=1
            ;;
        -h|--help)
            echo "Usage: $0 [HH:MM] [--dry-run]"
            exit 0
            ;;
        *)
            STOP_BEFORE="$arg"
            ;;
    esac
done

export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
M9B="/home/moy/llm/models/cognitive-core/qwen3.5_9b_text"
KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
DENSE_KB="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/dense_body_kb.db"
DATA_S2="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b"
OUT_S2_9B="/home/moy/llm/outputs/cognitive-core/slot2_qwen3.5_9b"
OUT_S9="/home/moy/llm/outputs/cognitive-core/slot9_p5"
LOG_FILE="$OUT_S9/slot9_pipeline.log"

P3_S1="$OUT_S2_9B/p3_mlp50_balanced/healed_model"
P3_SOUP="$OUT_S2_9B/p3_mlp50_direct_s2_soup/final_model"
P5_PRUNE="$OUT_S9/p5_pruned"
P5_S2="$OUT_S9/p5_direct_s2"
P5_SOUP="$OUT_S9/p5_soup/final_model"

mkdir -p "$OUT_S9" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    local msg="[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*"
    echo "$msg" | tee -a "$LOG_FILE"
}

minutes_until_stop() {
    local hhmm="$1"
    "$PYTHON" - "$hhmm" << 'PYEOF'
import datetime, sys
hh, mm = (int(x) for x in sys.argv[1].split(":"))
now = datetime.datetime.now()
target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
delta = (target - now).total_seconds()
if delta < -12 * 3600:
    target = target + datetime.timedelta(days=1)
    delta = (target - now).total_seconds()
print(max(0, int(delta // 60)))
PYEOF
}

eval_complete_ok() {
    local json_p="$1"
    if [ ! -f "$json_p" ]; then
        return 1
    fi
    "$PYTHON" - "$json_p" << 'PYEOF'
import json, sys
try:
    d = json.loads(open(sys.argv[1], encoding="utf-8").read())
    sys.exit(0 if d.get("stop_reason") is None else 1)
except Exception:
    sys.exit(1)
PYEOF
}

run_cmd() {
    local label="$1"
    local min_needed="$2"
    shift 2
    local mins_left
    mins_left="$(minutes_until_stop "$STOP_BEFORE")"
    if [ "$DRY_RUN" = "1" ]; then
        log_msg "[DRY-RUN] WOULD RUN ($label | need=${min_needed}m | left=${mins_left}m): $*"
        return 0
    fi
    if [ "$mins_left" -lt "$min_needed" ]; then
        log_msg "[SKIP-TIME] $label needs ${min_needed}m but only ${mins_left}m left before $STOP_BEFORE. Stopping cleanly."
        return 2
    fi
    log_msg "[START] $label (need=${min_needed}m | left=${mins_left}m)"
    "$@" 2>&1 | tee -a "$LOG_FILE"
    log_msg "[DONE] $label"
}

read_gate_val() {
    local json_p="$1"
    local key="$2"
    local default_val="$3"
    if [ "$DRY_RUN" = "1" ] || [ ! -f "$json_p" ]; then
        echo "$default_val"
        return 0
    fi
    "$PYTHON" - "$json_p" "$key" "$default_val" << 'PYEOF'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
rec = d.get("recommended") or {}
v = rec.get(sys.argv[2], sys.argv[3])
if isinstance(v, list):
    print(",".join(str(x) for x in v))
else:
    print(v)
PYEOF
}

for req in "$M9B/config.json" "$P3_S1/config.json" "$P3_SOUP/config.json" "$KB_DEFAULT" "$DATA_S2/stage2_v2_sft.jsonl"; do
    if [ ! -e "$req" ]; then
        log_msg "ERROR: Missing required input $req"
        exit 1
    fi
done

log_msg "=== Slot 9 Gated Pipeline Start (stop_before=$STOP_BEFORE | dry_run=$DRY_RUN) ==="

# ==============================================================================
# PHASE 1: FAST MICRO-ABLATION GATES (~2.5h)
# ==============================================================================
if eval_complete_ok "$OUT_S9/gate1_scalpel.json"; then
    log_msg "[SKIP-DONE] Gate 1: Scalpel ablation"
else
    run_cmd "Gate 1: Contrastive Scalpel ablation on Qwen3.5-9B" 25 \
        "$PYTHON" scripts/slot9_micro_ablations.py \
        --gate scalpel --model-id "$M9B" --samples-per-domain 32 \
        --out-json "$OUT_S9/gate1_scalpel.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S9/gate2_layer_drop.json"; then
    log_msg "[SKIP-DONE] Gate 2: Simultaneous Layer-Drop ablation"
else
    run_cmd "Gate 2: Simultaneous Linear-Attention Layer-Drop on p3" 35 \
        "$PYTHON" scripts/slot9_micro_ablations.py \
        --gate layer_drop --model-id "$P3_S1" --probe-n 24 \
        --out-json "$OUT_S9/gate2_layer_drop.json" \
        --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$OUT_S9/gate3_nf4_bench.json" ]; then
    log_msg "[SKIP-DONE] Gate 3a: Quant bench"
else
    run_cmd "Gate 3a: BF16 vs NF4 VRAM/speed parity w/ Linear4bit" 18 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode quant_bench --out-json "$OUT_S9/gate3_nf4_bench.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S9/gate3_p3_soup_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Gate 3b: p3 Soup NF4 quality check"
else
    run_cmd "Gate 3b: Eval p3 Soup in 4-bit NF4 (n=40 Pillars B,D,E)" 25 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_SOUP" --load-in-4bit \
        --pillars B,D,E --tasks gsm8k,math500,humaneval_plus,bfcl_tool_call,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S9/gate3_p3_soup_nf4_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$DENSE_KB" ] && ! eval_complete_ok "$OUT_S9/gate4_dense_openbook_n100.json"; then
    run_cmd "Gate 4: Dense Body-Text KB OpenBook ARC/MMLU (n=100)" 20 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_SOUP" \
        --pillars D --tasks arc_challenge_openbook,mmlu_redux_openbook --max-per-task 100 \
        --kb-path "$DENSE_KB" \
        --out-json "$OUT_S9/gate4_dense_openbook_n100.json" \
        --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" || true
else
    log_msg "[INFO] Gate 4: dense_body_kb.db not present or already evaluated; continuing."
fi

WIN_ALPHA="$(read_gate_val "$OUT_S9/gate1_scalpel.json" "contrastive_alpha" "0.75")"
WIN_CODE_W="$(read_gate_val "$OUT_S9/gate1_scalpel.json" "code_calib_weight" "3")"
WIN_DROP_LAYERS="$(read_gate_val "$OUT_S9/gate2_layer_drop.json" "drop_layer_indices" "4,9,13,18,22,26")"
log_msg "[GATES-LOCKED] alpha=$WIN_ALPHA code_w=$WIN_CODE_W drop_layers='$WIN_DROP_LAYERS'"

# ==============================================================================
# PHASE 2: FOCUSED p5 BUILD (Using Phase-1 Gate Winners Only)
# ==============================================================================
if [ -f "$P5_PRUNE/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.1: p5 Pruned + Healed already exists"
else
    DROP_ARG=()
    if [ -n "$WIN_DROP_LAYERS" ]; then
        DROP_ARG=(--drop-layer-indices "$WIN_DROP_LAYERS" --post-drop-heal-steps 500)
    fi
    run_cmd "Phase 2.1: p5 Prune (50% MLP + alpha=$WIN_ALPHA code_w=$WIN_CODE_W) + LayerDrop($WIN_DROP_LAYERS)" 240 \
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$M9B" \
        --orig-intermediate-size 12288 \
        --prune-method ratio_taylor_contrastive --non-uniform \
        --contrastive-alpha "$WIN_ALPHA" --code-calib-weight "$WIN_CODE_W" \
        --schedule 0.25:300,0.40:400,0.50:1800 \
        "${DROP_ARG[@]}" \
        --cached-logits-dir "$DATA_S2/teacher_logits_k64" \
        --lora-rank 128 --lora-alpha 256 \
        --batch-size 1 --grad-accum 16 --learning-rate 1.5e-4 --kl-weight 0.85 --max-length 512 \
        --score-batch-size 2 --score-max-length 384 \
        --cleanup-ckpts --max-wall-minutes 320 --stop-before-local "$STOP_BEFORE" \
        --out-dir "$P5_PRUNE" || exit 0
fi

if eval_complete_ok "$OUT_S9/eval_p5_s1_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.2: p5 Stage-1 eval n=40"
else
    run_cmd "Phase 2.2: Eval p5 Stage-1 n=40 (uncapped 512/2048)" 35 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P5_PRUNE/healed_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S9/samples_p5_s1_n40.jsonl" \
        --out-json "$OUT_S9/eval_p5_s1_n40.json" \
        --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$P5_S2/s2a_merged/pruning_report.json" ] || [ -f "$P5_S2/final_model/pruning_report.json" ] || [ -f "$P5_SOUP/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.3a: p5 Stage-2A SFT already complete"
else
    run_cmd "Phase 2.3a: p5 Stage-2A SFT w/ KL anchor" 95 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$P5_PRUNE/healed_model" \
        --out-dir "$P5_S2" --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" --extra-sft-repeat 2 \
        --cached-logits-dir "$DATA_S2/teacher_logits_k64" --kl-anchor-weight 0.30 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 130 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$P5_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.3b: p5 Stage-2B GRPO already complete"
else
    run_cmd "Phase 2.3b: p5 Stage-2B Balanced GRPO" 75 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$P5_PRUNE/healed_model" \
        --out-dir "$P5_S2" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 110 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S9/eval_p5_soup25_n100.json"; then
    log_msg "[SKIP-DONE] Phase 2.4: p5 (0.25 S1 + 0.75 S2) Soup n=100 eval"
else
    if [ "$DRY_RUN" = "1" ] || [ -f "$P5_PRUNE/healed_model/pruning_report.json" ]; then
        if [ ! -f "$P5_SOUP/pruning_report.json" ]; then
            run_cmd "Phase 2.4a: Merge 0.25 S1 + 0.75 Direct-S2 (proven sweet spot)" 5 \
                "$PYTHON" scripts/merge_model_soup.py \
                --model-a "$P5_PRUNE/healed_model" --model-b "$P5_S2/final_model" \
                --weight-a 0.25 --out-dir "$P5_SOUP" || exit 0
        fi
        run_cmd "Phase 2.4b: Eval p5 Soup n=100 (uncapped 512/2048)" 80 \
            "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$P5_SOUP" \
            --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop \
            --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
            --save-samples "$OUT_S9/samples_p5_soup25_n100.jsonl" \
            --out-json "$OUT_S9/eval_p5_soup25_n100.json" \
            --max-wall-minutes 105 --stop-before-local "$STOP_BEFORE" || true
    fi
fi

if eval_complete_ok "$OUT_S9/eval_p5_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.5: p5 TriWorld + NF4 verification"
else
    run_cmd "Phase 2.5a: p5 TriWorld Causal probe (n=50)" 8 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$P5_SOUP" --label "p5_soup25" \
        --triworld-n 50 --out-json "$OUT_S9/eval_p5_triworld.json" \
        --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || true
fi

if eval_complete_ok "$OUT_S9/eval_p5_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.5b: p5 NF4 eval"
else
    run_cmd "Phase 2.5b: Eval p5 Soup in 4-bit NF4 (n=40 Pillars B,D,E)" 25 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P5_SOUP" --load-in-4bit \
        --pillars B,D,E --tasks gsm8k,math500,humaneval_plus,bfcl_tool_call,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S9/eval_p5_nf4_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || true
fi

log_msg "=== Slot 9 Pipeline Complete (remaining_mins=$(minutes_until_stop "$STOP_BEFORE")) ==="
