#!/usr/bin/env bash
# Self-chaining, resumable, time-guarded Slot 11 Option 2 + Option 5 Runner (ZERO BypassSandbox / network calls).
# Phase 1 (Option 2): Qwen3.5-4B r=15% surgical unlearning slider -> CogCore-3.8B r15 (S1 + S2 RLVR + eval + NF4 parity).
# Phase 2 (Option 5A): 3rd architecture family 2x2 replication on Llama-3.2-3B-Instruct -> CogCore-2.15B (tied embeddings).
# Phase 3 (Option 5B): Enriched Open-Book ARC-Challenge & MMLU-Redux n=100 across 6 models (enriched_reference_kb.db).
# Phase 4 (Bonus): Upgrade Llama-3.2-3B conditions from n=40 to n=100 if time remains before STOP_BEFORE.

set -euo pipefail

STOP_BEFORE="15:40"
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

QWEN4B_DIR="/home/moy/llm/models/cognitive-core/qwen3.5_4b_text"
PARENT_9B="/home/moy/llm/models/cognitive-core/qwen3.5_9b_text"
P3_SOUP="/home/moy/llm/outputs/cognitive-core/slot2_qwen3.5_9b/p3_mlp50_direct_s2_soup/final_model"
P5_S2="/home/moy/llm/outputs/cognitive-core/slot9_p5/p5_direct_s2/final_model"
C18_S2="/home/moy/llm/outputs/cognitive-core/slot10_smollm3/cogcore_1.86b_s2/final_model"
LLAMA32_SNAP="/home/moy/llm/cache/huggingface/hub/models--unsloth--Llama-3.2-3B-Instruct/snapshots/006f5dcd1393c3add266de40994ba96225e9689d"

KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
KB_ENRICHED="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/enriched_reference_kb.db"
DATA_S2="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b"

OUT_O2="/home/moy/llm/outputs/cognitive-core/slot11_option2_qwen4b_r15"
OUT_L32="/home/moy/llm/outputs/cognitive-core/slot11_option5_llama32"
OUT_KB="/home/moy/llm/outputs/cognitive-core/slot11_option5_kb"
LOG_FILE="$OUT_O2/slot11_pipeline.log"

mkdir -p "$OUT_O2" "$OUT_L32" "$OUT_KB" "$MPLCONFIGDIR"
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
    if "stop_reason" not in d:
        sys.exit(1)
    sr = d["stop_reason"]
    ok = (sr is None) or (isinstance(sr, str) and sr.startswith("max_wall_minutes:"))
    sys.exit(0 if ok else 1)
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

for req in "$QWEN4B_DIR/config.json" "$PARENT_9B/config.json" "$P3_SOUP/pruning_report.json" "$P5_S2/pruning_report.json" "$C18_S2/pruning_report.json" "$LLAMA32_SNAP/config.json" "$KB_DEFAULT" "$KB_ENRICHED" "$DATA_S2/stage2_v2_sft.jsonl" "$DATA_S2/teacher_rft_qwen35_9b.jsonl" "$DATA_S2/code_exec_train_rlvr.jsonl"; do
    if [ ! -e "$req" ]; then
        log_msg "ERROR: Missing required input $req"
        exit 1
    fi
done

log_msg "=== Slot 11 Option 2 + Option 5 Runner Start (stop_before=$STOP_BEFORE | dry_run=$DRY_RUN) ==="

# ==============================================================================
# PHASE 1: OPTION 2 — Qwen3.5-4B r=15% Surgical Unlearning Slider (CogCore-3.8B)
# ==============================================================================
O2_S1="$OUT_O2/cogcore_3.8b_r15_s1"
O2_S2="$OUT_O2/cogcore_3.8b_r15_s2"

if [ -f "$O2_S1/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 1.1: CogCore-3.8B r15 S1 Prune + KL-Heal already exists"
else
    run_cmd "Phase 1.1: CogCore-3.8B r15 S1 Prune (15% MLP, alpha=0.35, code_w=3) + KL-Heal" 45 \
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$QWEN4B_DIR" \
        --orig-intermediate-size 9216 \
        --prune-method ratio_taylor_contrastive --non-uniform \
        --contrastive-alpha 0.35 --code-calib-weight 3 \
        --schedule 0.15:600 \
        --lora-rank 128 --lora-alpha 256 \
        --batch-size 1 --grad-accum 16 --learning-rate 1.5e-4 --kl-weight 0.85 --max-length 512 \
        --score-batch-size 2 --score-max-length 384 \
        --cleanup-ckpts --max-wall-minutes 95 --stop-before-local "$STOP_BEFORE" \
        --out-dir "$O2_S1" || exit 0
fi

if eval_complete_ok "$OUT_O2/eval_cogcore_3.8b_r15_s1_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 1.2a: CogCore-3.8B r15 S1 TriWorld (n=50)"
else
    run_cmd "Phase 1.2a: CogCore-3.8B r15 S1 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$O2_S1/healed_model" --label "cogcore_3.8b_r15_s1" \
        --triworld-n 50 --out-json "$OUT_O2/eval_cogcore_3.8b_r15_s1_triworld.json" \
        --max-wall-minutes 12 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_O2/eval_cogcore_3.8b_r15_s1_n40.json"; then
    log_msg "[SKIP-DONE] Phase 1.2b: CogCore-3.8B r15 S1 Pillars A-E n=40"
else
    run_cmd "Phase 1.2b: CogCore-3.8B r15 S1 Pillars A-E n=40 (512/2048)" 22 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$O2_S1/healed_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_O2/samples_cogcore_3.8b_r15_s1_n40.jsonl" \
        --out-json "$OUT_O2/eval_cogcore_3.8b_r15_s1_n40.json" \
        --max-wall-minutes 40 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$O2_S2/s2a_merged/pruning_report.json" ] || [ -f "$O2_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 1.3a: CogCore-3.8B r15 Stage-2A SFT already complete"
else
    run_cmd "Phase 1.3a: CogCore-3.8B r15 Stage-2A SFT (750 steps)" 45 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$O2_S1/healed_model" \
        --out-dir "$O2_S2" --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" --extra-sft-repeat 2 \
        --kl-anchor-weight 0.0 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 90 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$O2_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 1.3b: CogCore-3.8B r15 Stage-2B GRPO already complete"
else
    run_cmd "Phase 1.3b: CogCore-3.8B r15 Stage-2B Balanced GRPO (120 steps)" 40 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$O2_S1/healed_model" \
        --out-dir "$O2_S2" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 90 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ "$DRY_RUN" = "0" ] && [ -f "$O2_S2/final_model/pruning_report.json" ] && [ -d "$O2_S2/s2a_merged" ]; then
    log_msg "[CLEANUP] Removing $O2_S2/s2a_merged to reclaim disk"
    rm -rf "$O2_S2/s2a_merged"
fi

if eval_complete_ok "$OUT_O2/eval_cogcore_3.8b_r15_s2_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 1.4a: CogCore-3.8B r15 S2 TriWorld (n=50)"
else
    run_cmd "Phase 1.4a: CogCore-3.8B r15 S2 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$O2_S2/final_model" --label "cogcore_3.8b_r15_s2" \
        --triworld-n 50 --out-json "$OUT_O2/eval_cogcore_3.8b_r15_s2_triworld.json" \
        --max-wall-minutes 12 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_O2/eval_cogcore_3.8b_r15_s2_n100.json"; then
    log_msg "[SKIP-DONE] Phase 1.4b: CogCore-3.8B r15 S2 Pillars A-E n=100"
else
    run_cmd "Phase 1.4b: CogCore-3.8B r15 S2 Pillars A-E n=100 (512/2048)" 55 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$O2_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_O2/samples_cogcore_3.8b_r15_s2_n100.jsonl" \
        --out-json "$OUT_O2/eval_cogcore_3.8b_r15_s2_n100.json" \
        --max-wall-minutes 95 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_O2/eval_cogcore_3.8b_r15_s2_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Phase 1.4c: CogCore-3.8B r15 S2 NF4 parity (n=40)"
else
    run_cmd "Phase 1.4c: CogCore-3.8B r15 S2 in 4-bit NF4 (n=40 Pillars B,D,E)" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$O2_S2/final_model" --load-in-4bit \
        --pillars B,D,E --tasks gsm8k,math500,humaneval_plus,bfcl_tool_call,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_O2/eval_cogcore_3.8b_r15_s2_nf4_n40.json" \
        --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# PHASE 2: OPTION 5A — 3rd Architecture Family 2x2 Replication (Llama-3.2-3B-Instruct -> CogCore-2.15B)
# ==============================================================================
if eval_complete_ok "$OUT_L32/eval_llama32_base_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.1a: Base Llama-3.2-3B TriWorld (n=50)"
else
    run_cmd "Phase 2.1a: Base Llama-3.2-3B TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$LLAMA32_SNAP" --label "llama32_3b_base" \
        --triworld-n 50 --out-json "$OUT_L32/eval_llama32_base_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_llama32_base_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.1b: Base Llama-3.2-3B Pillars A-E n=40"
else
    run_cmd "Phase 2.1b: Base Llama-3.2-3B Pillars A-E n=40 (512/2048)" 20 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$LLAMA32_SNAP" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_L32/samples_llama32_base_n40.jsonl" \
        --out-json "$OUT_L32/eval_llama32_base_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

L32_S1="$OUT_L32/cogcore_2.15b_s1"
if [ -f "$L32_S1/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.2a: CogCore-2.15B S1 Prune + KL-Heal already exists"
else
    run_cmd "Phase 2.2a: CogCore-2.15B S1 Prune (50% MLP, alpha=0.35, code_w=3) + KL-Heal" 55 \
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$LLAMA32_SNAP" \
        --orig-intermediate-size 8192 \
        --prune-method ratio_taylor_contrastive --non-uniform \
        --contrastive-alpha 0.35 --code-calib-weight 3 \
        --schedule 0.25:250,0.40:300,0.50:1200 \
        --lora-rank 128 --lora-alpha 256 \
        --batch-size 1 --grad-accum 16 --learning-rate 1.5e-4 --kl-weight 0.85 --max-length 512 \
        --score-batch-size 2 --score-max-length 384 \
        --cleanup-ckpts --max-wall-minutes 115 --stop-before-local "$STOP_BEFORE" \
        --out-dir "$L32_S1" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_cogcore_2.15b_s1_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.2b: CogCore-2.15B S1 TriWorld (n=50)"
else
    run_cmd "Phase 2.2b: CogCore-2.15B S1 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$L32_S1/healed_model" --label "cogcore_2.15b_s1" \
        --triworld-n 50 --out-json "$OUT_L32/eval_cogcore_2.15b_s1_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_cogcore_2.15b_s1_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.2c: CogCore-2.15B S1 Pillars A-E n=40"
else
    run_cmd "Phase 2.2c: CogCore-2.15B S1 Pillars A-E n=40 (512/2048)" 18 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$L32_S1/healed_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_L32/samples_cogcore_2.15b_s1_n40.jsonl" \
        --out-json "$OUT_L32/eval_cogcore_2.15b_s1_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

U32_S2="$OUT_L32/unpruned_llama32_s2"
if [ -f "$U32_S2/s2a_merged/pruning_report.json" ] || [ -f "$U32_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.3a: Unpruned Llama-3.2-3B Stage-2A SFT already complete"
else
    run_cmd "Phase 2.3a: Unpruned Llama-3.2-3B Stage-2A SFT (750 steps)" 45 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$LLAMA32_SNAP" \
        --out-dir "$U32_S2" --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" --extra-sft-repeat 2 \
        --kl-anchor-weight 0.0 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$U32_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.3b: Unpruned Llama-3.2-3B Stage-2B GRPO already complete"
else
    run_cmd "Phase 2.3b: Unpruned Llama-3.2-3B Stage-2B Balanced GRPO (120 steps)" 40 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$LLAMA32_SNAP" \
        --out-dir "$U32_S2" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ "$DRY_RUN" = "0" ] && [ -f "$U32_S2/final_model/pruning_report.json" ] && [ -d "$U32_S2/s2a_merged" ]; then
    log_msg "[CLEANUP] Removing $U32_S2/s2a_merged to reclaim disk"
    rm -rf "$U32_S2/s2a_merged"
fi

if eval_complete_ok "$OUT_L32/eval_unpruned_llama32_s2_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.3c: Unpruned Llama-3.2-3B S2 TriWorld (n=50)"
else
    run_cmd "Phase 2.3c: Unpruned Llama-3.2-3B S2 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$U32_S2/final_model" --label "unpruned_llama32_s2" \
        --triworld-n 50 --out-json "$OUT_L32/eval_unpruned_llama32_s2_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_unpruned_llama32_s2_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.3d: Unpruned Llama-3.2-3B S2 Pillars A-E n=40"
else
    run_cmd "Phase 2.3d: Unpruned Llama-3.2-3B S2 Pillars A-E n=40 (512/2048)" 20 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U32_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_L32/samples_unpruned_llama32_s2_n40.jsonl" \
        --out-json "$OUT_L32/eval_unpruned_llama32_s2_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

L32_S2="$OUT_L32/cogcore_2.15b_s2"
if [ -f "$L32_S2/s2a_merged/pruning_report.json" ] || [ -f "$L32_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.4a: CogCore-2.15B Stage-2A SFT already complete"
else
    run_cmd "Phase 2.4a: CogCore-2.15B Stage-2A SFT (750 steps)" 40 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$L32_S1/healed_model" \
        --out-dir "$L32_S2" --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" --extra-sft-repeat 2 \
        --kl-anchor-weight 0.0 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$L32_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.4b: CogCore-2.15B Stage-2B GRPO already complete"
else
    run_cmd "Phase 2.4b: CogCore-2.15B Stage-2B Balanced GRPO (120 steps)" 35 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$L32_S1/healed_model" \
        --out-dir "$L32_S2" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ "$DRY_RUN" = "0" ] && [ -f "$L32_S2/final_model/pruning_report.json" ] && [ -d "$L32_S2/s2a_merged" ]; then
    log_msg "[CLEANUP] Removing $L32_S2/s2a_merged to reclaim disk"
    rm -rf "$L32_S2/s2a_merged"
fi

if eval_complete_ok "$OUT_L32/eval_cogcore_2.15b_s2_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.4c: CogCore-2.15B S2 TriWorld (n=50)"
else
    run_cmd "Phase 2.4c: CogCore-2.15B S2 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$L32_S2/final_model" --label "cogcore_2.15b_s2" \
        --triworld-n 50 --out-json "$OUT_L32/eval_cogcore_2.15b_s2_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_cogcore_2.15b_s2_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.4d: CogCore-2.15B S2 Pillars A-E n=40"
else
    run_cmd "Phase 2.4d: CogCore-2.15B S2 Pillars A-E n=40 (512/2048)" 18 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$L32_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_L32/samples_cogcore_2.15b_s2_n40.jsonl" \
        --out-json "$OUT_L32/eval_cogcore_2.15b_s2_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_cogcore_2.15b_s2_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.4e: CogCore-2.15B S2 NF4 parity (n=40)"
else
    run_cmd "Phase 2.4e: CogCore-2.15B S2 in 4-bit NF4 (n=40 Pillars B,D,E)" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$L32_S2/final_model" --load-in-4bit \
        --pillars B,D,E --tasks gsm8k,math500,humaneval_plus,bfcl_tool_call,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_L32/eval_cogcore_2.15b_s2_nf4_n40.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/slot11_nf4_bench.json"; then
    log_msg "[SKIP-DONE] Phase 2.5a: Slot 11 NF4/BF16 footprint bench"
else
    run_cmd "Phase 2.5a: Slot 11 NF4/BF16 footprint bench (Qwen3.5-4B r15 & Llama-3.2-3B)" 4 \
        "$PYTHON" scripts/slot10b_release_benchmarks.py \
        --mode cross_family_nf4 --only-extra-targets \
        --extra-target "Qwen3.5|Parent Qwen/Qwen3.5-4B|$QWEN4B_DIR" \
        --extra-target "Qwen3.5|CogCore-3.8B r15 S2|$O2_S2/final_model" \
        --extra-target "Llama-3.2|Base Llama-3.2-3B|$LLAMA32_SNAP" \
        --extra-target "Llama-3.2|CogCore-2.15B S2|$L32_S2/final_model" \
        --out-json "$OUT_L32/slot11_nf4_bench.json" || exit 0
fi

if eval_complete_ok "$OUT_O2/swap_bench_cogcore_3.8b_r15_nf4.json"; then
    log_msg "[SKIP-DONE] Phase 2.5b: Swap bench CogCore-3.8B r15 NF4"
else
    run_cmd "Phase 2.5b: Swap bench CogCore-3.8B r15 S2 NF4 (4 domains)" 3 \
        "$PYTHON" scripts/slot10b_release_benchmarks.py \
        --mode swap_bench --load-in-4bit \
        --model-id "$O2_S2/final_model" --label "cogcore_3.8b_r15_s2" \
        --queries-per-domain 10 --out-json "$OUT_O2/swap_bench_cogcore_3.8b_r15_nf4.json" || exit 0
fi

if eval_complete_ok "$OUT_L32/swap_bench_cogcore_2.15b_s2_nf4.json"; then
    log_msg "[SKIP-DONE] Phase 2.5c: Swap bench CogCore-2.15B S2 NF4"
else
    run_cmd "Phase 2.5c: Swap bench CogCore-2.15B S2 NF4 (4 domains)" 3 \
        "$PYTHON" scripts/slot10b_release_benchmarks.py \
        --mode swap_bench --load-in-4bit \
        --model-id "$L32_S2/final_model" --label "cogcore_2.15b_s2" \
        --queries-per-domain 10 --out-json "$OUT_L32/swap_bench_cogcore_2.15b_s2_nf4.json" || exit 0
fi

# ==============================================================================
# PHASE 3: OPTION 5B — Enriched Open-Book ARC-Challenge & MMLU-Redux n=100
# ==============================================================================
run_openbook_enriched() {
    local lbl="$1"
    local mpath="$2"
    local out_j="$OUT_KB/openbook_enriched_${lbl}_n100.json"
    local smp_j="$OUT_KB/samples_openbook_enriched_${lbl}_n100.jsonl"
    if eval_complete_ok "$out_j"; then
        log_msg "[SKIP-DONE] Phase 3: Enriched Open-Book ${lbl} n=100"
        return 0
    fi
    if [ "$DRY_RUN" = "0" ] && [ ! -e "$mpath/config.json" ]; then
        log_msg "[SKIP-MISSING] Phase 3: ${lbl} model not found at $mpath"
        return 0
    fi
    run_cmd "Phase 3: Enriched Open-Book ARC+MMLU n=100 (${lbl})" 4 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$mpath" \
        --pillars D --tasks arc_challenge_openbook,mmlu_redux_openbook --max-per-task 100 \
        --kb-path "$KB_ENRICHED" \
        --save-samples "$smp_j" \
        --out-json "$out_j" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE"
}

run_openbook_enriched "parent9b" "$PARENT_9B" || exit 0
run_openbook_enriched "p3_soup" "$P3_SOUP" || exit 0
run_openbook_enriched "p5_direct_s2" "$P5_S2" || exit 0
run_openbook_enriched "cogcore_3.8b_r15_s2" "$O2_S2/final_model" || exit 0
run_openbook_enriched "cogcore_1.86b_s2" "$C18_S2" || exit 0
run_openbook_enriched "cogcore_2.15b_s2" "$L32_S2/final_model" || exit 0

# ==============================================================================
# PHASE 4: BONUS n=100 UPGRADES FOR LLAMA-3.2 FAMILY IF TIME REMAINS BEFORE STOP_BEFORE
# ==============================================================================
if eval_complete_ok "$OUT_L32/eval_cogcore_2.15b_s2_n100.json"; then
    log_msg "[SKIP-DONE] Phase 4.1: CogCore-2.15B S2 Pillars A-E n=100"
else
    run_cmd "Phase 4.1: CogCore-2.15B S2 Pillars A-E n=100 (512/2048)" 45 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$L32_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_L32/samples_cogcore_2.15b_s2_n100.jsonl" \
        --out-json "$OUT_L32/eval_cogcore_2.15b_s2_n100.json" \
        --max-wall-minutes 80 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_unpruned_llama32_s2_n100.json"; then
    log_msg "[SKIP-DONE] Phase 4.2: Unpruned Llama-3.2-3B S2 Pillars A-E n=100"
else
    run_cmd "Phase 4.2: Unpruned Llama-3.2-3B S2 Pillars A-E n=100 (512/2048)" 50 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U32_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_L32/samples_unpruned_llama32_s2_n100.jsonl" \
        --out-json "$OUT_L32/eval_unpruned_llama32_s2_n100.json" \
        --max-wall-minutes 85 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_L32/eval_llama32_base_n100.json"; then
    log_msg "[SKIP-DONE] Phase 4.3: Base Llama-3.2-3B Pillars A-E n=100"
else
    run_cmd "Phase 4.3: Base Llama-3.2-3B Pillars A-E n=100 (512/2048)" 25 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$LLAMA32_SNAP" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_L32/samples_llama32_base_n100.jsonl" \
        --out-json "$OUT_L32/eval_llama32_base_n100.json" \
        --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" || exit 0
fi

log_msg "=== Slot 11 Option 2 + Option 5 Runner Complete (remaining_mins=$(minutes_until_stop "$STOP_BEFORE")) ==="
