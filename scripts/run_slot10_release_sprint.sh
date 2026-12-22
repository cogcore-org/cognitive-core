#!/usr/bin/env bash
# Self-chaining, resumable, time-guarded Slot 10A Release-Sprint Runner (ZERO BypassSandbox / network calls).
# Phase 1: Unify CogCore-6.5B flagship (eval already-trained standalone p5_direct_s2/final_model).
# Phase 2: Cross-family 2x2 causal replication on locally cached HuggingFaceTB/SmolLM3-3B (tie_word_embeddings=True).
# Phase 3: Bonus full n=100 upgrades if time remains before STOP_BEFORE.

set -euo pipefail

STOP_BEFORE="22:45"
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
SMOLLM_SNAP="/home/moy/llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM3-3B/snapshots/a07cc9a04f16550a088caea529712d1d335b0ac1"
P5_S2="/home/moy/llm/outputs/cognitive-core/slot9_p5/p5_direct_s2/final_model"
OUT_S9="/home/moy/llm/outputs/cognitive-core/slot9_p5"
OUT_S10="/home/moy/llm/outputs/cognitive-core/slot10_smollm3"
KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
DATA_S2="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b"
LOG_FILE="$OUT_S10/slot10_pipeline.log"

mkdir -p "$OUT_S10" "$MPLCONFIGDIR"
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

for req in "$SMOLLM_SNAP/config.json" "$P5_S2/pruning_report.json" "$KB_DEFAULT" "$DATA_S2/stage2_v2_sft.jsonl" "$DATA_S2/teacher_rft_qwen35_9b.jsonl" "$DATA_S2/code_exec_train_rlvr.jsonl"; do
    if [ ! -e "$req" ]; then
        log_msg "ERROR: Missing required input $req"
        exit 1
    fi
done

log_msg "=== Slot 10A Release Sprint Start (stop_before=$STOP_BEFORE | dry_run=$DRY_RUN) ==="

# ==============================================================================
# PHASE 1: UNIFY CogCore-6.5B FLAGSHIP (Eval standalone p5_direct_s2/final_model)
# ==============================================================================
if eval_complete_ok "$OUT_S9/eval_p5_direct_s2_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 1.1: p5_direct_s2 TriWorld (n=50)"
else
    run_cmd "Phase 1.1: p5_direct_s2 TriWorld Causal Probe (n=50)" 6 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$P5_S2" --label "p5_direct_s2" \
        --triworld-n 50 --out-json "$OUT_S9/eval_p5_direct_s2_triworld.json" \
        --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S9/eval_p5_direct_s2_n40.json"; then
    log_msg "[SKIP-DONE] Phase 1.2: p5_direct_s2 Pillars A-E n=40"
else
    run_cmd "Phase 1.2: Eval p5_direct_s2 Pillars A-E n=40 (512/2048)" 30 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P5_S2" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S9/samples_p5_direct_s2_n40.jsonl" \
        --out-json "$OUT_S9/eval_p5_direct_s2_n40.json" \
        --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# PHASE 2: CROSS-FAMILY 2x2 CAUSAL REPLICATION (SmolLM3-3B -> CogCore-1.86B)
# ==============================================================================
# Condition 1: Base SmolLM3-3B (0%)
if eval_complete_ok "$OUT_S10/eval_smollm3_base_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.1a: Base SmolLM3-3B TriWorld (n=50)"
else
    run_cmd "Phase 2.1a: Base SmolLM3-3B TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$SMOLLM_SNAP" --label "smollm3_3b_base" \
        --triworld-n 50 --out-json "$OUT_S10/eval_smollm3_base_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_smollm3_base_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.1b: Base SmolLM3-3B Pillars A-E n=40"
else
    run_cmd "Phase 2.1b: Base SmolLM3-3B Pillars A-E n=40 (512/2048)" 20 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$SMOLLM_SNAP" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_smollm3_base_n40.jsonl" \
        --out-json "$OUT_S10/eval_smollm3_base_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# Condition 2: CogCore-1.86B Stage-1 Prune + KL-Heal (50% non-uniform MLP, alpha=0.35, code_w=3)
S1_DIR="$OUT_S10/cogcore_1.86b_s1"
if [ -f "$S1_DIR/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.2a: CogCore-1.86B S1 Prune + KL-Heal already exists"
else
    run_cmd "Phase 2.2a: CogCore-1.86B S1 Prune (50% MLP, alpha=0.35, code_w=3) + KL-Heal" 55 \
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$SMOLLM_SNAP" \
        --orig-intermediate-size 11008 \
        --prune-method ratio_taylor_contrastive --non-uniform \
        --contrastive-alpha 0.35 --code-calib-weight 3 \
        --schedule 0.25:250,0.40:300,0.50:1200 \
        --lora-rank 128 --lora-alpha 256 \
        --batch-size 1 --grad-accum 16 --learning-rate 1.5e-4 --kl-weight 0.85 --max-length 512 \
        --score-batch-size 2 --score-max-length 384 \
        --cleanup-ckpts --max-wall-minutes 110 --stop-before-local "$STOP_BEFORE" \
        --out-dir "$S1_DIR" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s1_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.2b: CogCore-1.86B S1 TriWorld (n=50)"
else
    run_cmd "Phase 2.2b: CogCore-1.86B S1 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$S1_DIR/healed_model" --label "cogcore_1.86b_s1" \
        --triworld-n 50 --out-json "$OUT_S10/eval_cogcore_1.86b_s1_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s1_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.2c: CogCore-1.86B S1 Pillars A-E n=40"
else
    run_cmd "Phase 2.2c: CogCore-1.86B S1 Pillars A-E n=40 (512/2048)" 18 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$S1_DIR/healed_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_cogcore_1.86b_s1_n40.jsonl" \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s1_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# Condition 3: Unpruned SmolLM3-3B + Stage-2 RLVR (0%+RL Control)
U3B_S2="$OUT_S10/unpruned_smollm3_s2"
if [ -f "$U3B_S2/s2a_merged/pruning_report.json" ] || [ -f "$U3B_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.3a: Unpruned SmolLM3-3B Stage-2A SFT already complete"
else
    run_cmd "Phase 2.3a: Unpruned SmolLM3-3B Stage-2A SFT (750 steps)" 45 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$SMOLLM_SNAP" \
        --out-dir "$U3B_S2" --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" --extra-sft-repeat 2 \
        --kl-anchor-weight 0.0 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$U3B_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.3b: Unpruned SmolLM3-3B Stage-2B GRPO already complete"
else
    run_cmd "Phase 2.3b: Unpruned SmolLM3-3B Stage-2B Balanced GRPO (120 steps)" 40 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$SMOLLM_SNAP" \
        --out-dir "$U3B_S2" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ "$DRY_RUN" = "0" ] && [ -f "$U3B_S2/final_model/pruning_report.json" ] && [ -d "$U3B_S2/s2a_merged" ]; then
    log_msg "[CLEANUP] Removing $U3B_S2/s2a_merged to reclaim disk"
    rm -rf "$U3B_S2/s2a_merged"
fi

if eval_complete_ok "$OUT_S10/eval_unpruned_smollm3_s2_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.3c: Unpruned SmolLM3-3B S2 TriWorld (n=50)"
else
    run_cmd "Phase 2.3c: Unpruned SmolLM3-3B S2 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$U3B_S2/final_model" --label "unpruned_smollm3_s2" \
        --triworld-n 50 --out-json "$OUT_S10/eval_unpruned_smollm3_s2_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_unpruned_smollm3_s2_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.3d: Unpruned SmolLM3-3B S2 Pillars A-E n=40"
else
    run_cmd "Phase 2.3d: Unpruned SmolLM3-3B S2 Pillars A-E n=40 (512/2048)" 20 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U3B_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_unpruned_smollm3_s2_n40.jsonl" \
        --out-json "$OUT_S10/eval_unpruned_smollm3_s2_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# Condition 4: CogCore-1.86B + Stage-2 RLVR (50%+RL)
C18_S2="$OUT_S10/cogcore_1.86b_s2"
if [ -f "$C18_S2/s2a_merged/pruning_report.json" ] || [ -f "$C18_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.4a: CogCore-1.86B Stage-2A SFT already complete"
else
    run_cmd "Phase 2.4a: CogCore-1.86B Stage-2A SFT (750 steps)" 40 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$S1_DIR/healed_model" \
        --out-dir "$C18_S2" --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" --extra-sft-repeat 2 \
        --kl-anchor-weight 0.0 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$C18_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Phase 2.4b: CogCore-1.86B Stage-2B GRPO already complete"
else
    run_cmd "Phase 2.4b: CogCore-1.86B Stage-2B Balanced GRPO (120 steps)" 35 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$S1_DIR/healed_model" \
        --out-dir "$C18_S2" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ "$DRY_RUN" = "0" ] && [ -f "$C18_S2/final_model/pruning_report.json" ] && [ -d "$C18_S2/s2a_merged" ]; then
    log_msg "[CLEANUP] Removing $C18_S2/s2a_merged to reclaim disk"
    rm -rf "$C18_S2/s2a_merged"
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2.4c: CogCore-1.86B S2 TriWorld (n=50)"
else
    run_cmd "Phase 2.4c: CogCore-1.86B S2 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$C18_S2/final_model" --label "cogcore_1.86b_s2" \
        --triworld-n 50 --out-json "$OUT_S10/eval_cogcore_1.86b_s2_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.4d: CogCore-1.86B S2 Pillars A-E n=40"
else
    run_cmd "Phase 2.4d: CogCore-1.86B S2 Pillars A-E n=40 (512/2048)" 18 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$C18_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_cogcore_1.86b_s2_n40.jsonl" \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s2_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Phase 2.4e: CogCore-1.86B S2 NF4 check (n=40)"
else
    run_cmd "Phase 2.4e: CogCore-1.86B S2 in 4-bit NF4 (n=40 Pillars B,D,E)" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$C18_S2/final_model" --load-in-4bit \
        --pillars B,D,E --tasks gsm8k,math500,humaneval_plus,bfcl_tool_call,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s2_nf4_n40.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# PHASE 3: BONUS n=100 UPGRADES IF TIME REMAINS BEFORE STOP_BEFORE
# ==============================================================================
if eval_complete_ok "$OUT_S9/eval_p5_direct_s2_n100.json"; then
    log_msg "[SKIP-DONE] Phase 3.1: p5_direct_s2 Pillars A-E n=100"
else
    run_cmd "Phase 3.1: Eval p5_direct_s2 Pillars A-E n=100 (512/2048)" 75 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P5_S2" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S9/samples_p5_direct_s2_n100.jsonl" \
        --out-json "$OUT_S9/eval_p5_direct_s2_n100.json" \
        --max-wall-minutes 105 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_n100.json"; then
    log_msg "[SKIP-DONE] Phase 3.2: CogCore-1.86B S2 Pillars A-E n=100"
else
    run_cmd "Phase 3.2: Eval CogCore-1.86B S2 Pillars A-E n=100 (512/2048)" 50 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$C18_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_cogcore_1.86b_s2_n100.jsonl" \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s2_n100.json" \
        --max-wall-minutes 85 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_unpruned_smollm3_s2_n100.json"; then
    log_msg "[SKIP-DONE] Phase 3.3: Unpruned SmolLM3-3B S2 Pillars A-E n=100"
else
    run_cmd "Phase 3.3: Eval Unpruned SmolLM3-3B S2 Pillars A-E n=100 (512/2048)" 55 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U3B_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_unpruned_smollm3_s2_n100.jsonl" \
        --out-json "$OUT_S10/eval_unpruned_smollm3_s2_n100.json" \
        --max-wall-minutes 85 --stop-before-local "$STOP_BEFORE" || exit 0
fi

log_msg "=== Slot 10A Release Sprint Complete (remaining_mins=$(minutes_until_stop "$STOP_BEFORE")) ==="
