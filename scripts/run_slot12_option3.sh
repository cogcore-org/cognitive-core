#!/usr/bin/env bash
# Self-chaining, resumable, time-guarded Slot 12 Option 3 Runner (ZERO BypassSandbox / network calls).
# Phase 1: Expand verified Qwen3.5-9B math & code distillation corpus (train-only, leakage-scrubbed).
# Phase 2: Control Arm — CogCore-1.86B Distill-v2 (T=1) SFT + Balanced GRPO + TriWorld/n=100 evals.
# Phase 3: Experimental Arm — CogCore-1.86B WP2 Latent Recurrence (8+20+8, max_loops=4) SFT + Balanced GRPO.
# Phase 4: Compute-matched depth sweep (T=1, T=2, T=4, Adaptive vs. Control T=1) + full n=100 + NF4 parity.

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

S1_MODEL="/home/moy/llm/outputs/cognitive-core/slot10_smollm3/cogcore_1.86b_s1/healed_model"
TEACHER_9B="/home/moy/llm/models/cognitive-core/qwen3.5_9b_text"
KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
DATA_S2="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b"

OUT_S12="/home/moy/llm/outputs/cognitive-core/slot12_option3"
RFT_V2="$OUT_S12/teacher_rft_qwen35_9b_v2.jsonl"
RFT_V2_MANIFEST="$OUT_S12/teacher_rft_qwen35_9b_v2_manifest.json"
PHASE1_FLAG="$OUT_S12/phase1_rft_done.flag"
CTRL_DIR="$OUT_S12/control_t1"
WP2_DIR="$OUT_S12/wp2_rec"
LOG_FILE="$OUT_S12/slot12_pipeline.log"

mkdir -p "$OUT_S12" "$MPLCONFIGDIR"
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

strict_complete_ok() {
    local json_p="$1"
    if [ ! -f "$json_p" ]; then
        return 1
    fi
    "$PYTHON" - "$json_p" << 'PYEOF'
import json, sys
try:
    d = json.loads(open(sys.argv[1], encoding="utf-8").read())
    sys.exit(0 if ("stop_reason" in d and d["stop_reason"] is None) else 1)
except Exception:
    sys.exit(1)
PYEOF
}

grpo_s2b_ok() {
    local model_dir="$1"
    local json_p="$2"
    if [ ! -f "$model_dir/pruning_report.json" ] || [ ! -f "$json_p" ]; then
        return 1
    fi
    "$PYTHON" - "$json_p" << 'PYEOF'
import json, sys
try:
    d = json.loads(open(sys.argv[1], encoding="utf-8").read())
    ok = (d.get("stop_reason") is None) or (int(d.get("completed_steps", 0)) >= 120)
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

for req in "$S1_MODEL/pruning_report.json" "$TEACHER_9B/config.json" "$KB_DEFAULT" "$DATA_S2/stage2_v2_sft.jsonl" "$DATA_S2/teacher_rft_qwen35_9b.jsonl" "$DATA_S2/code_exec_train_rlvr.jsonl"; do
    if [ ! -e "$req" ]; then
        log_msg "ERROR: Missing required input $req"
        exit 1
    fi
done

log_msg "=== Slot 12 Option 3 Pipeline Start (stop_before=$STOP_BEFORE | dry_run=$DRY_RUN) ==="

# ==============================================================================
# PHASE 1: EXPAND VERIFIED Qwen3.5-9B MATH & CODE DISTILLATION CORPUS
# ==============================================================================
if [ "$DRY_RUN" = "0" ] && [ ! -f "$RFT_V2" ]; then
    cp "$DATA_S2/teacher_rft_qwen35_9b.jsonl" "$RFT_V2"
    log_msg "[SEED] Copied initial 1,967 verified traces to $RFT_V2"
fi

if [ -f "$PHASE1_FLAG" ]; then
    log_msg "[SKIP-DONE] Phase 1: Teacher RFT expansion already marked complete ($PHASE1_FLAG)"
else
    run_cmd "Phase 1: Expand Qwen3.5-9B verified math+code traces" 45 \
        "$PYTHON" scripts/generate_verified_teacher_rft.py \
        --model-id "$TEACHER_9B" \
        --domains "rft_math,rft_code" \
        --max-numina-math 2200 \
        --max-extra-code 2200 \
        --extra-code-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --out-jsonl "$RFT_V2" \
        --manifest-path "$RFT_V2_MANIFEST" \
        --batch-size 6 \
        --max-wall-minutes 135 \
        --stop-before-local "$STOP_BEFORE" || exit 0

    if [ "$DRY_RUN" = "0" ]; then
        phase1_status="$("$PYTHON" - "$RFT_V2_MANIFEST" << 'PYEOF'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("missing")
    sys.exit(0)
d = json.loads(p.read_text(encoding="utf-8"))
sr = str(d.get("stop_reason") or "")
if sr.startswith("stop_before_local:"):
    print("deadline")
elif d.get("stop_reason") is None or int(d.get("verified_rows", 0)) >= 2800 or float(d.get("elapsed_s", 0.0)) >= 7200.0:
    print("done")
else:
    print("partial")
PYEOF
)"
        if [ "$phase1_status" = "deadline" ]; then
            log_msg "[STOP-DEADLINE] Phase 1 hit $STOP_BEFORE. Stopping cleanly."
            exit 0
        elif [ "$phase1_status" = "done" ]; then
            touch "$PHASE1_FLAG"
            log_msg "[FLAG] Marked Phase 1 complete ($PHASE1_FLAG)"
        fi
    fi
fi

# ==============================================================================
# PHASE 2: CONTROL ARM — CogCore-1.86B Distill-v2 (T=1) SFT + GRPO + EVAL
# ==============================================================================
if strict_complete_ok "$CTRL_DIR/s2a_results.json" && [ -d "$CTRL_DIR/s2a_merged" -o -d "$CTRL_DIR/final_model" ]; then
    log_msg "[SKIP-DONE] Phase 2A: Control T=1 SFT already complete"
else
    run_cmd "Phase 2A: Control T=1 SFT (1100 steps)" 55 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$S1_MODEL" \
        --out-dir "$CTRL_DIR" --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$RFT_V2" --extra-sft-repeat 2 \
        --kl-anchor-weight 0.0 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 1100 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 90 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && ! strict_complete_ok "$CTRL_DIR/s2a_results.json"; then
        log_msg "[STOP-EARLY] Phase 2A SFT did not finish cleanly (stop_reason != null). Exiting."
        exit 0
    fi
fi

if grpo_s2b_ok "$CTRL_DIR/final_model" "$CTRL_DIR/s2b_results.json"; then
    log_msg "[SKIP-DONE] Phase 2B: Control T=1 Balanced GRPO already complete (>=120 steps)"
else
    run_cmd "Phase 2B: Control T=1 Balanced GRPO (150 steps)" 55 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$S1_MODEL" \
        --out-dir "$CTRL_DIR" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 150 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 105 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && ! grpo_s2b_ok "$CTRL_DIR/final_model" "$CTRL_DIR/s2b_results.json"; then
        log_msg "[STOP-EARLY] Phase 2B GRPO did not finish >=120 steps cleanly. Exiting."
        exit 0
    fi
fi

if [ "$DRY_RUN" = "0" ] && [ -f "$CTRL_DIR/final_model/pruning_report.json" ] && [ -d "$CTRL_DIR/s2a_merged" ]; then
    log_msg "[CLEANUP] Removing $CTRL_DIR/s2a_merged to reclaim disk"
    rm -rf "$CTRL_DIR/s2a_merged"
fi

if strict_complete_ok "$OUT_S12/eval_control_t1_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 2C.1: Control T=1 TriWorld (n=50)"
else
    run_cmd "Phase 2C.1: Control T=1 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$CTRL_DIR/final_model" \
        --label "cogcore_1.86b_control_t1" --triworld-n 50 \
        --out-json "$OUT_S12/eval_control_t1_triworld.json" \
        --max-wall-minutes 12 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if strict_complete_ok "$OUT_S12/eval_control_t1_n100.json"; then
    log_msg "[SKIP-DONE] Phase 2C.2: Control T=1 Pillars A-E n=100"
else
    run_cmd "Phase 2C.2: Control T=1 Pillars A-E n=100 (512/2048)" 35 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$CTRL_DIR/final_model" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S12/samples_control_t1_n100.jsonl" \
        --out-json "$OUT_S12/eval_control_t1_n100.json" \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# PHASE 3: EXPERIMENTAL ARM — CogCore-1.86B WP2 SILENT LOOPS (8+20+8, T=1..4)
# ==============================================================================
if [ -f "$WP2_DIR/wp2_final.safetensors" ] || [ -f "$WP2_DIR/final_cogcore.safetensors" ]; then
    log_msg "[SKIP-DONE] Phase 3A: WP2 SFT already complete"
else
    run_cmd "Phase 3A: WP2 Silent-Loop SFT (8+20+8, 600 steps)" 80 \
        "$PYTHON" scripts/slot2_instruct_wp2_multidomain_rlvr.py \
        --healed-dir "$S1_MODEL" \
        --out-dir "$WP2_DIR" --stage wp2_only --layer-split "8,20,8" \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$RFT_V2" --extra-sft-repeat 2 \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --wp2-steps 600 --wp2-batch-size 1 --wp2-grad-accum 16 --wp2-lr 2.0e-5 --wp2-max-length 768 \
        --loop-gate-init 0.5 --target-mean-depth 2.2 --freeze-embeddings --wp2-save-every 50 \
        --max-wall-minutes 180 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && [ ! -f "$WP2_DIR/wp2_final.safetensors" ]; then
        log_msg "[STOP-EARLY] Phase 3A WP2 SFT checkpointed early before completion. Exiting cleanly."
        exit 0
    fi
fi

if [ -f "$WP2_DIR/final_cogcore.safetensors" ]; then
    log_msg "[SKIP-DONE] Phase 3B: WP2 Balanced GRPO already complete"
else
    run_cmd "Phase 3B: WP2 Balanced GRPO (75 steps)" 55 \
        "$PYTHON" scripts/slot2_instruct_wp2_multidomain_rlvr.py \
        --healed-dir "$S1_MODEL" \
        --out-dir "$WP2_DIR" --stage grpo_only --layer-split "8,20,8" \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,tool_call" \
        --grpo-steps 75 --prompts-per-step 4 --group-size 4 --grpo-lr 8.0e-6 --kl-coef 0.06 --grpo-max-new-tokens 512 \
        --freeze-embeddings --grpo-save-every 15 --cleanup-ckpts \
        --max-wall-minutes 150 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && [ ! -f "$WP2_DIR/final_cogcore.safetensors" ]; then
        log_msg "[STOP-EARLY] Phase 3B WP2 GRPO checkpointed early before completion. Exiting cleanly."
        exit 0
    fi
fi

# ==============================================================================
# PHASE 4: COMPUTE-MATCHED DEPTH SWEEP & FULL N=100 / NF4 PARITY EVAL
# ==============================================================================
# 4A: TriWorld (n=50)
if strict_complete_ok "$OUT_S12/eval_wp2_adaptive_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 4A.1: WP2 Adaptive TriWorld (n=50)"
else
    run_cmd "Phase 4A.1: WP2 Adaptive TriWorld (n=50)" 6 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type cogcore --pruned-dir "$S1_MODEL" --checkpoint "$WP2_DIR/final_cogcore.safetensors" \
        --layer-split "8,20,8" --halt-threshold 0.75 --label "cogcore_1.86b_wp2_adaptive" --triworld-n 50 \
        --out-json "$OUT_S12/eval_wp2_adaptive_triworld.json" \
        --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if strict_complete_ok "$OUT_S12/eval_wp2_t1_triworld.json"; then
    log_msg "[SKIP-DONE] Phase 4A.2: WP2 Fixed T=1 TriWorld (n=50)"
else
    run_cmd "Phase 4A.2: WP2 Fixed T=1 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type cogcore --pruned-dir "$S1_MODEL" --checkpoint "$WP2_DIR/final_cogcore.safetensors" \
        --layer-split "8,20,8" --fixed-loops 1 --label "cogcore_1.86b_wp2_t1" --triworld-n 50 \
        --out-json "$OUT_S12/eval_wp2_t1_triworld.json" \
        --max-wall-minutes 12 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# 4B: Compute-Matched Reasoning/Code/Faithfulness Depth Sweep (n=50)
SWEEP_TASKS="gsm8k,math500,humaneval_plus,mbpp,faitheval_counterfactual,bfcl_tool_call"

if strict_complete_ok "$OUT_S12/eval_control_t1_sweep_n50.json"; then
    log_msg "[SKIP-DONE] Phase 4B.0: Control T=1 Reasoning/Code Slice n=50"
else
    run_cmd "Phase 4B.0: Control T=1 Reasoning/Code Slice n=50" 10 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$CTRL_DIR/final_model" \
        --pillars B,D,E --tasks "$SWEEP_TASKS" --max-per-task 50 \
        --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S12/eval_control_t1_sweep_n50.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

for loop_k in 1 2 4; do
    if strict_complete_ok "$OUT_S12/eval_wp2_sweep_t${loop_k}_n50.json"; then
        log_msg "[SKIP-DONE] Phase 4B.${loop_k}: WP2 Fixed T=${loop_k} Sweep n=50"
    else
        run_cmd "Phase 4B.${loop_k}: WP2 Fixed T=${loop_k} Sweep n=50" 15 \
            "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type cogcore --pruned-dir "$S1_MODEL" --checkpoint "$WP2_DIR/final_cogcore.safetensors" \
            --layer-split "8,20,8" --fixed-loops "$loop_k" \
            --pillars B,D,E --tasks "$SWEEP_TASKS" --max-per-task 50 \
            --code-max-tokens 512 --math-max-tokens 2048 \
            --out-json "$OUT_S12/eval_wp2_sweep_t${loop_k}_n50.json" \
            --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" || exit 0
    fi
done

if strict_complete_ok "$OUT_S12/eval_wp2_sweep_adaptive_n50.json"; then
    log_msg "[SKIP-DONE] Phase 4B.4: WP2 Adaptive Sweep n=50"
else
    run_cmd "Phase 4B.4: WP2 Adaptive Sweep n=50" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type cogcore --pruned-dir "$S1_MODEL" --checkpoint "$WP2_DIR/final_cogcore.safetensors" \
        --layer-split "8,20,8" --halt-threshold 0.75 \
        --pillars B,D,E --tasks "$SWEEP_TASKS" --max-per-task 50 \
        --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S12/eval_wp2_sweep_adaptive_n50.json" \
        --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# 4C: NF4 parity on Control T=1 first, then full Pillars A-E n=100 on WP2 Adaptive
if strict_complete_ok "$OUT_S12/eval_control_t1_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Phase 4C.1: Control T=1 NF4 Parity n=40"
else
    run_cmd "Phase 4C.1: Control T=1 NF4 Parity n=40" 10 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$CTRL_DIR/final_model" --load-in-4bit \
        --pillars B,D,E --tasks "$SWEEP_TASKS" --max-per-task 40 \
        --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S12/eval_control_t1_nf4_n40.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if strict_complete_ok "$OUT_S12/eval_wp2_adaptive_n100.json"; then
    log_msg "[SKIP-DONE] Phase 4C.2: WP2 Adaptive Pillars A-E n=100"
else
    run_cmd "Phase 4C.2: WP2 Adaptive Pillars A-E n=100 (512/2048)" 35 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type cogcore --pruned-dir "$S1_MODEL" --checkpoint "$WP2_DIR/final_cogcore.safetensors" \
        --layer-split "8,20,8" --halt-threshold 0.75 \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S12/samples_wp2_adaptive_n100.jsonl" \
        --out-json "$OUT_S12/eval_wp2_adaptive_n100.json" \
        --max-wall-minutes 90 --stop-before-local "$STOP_BEFORE" || exit 0
fi

log_msg "=== Slot 12 Option 3 Pipeline Complete ==="
