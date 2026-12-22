#!/usr/bin/env bash
# Self-chaining, resumable, time-guarded Slot 13 Option 4 Phase-0 Runner (100% OFFLINE — ZERO network calls).
# Runs matched 1.0B-token from-scratch pretraining arms at ~202M active trunk params with --compile:
#   Arm 1: Dense-202M (50% reason + 50% fact mixed in single trunk)
#   Arm 2: DualBank-202M (202M permanent trunk on reason + 130M detachable fact bank on fact, hard grad isolation)
#   Intermediate Eval: Dense vs DualBank-Unplugged vs DualBank-Plugged (locks Phase-0 Go/No-Go gate)
#   Arm 3: ReasoningOnly-202M (100% reason stream oracle upper bound)
#   Final Eval: All 4 conditions across 6 val splits + 500 mem probes + 500 counterfactual probes + FaithEval-CF.

set -euo pipefail

STOP_BEFORE="16:40"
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
export HF_DATASETS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
CORPUS_DIR="/home/moy/llm/datasets/cognitive-core/option4_pretrain"
OUT_S13="/home/moy/llm/outputs/cognitive-core/slot13_option4_phase0"
LOG_FILE="$OUT_S13/slot13_pipeline.log"

TOTAL_TOKENS="${TOTAL_TOKENS:-1000000000}"

mkdir -p "$OUT_S13" "$MPLCONFIGDIR"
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

for req in "$CORPUS_DIR/corpus_manifest.json" "$CORPUS_DIR/fact_train.bin" "$CORPUS_DIR/reason_train.bin" "$CORPUS_DIR/probe_wiki_memorization.jsonl" "$CORPUS_DIR/probe_counterfactual_seen.jsonl"; do
    if [ ! -e "$req" ]; then
        log_msg "ERROR: Missing required corpus input $req"
        exit 1
    fi
done

log_msg "=== Slot 13 Option 4 Phase-0 Start (stop_before=$STOP_BEFORE | total_tokens=$TOTAL_TOKENS | dry_run=$DRY_RUN) ==="

# ==============================================================================
# ARM 1: DENSE-202M BASELINE (50% reason + 50% fact mixed)
# ==============================================================================
if strict_complete_ok "$OUT_S13/dense/train_results.json" && [ -f "$OUT_S13/dense/final_model/model.safetensors" ]; then
    log_msg "[SKIP-DONE] Arm 1: Dense-202M pretraining already complete"
else
    run_cmd "Arm 1: Dense-202M Pretraining (1.0B tokens, compiled)" 30 \
        "$PYTHON" scripts/train_option4_pretrain.py \
        --mode dense --corpus-dir "$CORPUS_DIR" --out-dir "$OUT_S13/dense" \
        --total-tokens "$TOTAL_TOKENS" --seq-len 1024 --micro-batch-size 8 --grad-accum 8 \
        --lr 6e-4 --min-lr 6e-5 --warmup-steps 500 --eval-every 1500 --eval-batches 32 \
        --save-every 1500 --log-every 100 --compile --cleanup-ckpts \
        --max-wall-minutes 300 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && ! strict_complete_ok "$OUT_S13/dense/train_results.json"; then
        log_msg "[STOP-EARLY] Arm 1 stopped cleanly before completion (checkpoint saved). Exiting."
        exit 0
    fi
fi

# ==============================================================================
# ARM 2: DUAL-BANK-202M COGNITIVE CORE (Hard gradient isolation + 130M Fact Bank)
# ==============================================================================
if strict_complete_ok "$OUT_S13/dualbank/train_results.json" && [ -f "$OUT_S13/dualbank/final_model_unplugged/model.safetensors" ]; then
    log_msg "[SKIP-DONE] Arm 2: DualBank-202M pretraining already complete"
else
    run_cmd "Arm 2: DualBank-202M Pretraining (1.0B tokens, compiled)" 30 \
        "$PYTHON" scripts/train_option4_pretrain.py \
        --mode dualbank --corpus-dir "$CORPUS_DIR" --out-dir "$OUT_S13/dualbank" \
        --total-tokens "$TOTAL_TOKENS" --seq-len 1024 --micro-batch-size 8 --grad-accum 8 \
        --lr 6e-4 --min-lr 6e-5 --warmup-steps 500 --eval-every 1500 --eval-batches 32 \
        --save-every 1500 --log-every 100 --compile --cleanup-ckpts \
        --max-wall-minutes 360 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && ! strict_complete_ok "$OUT_S13/dualbank/train_results.json"; then
        log_msg "[STOP-EARLY] Arm 2 stopped cleanly before completion (checkpoint saved). Exiting."
        exit 0
    fi
fi

# ==============================================================================
# INTERMEDIATE GATE EVAL: Dense vs DualBank-Unplugged vs DualBank-Plugged
# ==============================================================================
if strict_complete_ok "$OUT_S13/phase0_eval_intermediate.json"; then
    log_msg "[SKIP-DONE] Intermediate Phase-0 Gate Eval already complete"
else
    run_cmd "Intermediate Phase-0 Gate Eval (Dense vs DualBank)" 10 \
        "$PYTHON" scripts/eval_option4_phase0.py \
        --corpus-dir "$CORPUS_DIR" --out-root "$OUT_S13" \
        --val-batches 120 --max-probes 500 \
        --out-json "$OUT_S13/phase0_eval_intermediate.json" || exit 0
fi

# ==============================================================================
# ARM 3: REASONING-ONLY-202M ORACLE (100% reason stream)
# ==============================================================================
if strict_complete_ok "$OUT_S13/reasoning_only/train_results.json" && [ -f "$OUT_S13/reasoning_only/final_model/model.safetensors" ]; then
    log_msg "[SKIP-DONE] Arm 3: ReasoningOnly-202M pretraining already complete"
else
    run_cmd "Arm 3: ReasoningOnly-202M Pretraining (1.0B tokens, compiled)" 30 \
        "$PYTHON" scripts/train_option4_pretrain.py \
        --mode reasoning_only --corpus-dir "$CORPUS_DIR" --out-dir "$OUT_S13/reasoning_only" \
        --total-tokens "$TOTAL_TOKENS" --seq-len 1024 --micro-batch-size 8 --grad-accum 8 \
        --lr 6e-4 --min-lr 6e-5 --warmup-steps 500 --eval-every 1500 --eval-batches 32 \
        --save-every 1500 --log-every 100 --compile --cleanup-ckpts \
        --max-wall-minutes 300 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && ! strict_complete_ok "$OUT_S13/reasoning_only/train_results.json"; then
        log_msg "[STOP-EARLY] Arm 3 stopped cleanly before completion (checkpoint saved). Exiting."
        exit 0
    fi
fi

# ==============================================================================
# FINAL 4-CONDITION PHASE-0 EVALUATION
# ==============================================================================
if strict_complete_ok "$OUT_S13/phase0_eval_summary.json"; then
    log_msg "[SKIP-DONE] Final Phase-0 Evaluation already complete"
else
    run_cmd "Final 4-Condition Phase-0 Evaluation" 15 \
        "$PYTHON" scripts/eval_option4_phase0.py \
        --corpus-dir "$CORPUS_DIR" --out-root "$OUT_S13" \
        --val-batches 120 --max-probes 500 \
        --out-json "$OUT_S13/phase0_eval_summary.json" || exit 0
fi

log_msg "=== Slot 13 Option 4 Phase-0 Pipeline Complete ==="
