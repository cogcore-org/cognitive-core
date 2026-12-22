#!/usr/bin/env bash
set -euo pipefail

# Slot 14 — Option 4 Phase-0B Redesign Runner (100% offline, compiled pretraining)
# Arms (equal token budget = 750M tokens = 11,444 steps/arm):
#   1. Bug-fixed Dense-202M (`dense`)
#   2. DualBank-EntityMask-202M (`dualbank_entity`)
#   -> Intermediate gate eval (`phase0b_eval_intermediate.json`)
#   3. DualBank-SurpriseRoute-202M (`dualbank_surprise`, top-30% trunk surprise)
#   -> Final comprehensive eval (`phase0b_eval_summary.json`)

STOP_BEFORE="${1:-15:40}"
DRY_RUN="${2:-}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY="/home/moy/llm/envs/train/bin/python"
REPO="/home/moy/workspaces/projects/cognitive-core"
CORPUS_DIR="/home/moy/llm/datasets/cognitive-core/option4_pretrain"
OUT_ROOT="/home/moy/llm/outputs/cognitive-core/slot14_option4_redesign"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"

TOTAL_TOKENS=750000000
FACT_ROUTE_FRAC=0.30

cd "$REPO"

strict_complete_ok() {
  local dir="$1"
  local rf="$dir/train_results.json"
  if [[ ! -f "$rf" ]]; then
    return 1
  fi
  "$PY" -c "import json, sys; d=json.load(open('$rf')); sys.exit(0 if d.get('stop_reason') is None and int(d.get('completed_steps', 0)) > 0 else 1)"
}

minutes_until_stop() {
  "$PY" -c "
import datetime
hh, mm = map(int, '$STOP_BEFORE'.split(':'))
now = datetime.datetime.now()
target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
if target <= now - datetime.timedelta(hours=12):
    target += datetime.timedelta(days=1)
print(int((target - now).total_seconds() // 60))
"
}

run_arm() {
  local mode="$1"
  local arm_dir="$OUT_ROOT/$mode"
  local log_file="$LOG_DIR/${mode}.log"
  local mins
  mins=$(minutes_until_stop)

  if strict_complete_ok "$arm_dir"; then
    echo "[Slot14] Arm '$mode' already strictly completed — skipping."
    return 0
  fi

  if (( mins < 20 )); then
    echo "[Slot14] Only ${mins}m remaining before $STOP_BEFORE; skipping launch of '$mode'."
    return 0
  fi

  echo "[Slot14] $(date '+%Y-%m-%d %H:%M:%S %Z') Launching arm '$mode' (${TOTAL_TOKENS} tokens, ~${mins}m until $STOP_BEFORE)"
  local cmd=(
    "$PY" scripts/train_option4_pretrain.py
    --mode "$mode"
    --corpus-dir "$CORPUS_DIR"
    --out-dir "$arm_dir"
    --total-tokens "$TOTAL_TOKENS"
    --seq-len 1024
    --micro-batch-size 8
    --grad-accum 8
    --fact-route-frac "$FACT_ROUTE_FRAC"
    --lr 6e-4
    --min-lr 6e-5
    --warmup-steps 500
    --eval-every 1500
    --eval-batches 32
    --save-every 1500
    --log-every 100
    --compile
    --cleanup-ckpts
    --stop-before-local "$STOP_BEFORE"
  )

  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    echo "[DRY-RUN] ${cmd[*]}"
    return 0
  fi

  "${cmd[@]}" 2>&1 | tee -a "$log_file"
}

run_eval() {
  local out_json="$1"
  local log_file="$2"
  local mins
  mins=$(minutes_until_stop)

  if (( mins < 5 )); then
    echo "[Slot14] Only ${mins}m remaining before $STOP_BEFORE; skipping eval '$out_json'."
    return 0
  fi

  local cmd=(
    "$PY" scripts/eval_option4_phase0.py
    --corpus-dir "$CORPUS_DIR"
    --out-root "$OUT_ROOT"
    --fact-route-frac "$FACT_ROUTE_FRAC"
    --val-batches 120
    --max-probes 500
    --out-json "$out_json"
  )

  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    echo "[DRY-RUN] ${cmd[*]}"
    return 0
  fi

  echo "[Slot14] $(date '+%Y-%m-%d %H:%M:%S %Z') Running eval -> $out_json"
  "${cmd[@]}" 2>&1 | tee "$log_file"
}

echo "================================================================="
echo "Slot 14 — Option 4 Phase-0B Redesign"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S %Z') | Hard Stop: $STOP_BEFORE"
echo "Total Tokens/Arm: $TOTAL_TOKENS | Remaining: $(minutes_until_stop)m"
echo "Corpus: $CORPUS_DIR"
echo "Out Root: $OUT_ROOT"
echo "================================================================="

if [[ ! -f "$CORPUS_DIR/corpus_manifest.json" ]]; then
  echo "[Slot14] ERROR: Missing corpus manifest at $CORPUS_DIR/corpus_manifest.json"
  exit 1
fi

run_arm dense
run_arm dualbank_entity

if [[ "$DRY_RUN" == "--dry-run" ]] || strict_complete_ok "$OUT_ROOT/dualbank_entity"; then
  run_eval "$OUT_ROOT/phase0b_eval_intermediate.json" "$LOG_DIR/eval_intermediate.log"
fi

run_arm dualbank_surprise
run_eval "$OUT_ROOT/phase0b_eval_summary.json" "$LOG_DIR/eval_final.log"

echo "[Slot14] $(date '+%Y-%m-%d %H:%M:%S %Z') Pipeline finished cleanly."
