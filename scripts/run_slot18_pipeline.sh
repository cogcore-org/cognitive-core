#!/usr/bin/env bash
set -euo pipefail

# Slot 18 Part 2B — DeepSeek Engram vs. Engram-SGTM Architectural Bake-Off (seed=123, 100% Offline)
#   1. 850M pretraining for engram_vanilla & engram_sgtm (seed=123)
#   2. Phase-0 eval (plugged + unplugged)
#   3. bioS CPT (seed=123, 400 steps)
#   4. Both Slot 17 (uncalibrated) and Slot 18 (TruthRL calibrated) distractor RLVR evals

STOP_BEFORE="${1:-14:40}"
DRY_RUN="${2:-}"
ENGRAM_TOKENS="${ENGRAM_TOKENS:-850000000}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY="/home/moy/llm/envs/train/bin/python"
REPO="/home/moy/workspaces/projects/cognitive-core"
CORPUS_DIR="/home/moy/llm/datasets/cognitive-core/option4_pretrain"
SFT_JSONL="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b/stage2_v2_sft.jsonl"

OUT_ROOT="/home/moy/llm/outputs/cognitive-core/slot18_truthrl_and_engram"
PRE_DIR="$OUT_ROOT/part2_seed123_engram"
CPT_DIR="$OUT_ROOT/part2_seed123_engram_cpt"
SLOT17_DIR="$OUT_ROOT/part2_seed123_engram_slot17"
SLOT18_DIR="$OUT_ROOT/part2_seed123_engram_truthrl"
LOG_DIR="$OUT_ROOT/logs"

cd "$REPO"

minutes_until_stop() {
  "$PY" -c "
import datetime
raw = '''$STOP_BEFORE'''.strip()
now = datetime.datetime.now()
if '-' in raw:
    target = datetime.datetime.fromisoformat(raw.replace(' ', 'T'))
else:
    hh, mm = map(int, raw.split(':'))
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now:
        target += datetime.timedelta(days=1)
print(int((target - now).total_seconds() // 60))
"
}

strict_pretrain_ok() {
  local rf="$1/train_results.json"
  [[ -f "$rf" ]] && "$PY" -c "import json, sys; d=json.load(open('$rf')); sys.exit(0 if d.get('stop_reason') is None and int(d.get('completed_steps', 0)) > 0 else 1)"
}

json_summary_ok() {
  local sf="$1"
  local n_req="$2"
  [[ -f "$sf" ]] && "$PY" -c "import json, sys; d=json.load(open('$sf')); sys.exit(0 if d.get('stop_reason') is None and len(d.get('arms', {})) >= $n_req else 1)"
}

run_cmd() {
  local logf="$1"
  shift
  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    echo "[DRY-RUN] $*"
    return 0
  fi
  mkdir -p "$LOG_DIR"
  "$@" 2>&1 | tee -a "$logf"
}

run_pretrain_engram() {
  local mode="$1"
  local arm_dir="$PRE_DIR/$mode"
  local mins
  mins=$(minutes_until_stop)
  if strict_pretrain_ok "$arm_dir"; then
    echo "[Slot18:Engram] Pretrain '$mode' already complete — skipping."
    return 0
  fi
  if (( mins < 20 )); then
    echo "[Slot18:Engram] Only ${mins}m left — skipping pretrain '$mode'."
    return 0
  fi
  echo "[Slot18:Engram] $(date '+%Y-%m-%d %H:%M:%S %Z') Launching pretrain '$mode' (seed=123, ${ENGRAM_TOKENS} tok, ~${mins}m left)"
  run_cmd "$LOG_DIR/part2_pretrain_${mode}.log" \
    "$PY" scripts/train_option4_pretrain.py \
    --mode "$mode" \
    --corpus-dir "$CORPUS_DIR" \
    --out-dir "$arm_dir" \
    --total-tokens "$ENGRAM_TOKENS" \
    --seq-len 1024 \
    --micro-batch-size 8 \
    --grad-accum 8 \
    --engram-layers "2,7,13,19" \
    --engram-vocab-size 30727 \
    --engram-dim 256 \
    --engram-num-heads 4 \
    --lr 6e-4 \
    --min-lr 6e-5 \
    --warmup-steps 500 \
    --eval-every 1500 \
    --eval-batches 32 \
    --save-every 1500 \
    --log-every 200 \
    --seed 123 \
    --compile \
    --cleanup-ckpts \
    --max-wall-minutes 760 \
    --stop-before-local "$STOP_BEFORE"
}

echo "================================================================="
echo "Slot 18 Part 2B — Engram vs. Engram-SGTM Architectural Bake-Off"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S %Z') | Hard Stop: $STOP_BEFORE | Tokens: $ENGRAM_TOKENS"
echo "================================================================="

run_pretrain_engram "engram_vanilla"
run_pretrain_engram "engram_sgtm"

PHASE0_JSON="$PRE_DIR/phase0_eval_engram_seed123.json"
if strict_pretrain_ok "$PRE_DIR/engram_vanilla" && strict_pretrain_ok "$PRE_DIR/engram_sgtm"; then
  if [[ -f "$PHASE0_JSON" ]]; then
    echo "[Slot18:Phase0] Already complete — skipping."
  else
    run_cmd "$LOG_DIR/part2_phase0_engram.log" \
      "$PY" scripts/eval_option4_phase0.py \
      --corpus-dir "$CORPUS_DIR" \
      --out-root "$PRE_DIR" \
      --val-batches 120 \
      --max-probes 500 \
      --out-json "$PHASE0_JSON"
  fi
fi

if json_summary_ok "$CPT_DIR/slot16_summary.json" 2; then
  echo "[Slot18:EngramCPT] Already complete — skipping."
elif strict_pretrain_ok "$PRE_DIR/engram_vanilla" && strict_pretrain_ok "$PRE_DIR/engram_sgtm"; then
  run_cmd "$LOG_DIR/part2_bios_cpt.log" \
    "$PY" scripts/run_slot16_bios_rlvr.py \
    --engram-vanilla-dir "$PRE_DIR/engram_vanilla/final_model" \
    --engram-sgtm-dir "$PRE_DIR/engram_sgtm/final_model" \
    --corpus-dir "$CORPUS_DIR" \
    --sft-jsonl "$SFT_JSONL" \
    --out-dir "$CPT_DIR" \
    --arms "engram_vanilla_cpt,engram_sgtm_cpt" \
    --cpt-only \
    --cpt-steps 400 \
    --seed 123 \
    --compile \
    --max-wall-minutes 760 \
    --stop-before-local "$STOP_BEFORE"
fi

if json_summary_ok "$SLOT17_DIR/slot17_distractor_summary.json" 2; then
  echo "[Slot18:EngramSlot17] Already complete — skipping."
elif json_summary_ok "$CPT_DIR/slot16_summary.json" 2; then
  run_cmd "$LOG_DIR/part2_engram_slot17.log" \
    "$PY" scripts/run_slot17_distractor_rlvr.py \
    --cpt-root "$CPT_DIR" \
    --corpus-dir "$CORPUS_DIR" \
    --sft-jsonl "$SFT_JSONL" \
    --out-dir "$SLOT17_DIR" \
    --arms "engram_vanilla_cpt,engram_sgtm_cpt" \
    --bios-seed 123 \
    --sft-steps 1000 \
    --grpo-steps 300 \
    --seed 123 \
    --max-wall-minutes 760 \
    --stop-before-local "$STOP_BEFORE"
fi

if json_summary_ok "$SLOT18_DIR/slot18_truthrl_summary.json" 2; then
  echo "[Slot18:EngramTruthRL] Already complete — skipping."
elif json_summary_ok "$CPT_DIR/slot16_summary.json" 2; then
  run_cmd "$LOG_DIR/part2_engram_truthrl.log" \
    "$PY" scripts/run_slot18_truthrl_distractor.py \
    --cpt-root "$CPT_DIR" \
    --corpus-dir "$CORPUS_DIR" \
    --sft-jsonl "$SFT_JSONL" \
    --out-dir "$SLOT18_DIR" \
    --arms "engram_vanilla_cpt,engram_sgtm_cpt" \
    --bios-seed 123 \
    --sft-steps 1000 \
    --grpo-steps 300 \
    --seed 123 \
    --max-wall-minutes 760 \
    --stop-before-local "$STOP_BEFORE"
fi

echo "================================================================="
echo "Slot 18 Part 2B Pipeline Finished: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "================================================================="
