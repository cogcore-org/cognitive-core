#!/usr/bin/env bash
set -euo pipefail

# Slot 17 — Master Runner (100% Offline, Hard Stop 17:40 GMT)
#   Part 1 (~40m): Realistic sentinel-free distractor-RAG + buried-CF RLVR over Slot 16 seed=42 CPT models
#   Part 2 (~12h): Independent seed=123 850M pretraining + phase0 eval + bioS CPT + distractor RLVR

STOP_BEFORE="${1:-17:40}"
DRY_RUN="${2:-}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY="/home/moy/llm/envs/train/bin/python"
REPO="/home/moy/workspaces/projects/cognitive-core"
CORPUS_DIR="/home/moy/llm/datasets/cognitive-core/option4_pretrain"
SFT_JSONL="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b/stage2_v2_sft.jsonl"
SLOT16_ROOT="/home/moy/llm/outputs/cognitive-core/slot16_bios_rlvr_stress"

OUT_ROOT="/home/moy/llm/outputs/cognitive-core/slot17_distractor_and_seed123"
PART1_OUT="$OUT_ROOT/part1_seed42_distractor"
PART2_PRE="$OUT_ROOT/part2_seed123_pretrain"
PART2_CPT="$OUT_ROOT/part2_seed123_bios_cpt"
PART2_OUT="$OUT_ROOT/part2_seed123_distractor"
LOG_DIR="$OUT_ROOT/logs"

SEED123_TOKENS=850000000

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

distractor_ok() {
  local sf="$1/slot17_distractor_summary.json"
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

run_pretrain_seed123() {
  local mode="$1"
  local arm_dir="$PART2_PRE/$mode"
  local mins
  mins=$(minutes_until_stop)
  if strict_pretrain_ok "$arm_dir"; then
    echo "[Slot17:Seed123] Pretrain '$mode' already completed — skipping."
    return 0
  fi
  if (( mins < 20 )); then
    echo "[Slot17:Seed123] Only ${mins}m left — skipping pretrain '$mode'."
    return 0
  fi
  echo "[Slot17:Seed123] $(date '+%Y-%m-%d %H:%M:%S %Z') Launching pretrain '$mode' (seed=123, ${SEED123_TOKENS} tok, ~${mins}m left)"
  run_cmd "$LOG_DIR/part2_pretrain_${mode}.log" \
    "$PY" scripts/train_option4_pretrain.py \
    --mode "$mode" \
    --corpus-dir "$CORPUS_DIR" \
    --out-dir "$arm_dir" \
    --total-tokens "$SEED123_TOKENS" \
    --seq-len 1024 \
    --micro-batch-size 8 \
    --grad-accum 8 \
    --fact-route-frac 0.30 \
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
    --max-wall-minutes 950 \
    --stop-before-local "$STOP_BEFORE"
}

echo "================================================================="
echo "Slot 17 — Distractor-RAG RLVR (Part 1) + Seed=123 Replication (Part 2)"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S %Z') | Hard Stop: $STOP_BEFORE | Remaining: $(minutes_until_stop)m"
echo "Out Root: $OUT_ROOT"
echo "================================================================="

# Part 1: Realistic Distractor-RAG RLVR on existing Slot 16 seed=42 checkpoints
if distractor_ok "$PART1_OUT" 4; then
  echo "[Slot17:Part1] Already complete — skipping."
else
  run_cmd "$LOG_DIR/part1_distractor.log" \
    "$PY" scripts/run_slot17_distractor_rlvr.py \
    --cpt-root "$SLOT16_ROOT" \
    --corpus-dir "$CORPUS_DIR" \
    --sft-jsonl "$SFT_JSONL" \
    --out-dir "$PART1_OUT" \
    --arms dense_cpt,lmlm_cpt,sgtm_entity_cpt,dense_cpt_pruned20 \
    --bios-seed 42 \
    --sft-steps 1000 \
    --grpo-steps 300 \
    --group-size 4 \
    --grpo-batch-size 2 \
    --grpo-lr 2e-5 \
    --kl-coef 0.01 \
    --max-gen-tokens 32 \
    --stop-before-local "$STOP_BEFORE"
fi

# Part 2A: Independent seed=123 pretraining (850M tokens/arm) + Phase-0 eval
run_pretrain_seed123 dense
run_pretrain_seed123 lmlm_mask
run_pretrain_seed123 dualbank_entity

if [[ "$DRY_RUN" == "--dry-run" ]] || (strict_pretrain_ok "$PART2_PRE/dense" && strict_pretrain_ok "$PART2_PRE/lmlm_mask" && strict_pretrain_ok "$PART2_PRE/dualbank_entity"); then
  if [[ ! -f "$PART2_PRE/phase0_eval_seed123.json" ]]; then
    run_cmd "$LOG_DIR/part2_phase0_eval.log" \
      "$PY" scripts/eval_option4_phase0.py \
      --corpus-dir "$CORPUS_DIR" \
      --out-root "$PART2_PRE" \
      --fact-route-frac 0.30 \
      --val-batches 120 \
      --max-probes 500 \
      --out-json "$PART2_PRE/phase0_eval_seed123.json"
  fi
fi

# Part 2B: Seed=123 bioS CPT-only + Sentinel-free Distractor RLVR
if (( $(minutes_until_stop) >= 25 )) || [[ "$DRY_RUN" == "--dry-run" ]]; then
  run_cmd "$LOG_DIR/part2_bios_cpt.log" \
    "$PY" scripts/run_slot16_bios_rlvr.py \
    --slot15-root "$PART2_PRE" \
    --corpus-dir "$CORPUS_DIR" \
    --sft-jsonl "$SFT_JSONL" \
    --out-dir "$PART2_CPT" \
    --arms dense_cpt,lmlm_cpt,sgtm_entity_cpt \
    --cpt-steps 400 \
    --cpt-lr 3e-4 \
    --cpt-min-lr 3e-5 \
    --cpt-warmup 30 \
    --compile \
    --cpt-only \
    --seed 123 \
    --stop-before-local "$STOP_BEFORE"
fi

if distractor_ok "$PART2_OUT" 3; then
  echo "[Slot17:Part2] Distractor RLVR already complete — skipping."
elif (( $(minutes_until_stop) >= 20 )) || [[ "$DRY_RUN" == "--dry-run" ]]; then
  run_cmd "$LOG_DIR/part2_distractor.log" \
    "$PY" scripts/run_slot17_distractor_rlvr.py \
    --cpt-root "$PART2_CPT" \
    --corpus-dir "$CORPUS_DIR" \
    --sft-jsonl "$SFT_JSONL" \
    --out-dir "$PART2_OUT" \
    --arms dense_cpt,lmlm_cpt,sgtm_entity_cpt \
    --bios-seed 123 \
    --sft-steps 1000 \
    --grpo-steps 300 \
    --group-size 4 \
    --grpo-batch-size 2 \
    --grpo-lr 2e-5 \
    --kl-coef 0.01 \
    --max-gen-tokens 32 \
    --seed 123 \
    --stop-before-local "$STOP_BEFORE"
fi

echo "[Slot17] $(date '+%Y-%m-%d %H:%M:%S %Z') Pipeline finished cleanly."
