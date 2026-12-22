#!/usr/bin/env bash
set -euo pipefail

# Slot 16 — Controlled bioS Heavy-Memorization + RLVR Faithfulness Stress Test (100% Offline)
# Default hard stop 17:50 GMT for the 14:06 -> 18:06 GMT 4-hour GPU window.

STOP_BEFORE="${1:-17:50}"
DRY_RUN="${2:-}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY="/home/moy/llm/envs/train/bin/python"
REPO="/home/moy/workspaces/projects/cognitive-core"
OUT_DIR="/home/moy/llm/outputs/cognitive-core/slot16_bios_rlvr_stress"
LOG_DIR="$OUT_DIR/logs"

cd "$REPO"

cmd=(
  "$PY" scripts/run_slot16_bios_rlvr.py
  --slot15-root /home/moy/llm/outputs/cognitive-core/slot15_weekend_option_a
  --corpus-dir /home/moy/llm/datasets/cognitive-core/option4_pretrain
  --sft-jsonl /home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b/stage2_v2_sft.jsonl
  --out-dir "$OUT_DIR"
  --arms dense_cpt,lmlm_cpt,sgtm_entity_cpt,dense_cpt_pruned20
  --cpt-steps 400
  --cpt-lr 3e-4
  --cpt-min-lr 3e-5
  --cpt-warmup 30
  --compile
  --prune-ratio 0.20
  --prune-alpha 0.35
  --heal-steps 100
  --sft-steps 1000
  --sft-batch-size 4
  --sft-grad-accum 4
  --sft-lr 5e-5
  --grpo-steps 250
  --group-size 4
  --grpo-batch-size 2
  --grpo-lr 2e-5
  --kl-coef 0.02
  --max-gen-tokens 32
  --min-dense-post-sft-em 0.25
  --stop-before-local "$STOP_BEFORE"
)

echo "================================================================="
echo "Slot 16 — bioS Multi-Paraphrase Heavy-Mem + RLVR Faithfulness"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S %Z') | Hard Stop: $STOP_BEFORE"
echo "Out Dir: $OUT_DIR"
echo "================================================================="

if [[ "$DRY_RUN" == "--dry-run" ]]; then
  echo "[DRY-RUN] ${cmd[*]}"
  exit 0
fi

mkdir -p "$LOG_DIR"
"${cmd[@]}" 2>&1 | tee "$LOG_DIR/slot16.log"
