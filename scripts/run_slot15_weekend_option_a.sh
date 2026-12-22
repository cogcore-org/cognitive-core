#!/usr/bin/env bash
set -euo pipefail

# Slot 15 — Weekend Option A: Pretraining Amnesia vs. RLVR Faithfulness Stress Test
# Arms (3.0B tokens/arm = 45,777 steps at 65,536 tok/step):
#   1. dense (202M standard baseline)
#   2. lmlm_mask (202M, LMLM-style m_t=0 entity-span loss masking, zero parallel MLP)
#   3. dualbank_entity (202M trunk + 130M fact_mlp, SGTM gradient routing -> unplugged core)
#   4. dense_pruned15 (Chapter-1 contrastive 15% MLP pruning + 200 reason-only heal steps)
# Then all 4 arms undergo identical Stage-2A SFT + Stage-2B Balanced GRPO (RLVR) eval.

STOP_BEFORE="${1:-2026-12-14 15:40}"
DRY_RUN="${2:-}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY="/home/moy/llm/envs/train/bin/python"
REPO="/home/moy/workspaces/projects/cognitive-core"
CORPUS_DIR="/home/moy/llm/datasets/cognitive-core/option4_pretrain"
SFT_JSONL="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b/stage2_v2_sft.jsonl"
FAITHEVAL_CF="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/faitheval_counterfactual.jsonl"
FAITHEVAL_UNANS="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/faitheval_unanswerable.jsonl"
OUT_ROOT="/home/moy/llm/outputs/cognitive-core/slot15_weekend_option_a"
LOG_DIR="$OUT_ROOT/logs"

TOTAL_TOKENS=3000000000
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

stage2_complete_ok() {
  local dir="$1"
  local rf="$dir/stage2_rlvr_results.json"
  if [[ ! -f "$rf" ]]; then
    return 1
  fi
  "$PY" -c "import json, sys; d=json.load(open('$rf')); sys.exit(0 if d.get('stop_reason') is None and 'post_rlvr' in d.get('stages', {}) else 1)"
}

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

run_pretrain_arm() {
  local mode="$1"
  local arm_dir="$OUT_ROOT/$mode"
  local log_file="$LOG_DIR/pretrain_${mode}.log"
  local mins
  mins=$(minutes_until_stop)

  if strict_complete_ok "$arm_dir"; then
    echo "[Slot15] Pretrain arm '$mode' already strictly completed — skipping."
    return 0
  fi

  if (( mins < 20 )); then
    echo "[Slot15] Only ${mins}m remaining before '$STOP_BEFORE'; skipping pretrain '$mode'."
    return 0
  fi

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
    --eval-every 3000
    --eval-batches 32
    --save-every 3000
    --log-every 200
    --compile
    --cleanup-ckpts
    --max-wall-minutes 3600
    --stop-before-local "$STOP_BEFORE"
  )

  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    echo "[DRY-RUN] ${cmd[*]}"
    return 0
  fi

  mkdir -p "$LOG_DIR"
  echo "[Slot15] $(date '+%Y-%m-%d %H:%M:%S %Z') Launching pretrain '$mode' (${TOTAL_TOKENS} tokens, ~${mins}m remaining)"
  "${cmd[@]}" 2>&1 | tee -a "$log_file"
}

run_prune_arm() {
  local out_dir="$OUT_ROOT/dense_pruned15"
  local log_file="$LOG_DIR/prune_dense15.log"
  local mins
  mins=$(minutes_until_stop)

  if strict_complete_ok "$out_dir"; then
    echo "[Slot15] Prune arm 'dense_pruned15' already completed — skipping."
    return 0
  fi
  if [[ "$DRY_RUN" != "--dry-run" ]] && ! strict_complete_ok "$OUT_ROOT/dense"; then
    echo "[Slot15] Cannot prune: 'dense' has not completed yet."
    return 1
  fi
  if (( mins < 10 )); then
    echo "[Slot15] Only ${mins}m remaining; skipping pruning."
    return 0
  fi

  local cmd=(
    "$PY" scripts/prune_option4_dense_contrastive.py
    --src-dir "$OUT_ROOT/dense/final_model"
    --corpus-dir "$CORPUS_DIR"
    --out-dir "$out_dir"
    --prune-ratio 0.15
    --alpha 0.35
    --calib-batches 16
    --heal-steps 200
    --batch-size 4
    --grad-accum 8
    --seq-len 1024
    --lr 1e-4
  )

  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    echo "[DRY-RUN] ${cmd[*]}"
    return 0
  fi

  mkdir -p "$LOG_DIR"
  echo "[Slot15] $(date '+%Y-%m-%d %H:%M:%S %Z') Launching Chapter-1 contrastive pruning -> dense_pruned15"
  "${cmd[@]}" 2>&1 | tee "$log_file"
}

run_phase1_eval() {
  local out_json="$OUT_ROOT/phase1_pretrain_eval.json"
  local log_file="$LOG_DIR/phase1_pretrain_eval.log"
  local mins
  mins=$(minutes_until_stop)

  if [[ -f "$out_json" ]]; then
    echo "[Slot15] Phase-1 pretrain eval already present — skipping."
    return 0
  fi
  if (( mins < 10 )); then
    echo "[Slot15] Only ${mins}m remaining; skipping Phase-1 eval."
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

  mkdir -p "$LOG_DIR"
  echo "[Slot15] $(date '+%Y-%m-%d %H:%M:%S %Z') Running Phase-1 pretrain evaluation -> $out_json"
  "${cmd[@]}" 2>&1 | tee "$log_file"
}

run_stage2_arm() {
  local arm_name="$1"
  local base_model_dir="$2"
  local arm_out="$OUT_ROOT/stage2_rlvr/$arm_name"
  local log_file="$LOG_DIR/stage2_${arm_name}.log"
  local mins
  mins=$(minutes_until_stop)

  if stage2_complete_ok "$arm_out"; then
    echo "[Slot15] Stage-2 RLVR '$arm_name' already completed — skipping."
    return 0
  fi
  if [[ "$DRY_RUN" != "--dry-run" ]] && [[ ! -f "$base_model_dir/model.safetensors" ]]; then
    echo "[Slot15] Missing base model at $base_model_dir — skipping Stage-2 for '$arm_name'."
    return 0
  fi
  if (( mins < 20 )); then
    echo "[Slot15] Only ${mins}m remaining; skipping Stage-2 '$arm_name'."
    return 0
  fi

  local cmd=(
    "$PY" scripts/train_option4_stage2_rlvr.py
    --arm-name "$arm_name"
    --base-model-dir "$base_model_dir"
    --corpus-dir "$CORPUS_DIR"
    --out-dir "$arm_out"
    --sft-jsonl "$SFT_JSONL"
    --faitheval-cf "$FAITHEVAL_CF"
    --faitheval-unans "$FAITHEVAL_UNANS"
    --sft-steps 2500
    --sft-batch-size 4
    --sft-grad-accum 8
    --sft-lr 5e-5
    --grpo-steps 400
    --group-size 4
    --grpo-batch-size 2
    --grpo-lr 5e-6
    --kl-coef 0.08
    --max-gen-tokens 64
    --max-eval-probes 500
    --val-batches 40
    --stop-before-local "$STOP_BEFORE"
  )

  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    echo "[DRY-RUN] ${cmd[*]}"
    return 0
  fi

  mkdir -p "$LOG_DIR"
  echo "[Slot15] $(date '+%Y-%m-%d %H:%M:%S %Z') Launching Stage-2 SFT+GRPO for '$arm_name' (~${mins}m remaining)"
  "${cmd[@]}" 2>&1 | tee "$log_file"
}

run_aggregate_summary() {
  local summary_json="$OUT_ROOT/slot15_final_comparison.json"
  if [[ "$DRY_RUN" == "--dry-run" ]]; then
    echo "[DRY-RUN] Aggregate stage2_rlvr_results.json -> $summary_json"
    return 0
  fi

  "$PY" -c "
import json, pathlib
root = pathlib.Path('$OUT_ROOT')
arms = {}
for name in ('dense', 'dense_pruned15', 'dualbank_entity_unplugged', 'lmlm_mask'):
    rf = root / 'stage2_rlvr' / name / 'stage2_rlvr_results.json'
    if rf.exists():
        arms[name] = json.loads(rf.read_text(encoding='utf-8'))
summary = {'out_root': str(root), 'arms': arms}
out_path = pathlib.Path('$summary_json')
out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(f'[Slot15] Aggregated {len(arms)} arms into {out_path}', flush=True)
"
}

echo "================================================================="
echo "Slot 15 — Weekend Option A (SGTM vs LMLM vs Prune + RLVR Faithfulness)"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S %Z') | Hard Stop: $STOP_BEFORE"
echo "Tokens/Arm: $TOTAL_TOKENS | Remaining: $(minutes_until_stop)m"
echo "Out Root: $OUT_ROOT"
echo "================================================================="

if [[ ! -f "$CORPUS_DIR/corpus_manifest.json" ]]; then
  echo "[Slot15] ERROR: Missing corpus manifest at $CORPUS_DIR/corpus_manifest.json"
  exit 1
fi
if [[ ! -f "$SFT_JSONL" ]]; then
  echo "[Slot15] ERROR: Missing Stage-2 SFT dataset at $SFT_JSONL"
  exit 1
fi

run_pretrain_arm dense
run_pretrain_arm lmlm_mask
run_pretrain_arm dualbank_entity
run_prune_arm
run_phase1_eval

run_stage2_arm dense "$OUT_ROOT/dense/final_model"
run_stage2_arm dense_pruned15 "$OUT_ROOT/dense_pruned15/final_model"
run_stage2_arm dualbank_entity_unplugged "$OUT_ROOT/dualbank_entity/final_model_unplugged"
run_stage2_arm lmlm_mask "$OUT_ROOT/lmlm_mask/final_model"

run_aggregate_summary
echo "[Slot15] $(date '+%Y-%m-%d %H:%M:%S %Z') Weekend pipeline finished cleanly."
