#!/usr/bin/env bash
set -euo pipefail

# Slot 2 Pipeline: Finish CogCore-2.2B D+E, build 1.5M wiki leads index, cache verified Teacher CoT, and train/eval CogCore-3.1B v3.
STOP_BEFORE="${1:-13:45}"
PY="/home/moy/llm/envs/train/bin/python"
REPO="/home/moy/workspaces/projects/cognitive-core"
OUT_ROOT="/home/moy/llm/outputs/cognitive-core/slot1_qwen3.5_4b"
DATA_DIR="/home/moy/llm/datasets/cognitive-core/slot1_4pillar"
TEACHER_DIR="/home/moy/llm/models/cognitive-core/qwen3.5_4b_text"
COT_CACHE="$DATA_DIR/teacher_cot_qwen35_4b.jsonl"
WIKI_LEADS_DB="${2:-$DATA_DIR/wiki_leads_full.db}"

export PYTHONPATH="$REPO/src"
export MPLCONFIGDIR="/tmp/mpl"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "[Slot2] Step 1: Finish CogCore-2.2B Pillars D+E (n=40)..."
"$PY" "$REPO/scripts/slot1_eval_4pillar.py" \
  --model-type cogcore \
  --pruned-dir "$OUT_ROOT/p3_mlp50_l20/healed_model" \
  --checkpoint "$OUT_ROOT/p3_mlp50_l20_cogcore/final_cogcore.safetensors" \
  --layer-split auto \
  --pillars D,E \
  --max-per-task 40 \
  --max-wall-minutes 25 \
  --stop-before-local "$STOP_BEFORE" \
  --out-json "$OUT_ROOT/eval_cogcore_2.2b_de.json" \
  --save-samples "$OUT_ROOT/samples_cogcore_2.2b_d.jsonl"

"$PY" -c '
import json
from pathlib import Path
base_p = Path("'"$OUT_ROOT"'/eval_cogcore_2.2b_full.json")
de_p = Path("'"$OUT_ROOT"'/eval_cogcore_2.2b_de.json")
base = json.loads(base_p.read_text())
de = json.loads(de_p.read_text())
base["pillar_d"] = de["pillar_d"]
base["stop_reason"] = de.get("stop_reason")
base["peak_vram_gb"] = max(float(base.get("peak_vram_gb", 0.0)), float(de.get("peak_vram_gb", 0.0)))
tps, ms = [], []
for pk in ("pillar_a", "pillar_b", "pillar_c", "pillar_d"):
    for tv in (base.get(pk) or {}).values():
        if isinstance(tv, dict):
            if "tok_per_sec" in tv: tps.append(float(tv["tok_per_sec"]))
            if "ms" in tv: ms.append(float(tv["ms"]))
base["pillar_e_systems"] = {
    "params": base["params"],
    "peak_vram_gb": base["peak_vram_gb"],
    "overall_mean_tok_per_sec": round(sum(tps) / max(1, len(tps)), 1),
    "overall_mean_ms": round(sum(ms) / max(1, len(ms)), 1),
}
base_p.write_text(json.dumps(base, indent=2))
'

echo "[Slot2] Step 2: Check Wikipedia Leads FTS5 Index ($WIKI_LEADS_DB)..."
if [[ ! -f "$WIKI_LEADS_DB" ]]; then
  echo "[Slot2] $WIKI_LEADS_DB not found locally; building 1.5M wiki_leads fallback..."
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$PY" "$REPO/scripts/build_hybrid_knowledge_db.py" \
    --out-dir "$(dirname "$WIKI_LEADS_DB")" \
    --mode wiki_leads \
    --wiki-articles 1500000 \
    --db-name "$(basename "$WIKI_LEADS_DB")"
fi

echo "[Slot2] Step 3: Cache verified Teacher CoT & paired abstention traces..."
"$PY" "$REPO/scripts/generate_teacher_cot_cache.py" \
  --teacher-id "$TEACHER_DIR" \
  --out-jsonl "$COT_CACHE" \
  --max-per-domain 250 \
  --max-wall-minutes 35 \
  --stop-before-local "$STOP_BEFORE"

echo "[Slot2] Step 4a: Train CogCore-3.1B v3 Stage 1 (Taylor Contrastive + 1500-step KL distillation)..."
"$PY" "$REPO/scripts/slot1_pareto_iterative_prune.py" \
  --teacher-id "$TEACHER_DIR" \
  --prune-method ratio_taylor_contrastive \
  --non-uniform \
  --schedule "0.25:200,0.40:250,0.50:1500" \
  --learning-rate 2.5e-5 \
  --grad-accum 16 \
  --kl-weight 0.90 \
  --teacher-cot-jsonl "$COT_CACHE" \
  --cleanup-ckpts \
  --out-dir "$OUT_ROOT/p1_mlp50_v3" \
  --max-wall-minutes 180 \
  --stop-before-local "$STOP_BEFORE"

echo "[Slot2] Step 4b: Stage 2a WP2 ONLY (300 steps w/ Teacher CoT + Paired Contrastive Abstention)..."
"$PY" "$REPO/scripts/slot2_instruct_wp2_multidomain_rlvr.py" \
  --healed-dir "$OUT_ROOT/p1_mlp50_v3/healed_model" \
  --out-dir "$OUT_ROOT/p1_mlp50_v3_cogcore" \
  --stage wp2_only \
  --layer-split auto \
  --wp2-steps 300 \
  --wp2-batch-size 1 \
  --wp2-grad-accum 16 \
  --wp2-max-length 640 \
  --teacher-cot-jsonl "$COT_CACHE" \
  --max-wall-minutes 90 \
  --stop-before-local "$STOP_BEFORE"

echo "[Slot2] Step 4c: Stage 2b GRPO ONLY (60 steps, 384-tok rollouts, non-terse verifier)..."
"$PY" "$REPO/scripts/slot2_instruct_wp2_multidomain_rlvr.py" \
  --healed-dir "$OUT_ROOT/p1_mlp50_v3/healed_model" \
  --out-dir "$OUT_ROOT/p1_mlp50_v3_cogcore" \
  --stage grpo_only \
  --layer-split auto \
  --grpo-steps 60 \
  --prompts-per-step 4 \
  --group-size 4 \
  --grpo-lr 4.0e-6 \
  --kl-coef 0.10 \
  --grpo-max-new-tokens 384 \
  --teacher-cot-jsonl "$COT_CACHE" \
  --ref-cpu-offload disk_swap \
  --cleanup-ckpts \
  --max-wall-minutes 120 \
  --stop-before-local "$STOP_BEFORE"

echo "[Slot2] Step 4d: Evaluate CogCore-3.1B v3 (n=60) against 1.5M Wiki Leads Reranker..."
"$PY" "$REPO/scripts/slot1_eval_4pillar.py" \
  --model-type cogcore \
  --pruned-dir "$OUT_ROOT/p1_mlp50_v3/healed_model" \
  --checkpoint "$OUT_ROOT/p1_mlp50_v3_cogcore/final_cogcore.safetensors" \
  --layer-split auto \
  --pillars A,B,C,D,E \
  --kb-path "$WIKI_LEADS_DB" \
  --max-per-task 60 \
  --max-wall-minutes 90 \
  --stop-before-local "$STOP_BEFORE" \
  --out-json "$OUT_ROOT/eval_cogcore_3.1b_v3_full.json" \
  --save-samples "$OUT_ROOT/samples_cogcore_3.1b_v3_full.jsonl"
