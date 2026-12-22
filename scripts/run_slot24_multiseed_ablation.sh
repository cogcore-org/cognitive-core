#!/usr/bin/env bash
# Slot 24 Step 5: 3-Seed Controlled Minitron Ablation on Qwen3-4B (seeds 42, 123, 456)
set -euo pipefail

STOP_BEFORE="${1:-17:45}"
export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
CORPUS="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/distill_corpus_v2.jsonl"
BASE_MODEL="/home/moy/llm/cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
OUT="/home/moy/llm/outputs/cognitive-core/slot24_publication_freeze/multiseed_ablation_qwen3"
LOG="$OUT/multiseed_ablation.log"
LOGITS_DIR="$OUT/logits_qwen3_tmp"

mkdir -p "$OUT" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] [multiseed] $*" | tee -a "$LOG"
}

# 1. Cache teacher logits once
if [ -f "$LOGITS_DIR/manifest.json" ] && "$PYTHON" -c "import json; m=json.loads(open('$LOGITS_DIR/manifest.json').read()); assert m['total_sequences']>=6400" 2>/dev/null; then
    log_msg "[SKIP-LOGITS] exists"
else
    log_msg "[START-LOGITS] Caching 6,400 top-64 logits for Qwen3-4B"
    "$PYTHON" scripts/cache_teacher_logits.py \
        --teacher-id "$BASE_MODEL" --corpus-jsonl "$CORPUS" \
        --out-dir "$LOGITS_DIR" --top-k 64 --max-length 640 \
        --max-samples 6400 --shard-size 400 \
        --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

# 2. 3 seeds x 2 methods
for sd in 42 123 456; do
    for method in wanda_reason ratio_wanda_contrastive; do
        tag="contrastive"
        [ "$method" = "wanda_reason" ] && tag="wanda_reason"
        ev_j="$OUT/eval_${tag}_s${sd}_n50.json"
        if [ -f "$ev_j" ] && "$PYTHON" -c "import json; d=json.loads(open('$ev_j').read()); assert 'pillar_d' in d" 2>/dev/null; then
            log_msg "[SKIP] $tag seed=$sd"
            continue
        fi
        mdir="$OUT/tmp_${tag}_s${sd}"
        log_msg "[RUN] method=$method seed=$sd"
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
            --teacher-id "$BASE_MODEL" --prune-method "$method" --contrastive-alpha 0.35 \
            --schedule "0.38:150" --align-multiple 128 --seed "$sd" \
            --cached-logits-dir "$LOGITS_DIR" \
            --lora-rank 64 --lora-alpha 128 --kl-weight 0.85 --learning-rate 1.5e-4 \
            --batch-size 1 --grad-accum 8 --max-length 640 --code-calib-weight 2 --cleanup-ckpts \
            --out-dir "$mdir" --max-wall-minutes 20 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$mdir/healed_model" \
            --pillars A,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
            --max-per-task 50 --code-max-tokens 512 --math-max-tokens 1024 \
            --out-json "$ev_j" --max-wall-minutes 20 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        rm -rf "$mdir"
    done
done

rm -rf "$LOGITS_DIR"

# 3. Aggregate mean ± std
"$PYTHON" - <<PY | tee -a "$LOG"
import json, statistics
from pathlib import Path
OUT = Path("$OUT")
summary = {}
for tag in ("wanda_reason", "contrastive"):
    rows = []
    for sd in (42, 123, 456):
        p = OUT / f"eval_{tag}_s{sd}_n50.json"
        if not p.exists(): continue
        d = json.loads(p.read_text())
        pa, pd = d.get("pillar_a", {}), d.get("pillar_d", {})
        rows.append({
            "seed": sd,
            "triviaqa": pa.get("triviaqa_closed", {}).get("em"),
            "nq": pa.get("nq_closed", {}).get("em"),
            "gsm8k": pd.get("gsm8k", {}).get("acc"),
            "math500": pd.get("math500", {}).get("acc"),
            "humaneval_plus": pd.get("humaneval_plus", {}).get("pass@1"),
        })
    agg = {}
    for k in ("triviaqa", "nq", "gsm8k", "math500", "humaneval_plus"):
        vs = [r[k] for r in rows if r[k] is not None]
        if vs:
            agg[k] = {"values": vs, "mean": round(statistics.fmean(vs), 4), "std": round(statistics.stdev(vs) if len(vs) > 1 else 0.0, 4)}
    summary[tag] = {"per_seed": rows, "stats": agg}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY
log_msg "[DONE] 3-seed Qwen3-4B ablation complete!"
