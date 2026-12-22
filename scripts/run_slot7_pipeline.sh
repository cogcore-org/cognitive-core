#!/usr/bin/env bash
# Self-chaining, resumable, time-guarded pipeline runner for Working Slot 7 (100% local, zero interactive prompts).

set -euo pipefail

STOP_BEFORE="16:45"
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
TEACHER_DIR="/home/moy/llm/models/cognitive-core/qwen3.5_9b_text"
KB_PATH="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
DATA_S1="/home/moy/llm/datasets/cognitive-core/slot1_4pillar"
DATA_S2="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b"
OUT_ROOT="/home/moy/llm/outputs/cognitive-core/slot2_qwen3.5_9b"

P3_PRUNE="$OUT_ROOT/p3_mlp50_balanced"
P3_S2="$OUT_ROOT/p3_mlp50_direct_s2"
P3_SOUP="$OUT_ROOT/p3_mlp50_direct_s2_soup"
WINNER_TXT="$OUT_ROOT/p3_winner_path.txt"
LOG_FILE="$OUT_ROOT/slot7_pipeline.log"

mkdir -p "$OUT_ROOT" "$MPLCONFIGDIR"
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
# Only treat negative delta beyond -12h as tomorrow; otherwise already past cutoff -> 0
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

check_inputs_exist() {
    local req_files=(
        "$TEACHER_DIR/config.json"
        "$KB_PATH"
        "$DATA_S2/stage2_v2_sft.jsonl"
        "$DATA_S2/teacher_rft_qwen35_9b.jsonl"
        "$DATA_S2/code_exec_train_rlvr.jsonl"
        "$DATA_S2/teacher_logits_k64"
    )
    for p in "${req_files[@]}"; do
        if [ ! -e "$p" ]; then
            log_msg "ERROR: Required path missing: $p"
            exit 1
        fi
    done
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

select_p3_winner() {
    if [ "$DRY_RUN" = "1" ]; then
        echo "$P3_S2/final_model"
        return 0
    fi
    "$PYTHON" - "$OUT_ROOT" "$P3_S2/final_model" "$P3_SOUP/final_model" "$WINNER_TXT" << 'PYEOF'
import json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
m_base, m_soup, winner_txt = sys.argv[2], sys.argv[3], Path(sys.argv[4])

keys = [
    ("pillar_b", "faitheval_counterfactual", "acc"),
    ("pillar_b", "faitheval_unanswerable", "acc"),
    ("pillar_b", "faitheval_inconsistent", "acc"),
    ("pillar_b", "clasheval", "context_adherence"),
    ("pillar_b", "abstention_suite", "overall_acc"),
    ("pillar_c", "medical_pubmedqa", "acc"),
    ("pillar_c", "finance_bench", "score"),
    ("pillar_c", "legal_qa", "yes_no_acc"),
    ("pillar_d", "ifeval", "inst_strict_acc"),
    ("pillar_d", "gsm8k", "acc"),
    ("pillar_d", "math500", "acc"),
    ("pillar_d", "humaneval_plus", "pass@1"),
    ("pillar_d", "mbpp", "pass@1"),
    ("pillar_d", "bfcl_tool_call", "exact_match"),
]

def score_eval(path: Path) -> float | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("stop_reason") is not None:
        return None
    vals = []
    for p, t, k in keys:
        obj = (d.get(p) or {}).get(t) or {}
        v = obj.get(k)
        if v is None and t == "legal_qa":
            v = obj.get("f1")
        if v is not None:
            vals.append(float(v))
    return (sum(vals) / len(vals)) if vals else None

s_base = score_eval(out_root / "eval_cogcore_6.5b_p3_direct_s2.json")
s_soup = score_eval(out_root / "eval_cogcore_6.5b_p3_direct_s2_soup.json")

winner = m_base
if s_soup is not None and (s_base is None or s_soup >= s_base) and Path(m_soup, "pruning_report.json").exists():
    winner = m_soup
winner_txt.write_text(winner + "\n", encoding="utf-8")
print(f"[SelectWinner] direct_s2={s_base} vs soup={s_soup} -> {winner}", file=sys.stderr)
print(winner)
PYEOF
}

compile_scorecards() {
    if [ "$DRY_RUN" = "1" ]; then
        log_msg "[DRY-RUN] WOULD COMPILE scorecards & plots from completed n=40 and n=100 JSONs"
        return 0
    fi
    local args40=(
        --title "Qwen/Qwen3.5-9B Pareto Frontier Scorecard (50% MLP Stripping, n=40)"
        --out-md docs/qwen3.5_9b_scorecard.md
        --out-png reports/qwen3.5_9b_pareto_frontier.png
    )
    local candidates40=(
        "Parent Qwen/Qwen3.5-9B=$OUT_ROOT/eval_parent_qwen3.5_9b.json"
        "CogCore-6.5B p3 Direct-S2 Soup (ex-Qwen/Qwen3.5-9B)=$OUT_ROOT/eval_cogcore_6.5b_p3_direct_s2_soup.json"
        "CogCore-6.5B p3 Direct-S2 (ex-Qwen/Qwen3.5-9B)=$OUT_ROOT/eval_cogcore_6.5b_p3_direct_s2.json"
        "CogCore-6.5B p3 S1 (ex-Qwen/Qwen3.5-9B)=$OUT_ROOT/eval_cogcore_6.5b_p3_s1.json"
        "CogCore-6.5B p2 Direct-S2 (ex-Qwen/Qwen3.5-9B)=$OUT_ROOT/eval_cogcore_6.5b_p2_direct_s2.json"
        "CogCore-6.5B p1 Direct-S2 Soup (ex-Qwen/Qwen3.5-9B)=$OUT_ROOT/eval_cogcore_6.5b_direct_s2_soup.json"
    )
    for item in "${candidates40[@]}"; do
        local p="${item#*=}"
        if eval_complete_ok "$p"; then
            args40+=(--item "$item")
        fi
    done
    "$PYTHON" scripts/compile_qwen35_pareto_scorecard.py "${args40[@]}" 2>&1 | tee -a "$LOG_FILE"

    if eval_complete_ok "$OUT_ROOT/eval_parent_qwen3.5_9b_n100.json" && eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p3_flagship_n100.json"; then
        local args100=(
            --title "Qwen/Qwen3.5-9B vs CogCore-6.5B Flagship Scorecard (50% MLP Stripping, n=100)"
            --item "Parent Qwen/Qwen3.5-9B [n100]=$OUT_ROOT/eval_parent_qwen3.5_9b_n100.json"
            --item "CogCore-6.5B p3 Flagship (ex-Qwen/Qwen3.5-9B) [n100]=$OUT_ROOT/eval_cogcore_6.5b_p3_flagship_n100.json"
        )
        if eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p2_flagship_n100.json"; then
            args100+=(--item "CogCore-6.5B p2 Flagship (ex-Qwen/Qwen3.5-9B) [n100]=$OUT_ROOT/eval_cogcore_6.5b_p2_flagship_n100.json")
        fi
        args100+=(--out-md docs/qwen3.5_9b_flagship_n100_scorecard.md --out-png reports/qwen3.5_9b_flagship_n100_pareto.png)
        "$PYTHON" scripts/compile_qwen35_pareto_scorecard.py "${args100[@]}" 2>&1 | tee -a "$LOG_FILE"
    fi
}

check_inputs_exist
log_msg "=== Slot 7 Pipeline Start (stop_before=$STOP_BEFORE | dry_run=$DRY_RUN) ==="

# 1. Stage 1B: p3_mlp50_balanced stage_2_mlp40 (0.40:500)
if [ -f "$P3_PRUNE/stage_2_mlp40_healed/pruning_report.json" ] || [ -f "$P3_PRUNE/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Stage 1B (p3 stage_2_mlp40_healed already exists)"
else
    run_cmd "Stage 1B: p3_mlp50_balanced stage_2_mlp40" 50 \
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$TEACHER_DIR" \
        --orig-intermediate-size 12288 \
        --prune-method ratio_taylor_contrastive --non-uniform \
        --schedule 0.25:400,0.40:500,0.50:2500 \
        --cached-logits-dir "$DATA_S2/teacher_logits_k64" \
        --lora-rank 64 --lora-alpha 128 \
        --batch-size 1 --grad-accum 16 --learning-rate 1.5e-4 --kl-weight 0.85 --max-length 512 \
        --score-batch-size 2 --score-max-length 384 \
        --stop-after-one-stage --max-wall-minutes 90 --stop-before-local "$STOP_BEFORE" \
        --out-dir "$P3_PRUNE" || exit 0
fi

# 2. Stage 1C: p3_mlp50_balanced stage_3_mlp50 (0.50:2500, LoRA r=128, cleanup intermediates)
if [ -f "$P3_PRUNE/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Stage 1C (p3 healed_model already exists)"
else
    run_cmd "Stage 1C: p3_mlp50_balanced stage_3_mlp50" 210 \
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$TEACHER_DIR" \
        --orig-intermediate-size 12288 \
        --prune-method ratio_taylor_contrastive --non-uniform \
        --schedule 0.25:400,0.40:500,0.50:2500 \
        --cached-logits-dir "$DATA_S2/teacher_logits_k64" \
        --lora-rank 128 --lora-alpha 256 \
        --batch-size 1 --grad-accum 16 --learning-rate 1.5e-4 --kl-weight 0.85 --max-length 512 \
        --score-batch-size 2 --score-max-length 384 \
        --cleanup-ckpts --max-wall-minutes 260 --stop-before-local "$STOP_BEFORE" \
        --out-dir "$P3_PRUNE" || exit 0
fi

# 3. Stage 2: Clean Stage-1 n=40 eval
if eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p3_s1.json"; then
    log_msg "[SKIP-DONE] Stage 2 (eval_cogcore_6.5b_p3_s1.json complete)"
else
    run_cmd "Stage 2: Eval p3 Stage-1 n=40" 45 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct \
        --model-id "$P3_PRUNE/healed_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop \
        --kb-path "$KB_PATH" \
        --save-samples "$OUT_ROOT/samples_cogcore_6.5b_p3_s1.jsonl" \
        --out-json "$OUT_ROOT/eval_cogcore_6.5b_p3_s1.json" \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# 4. Stage 3A: Direct Stage-2A SFT + Cached-KL Anchor (preserve s2a_merged)
if [ -f "$P3_S2/s2a_merged/pruning_report.json" ] || [ -f "$P3_SOUP/final_model/pruning_report.json" ] || [ -f "$P3_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Stage 3A (s2a_merged or downstream model already exists)"
else
    run_cmd "Stage 3A: p3 Direct Stage-2A SFT" 100 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$P3_PRUNE/healed_model" \
        --out-dir "$P3_S2" \
        --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" \
        --extra-sft-repeat 2 \
        --cached-logits-dir "$DATA_S2/teacher_logits_k64" \
        --kl-anchor-weight 0.30 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 140 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# 5. Stage 3B: Balanced GRPO (2x vertical_qa paired 1:1 with 2x faitheval, keep s2a_merged!)
if [ -f "$P3_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Stage 3B (p3_mlp50_direct_s2/final_model already exists)"
else
    run_cmd "Stage 3B: p3 Direct Stage-2B Balanced GRPO" 75 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$P3_PRUNE/healed_model" \
        --out-dir "$P3_S2" \
        --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --max-wall-minutes 120 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# 6. Stage 4: Full n=40 eval of p3_mlp50_direct_s2/final_model
if eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p3_direct_s2.json"; then
    log_msg "[SKIP-DONE] Stage 4 (eval_cogcore_6.5b_p3_direct_s2.json complete)"
else
    run_cmd "Stage 4: Eval p3 Direct-S2 n=40" 45 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct \
        --model-id "$P3_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop \
        --kb-path "$KB_PATH" \
        --save-samples "$OUT_ROOT/samples_cogcore_6.5b_p3_direct_s2.jsonl" \
        --out-json "$OUT_ROOT/eval_cogcore_6.5b_p3_direct_s2.json" \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# 7. Stage 5: S2A+S2B Soup (0.35*s2a_merged + 0.65*final_model) + n=40 eval + cleanup s2a_merged + select winner
if eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p3_direct_s2_soup.json"; then
    log_msg "[SKIP-DONE] Stage 5 (eval_cogcore_6.5b_p3_direct_s2_soup.json complete)"
else
    if [ "$DRY_RUN" = "1" ] || [ -f "$P3_S2/s2a_merged/pruning_report.json" ]; then
        if [ ! -f "$P3_SOUP/final_model/pruning_report.json" ]; then
            run_cmd "Stage 5A: Merge p3 Direct-S2 Soup (0.35 S2A + 0.65 S2B)" 45 \
                "$PYTHON" scripts/merge_model_soup.py \
                --model-a "$P3_S2/s2a_merged" \
                --model-b "$P3_S2/final_model" \
                --weight-a 0.35 \
                --out-dir "$P3_SOUP/final_model" || exit 0
        fi
        run_cmd "Stage 5B: Eval p3 Direct-S2 Soup n=40" 45 \
            "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct \
            --model-id "$P3_SOUP/final_model" \
            --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop \
            --kb-path "$KB_PATH" \
            --save-samples "$OUT_ROOT/samples_cogcore_6.5b_p3_direct_s2_soup.jsonl" \
            --out-json "$OUT_ROOT/eval_cogcore_6.5b_p3_direct_s2_soup.json" \
            --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
        if [ "$DRY_RUN" = "0" ] && eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p3_direct_s2_soup.json" && [ -d "$P3_S2/s2a_merged" ]; then
            rm -rf "$P3_S2/s2a_merged"
            log_msg "[CLEANUP] Removed $P3_S2/s2a_merged after soup eval"
        fi
    else
        log_msg "[SKIP-MISSING] s2a_merged missing; skipping Stage 5 soup and defaulting winner to direct_s2/final_model"
    fi
fi

WINNING_P3_MODEL="$(select_p3_winner)"
log_msg "[WINNER] Selected winning p3 model: $WINNING_P3_MODEL"

# 8. Stage 6: High-confidence n=100 flagship eval of winning p3 model
if eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p3_flagship_n100.json"; then
    log_msg "[SKIP-DONE] Stage 6 (eval_cogcore_6.5b_p3_flagship_n100.json complete)"
else
    run_cmd "Stage 6: Eval winning p3 flagship n=100" 95 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct \
        --model-id "$WINNING_P3_MODEL" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop \
        --kb-path "$KB_PATH" \
        --save-samples "$OUT_ROOT/samples_cogcore_6.5b_p3_flagship_n100.jsonl" \
        --out-json "$OUT_ROOT/eval_cogcore_6.5b_p3_flagship_n100.json" \
        --max-wall-minutes 120 --stop-before-local "$STOP_BEFORE" || true
fi

# 9. Stage 7: --think-mode think diagnostic on winning p3 model + compile scorecards
if eval_complete_ok "$OUT_ROOT/eval_cogcore_6.5b_p3_think_d40.json"; then
    log_msg "[SKIP-DONE] Stage 7 (eval_cogcore_6.5b_p3_think_d40.json complete)"
else
    run_cmd "Stage 7: Eval winning p3 think-mode n=40" 45 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct \
        --model-id "$WINNING_P3_MODEL" \
        --think-mode think --pillars D --tasks gsm8k,math500,humaneval_plus,mbpp --max-per-task 40 \
        --kb-path "$KB_PATH" \
        --save-samples "$OUT_ROOT/samples_cogcore_6.5b_p3_think_d40.jsonl" \
        --out-json "$OUT_ROOT/eval_cogcore_6.5b_p3_think_d40.json" \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || true
fi

compile_scorecards
log_msg "=== Slot 7 Pipeline Finished (remaining_mins=$(minutes_until_stop "$STOP_BEFORE")) ==="
