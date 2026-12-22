#!/usr/bin/env bash
# Self-chaining, resumable, time-guarded Slot 8 Diagnosis, Probe & Ablation Runner (ZERO BypassSandbox / network calls).

set -euo pipefail

STOP_BEFORE="15:45"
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
M9B="/home/moy/llm/models/cognitive-core/qwen3.5_9b_text"
M4B="/home/moy/llm/models/cognitive-core/qwen3.5_4b_text"
KB_PATH="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
DATA_S2="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b"
OUT_S1_4B="/home/moy/llm/outputs/cognitive-core/slot1_qwen3.5_4b"
OUT_S2_9B="/home/moy/llm/outputs/cognitive-core/slot2_qwen3.5_9b"
DIAG_ROOT="/home/moy/llm/outputs/cognitive-core/slot8_diagnosis"
LOG_FILE="$DIAG_ROOT/slot8_pipeline.log"

P3_S1="$OUT_S2_9B/p3_mlp50_balanced/healed_model"
P3_S2="$OUT_S2_9B/p3_mlp50_direct_s2/final_model"
P3_SOUP="$OUT_S2_9B/p3_mlp50_direct_s2_soup/final_model"
P4_S1="$OUT_S2_9B/p4_mlp60/healed_model"
V3_4B_PRUNED="$OUT_S1_4B/p1_mlp50_v3/healed_model"
V3_4B_CKPT="$OUT_S1_4B/p1_mlp50_v3_cogcore/final_cogcore.safetensors"

U4B_S2="$DIAG_ROOT/unpruned_4b_s2"
U4B_SOUP="$DIAG_ROOT/unpruned_4b_s2_soup/final_model"

mkdir -p "$DIAG_ROOT" "$MPLCONFIGDIR"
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

file_exists_ok() {
    [ -f "$1" ]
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

select_u4b_winner() {
    if [ "$DRY_RUN" = "1" ]; then
        echo "$U4B_S2/final_model"
        return 0
    fi
    "$PYTHON" - "$DIAG_ROOT" "$U4B_S2/final_model" "$U4B_SOUP" << 'PYEOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
m_s2, m_soup = sys.argv[2], sys.argv[3]
keys = [
    ("pillar_b", "faitheval_counterfactual", "acc"),
    ("pillar_b", "abstention_suite", "overall_acc"),
    ("pillar_c", "medical_pubmedqa", "acc"),
    ("pillar_c", "legal_qa", "yes_no_acc"),
    ("pillar_d", "ifeval", "inst_strict_acc"),
    ("pillar_d", "gsm8k", "acc"),
    ("pillar_d", "math500", "acc"),
    ("pillar_d", "humaneval_plus", "pass@1"),
    ("pillar_d", "mbpp", "pass@1"),
]
def score(p: Path):
    if not p.exists(): return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("stop_reason") is not None: return None
    vals = []
    for sec, t, k in keys:
        v = ((d.get(sec) or {}).get(t) or {}).get(k)
        if v is not None: vals.append(float(v))
    return sum(vals) / len(vals) if vals else None
s2 = score(root / "m2_unpruned_4b_s2_n40.json")
sp = score(root / "m2_unpruned_4b_soup_n40.json")
winner = m_soup if (sp is not None and (s2 is None or sp >= s2) and Path(m_soup, "pruning_report.json").exists()) else m_s2
print(f"[SelectU4B] s2={s2} vs soup={sp} -> {winner}", file=sys.stderr)
print(winner)
PYEOF
}

for req in "$M9B/config.json" "$M4B/config.json" "$P3_S1/config.json" "$P3_S2/config.json" "$P3_SOUP/config.json" "$P4_S1/config.json" "$KB_PATH"; do
    if [ ! -e "$req" ]; then
        log_msg "ERROR: Missing required input $req"
        exit 1
    fi
done

log_msg "=== Slot 8 Diagnosis Pipeline Start (stop_before=$STOP_BEFORE | dry_run=$DRY_RUN) ==="

# ==============================================================================
# MODULE 5A (CPU/Header Fast Pass): Layer & Vocab Anatomy (~10s)
# ==============================================================================
if file_exists_ok "$DIAG_ROOT/m5_layer_anatomy.json"; then
    log_msg "[SKIP-DONE] Module 5A: layer_anatomy"
else
    run_cmd "Module 5A: layer & vocab SVD anatomy" 2 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode layer_anatomy --out-json "$DIAG_ROOT/m5_layer_anatomy.json" || exit 0
fi

# ==============================================================================
# MODULE 1: Bug-Free Re-Baseline & Full Pillar B Sample Logging
# ==============================================================================
if eval_complete_ok "$DIAG_ROOT/m1_parent9b_b_d_n100.json"; then
    log_msg "[SKIP-DONE] Module 1.1: parent9b B+code/math n=100"
else
    run_cmd "M1.1: Parent 9B Pillar B + uncapped code/math n=100" 40 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$M9B" \
        --pillars B,D --tasks math500,humaneval_plus,mbpp --max-per-task 100 \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_PATH" \
        --save-samples "$DIAG_ROOT/samples_m1_parent9b_b_d_n100.jsonl" \
        --out-json "$DIAG_ROOT/m1_parent9b_b_d_n100.json" \
        --max-wall-minutes 55 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m1_p3_soup_b_d_n100.json"; then
    log_msg "[SKIP-DONE] Module 1.2: p3 Soup B+code/math n=100"
else
    run_cmd "M1.2: p3 Soup Pillar B + uncapped code/math n=100" 35 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_SOUP" \
        --pillars B,D --tasks math500,humaneval_plus,mbpp --max-per-task 100 \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_PATH" \
        --save-samples "$DIAG_ROOT/samples_m1_p3_soup_b_d_n100.jsonl" \
        --out-json "$DIAG_ROOT/m1_p3_soup_b_d_n100.json" \
        --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m1_p3_s2_b100.json"; then
    log_msg "[SKIP-DONE] Module 1.3a: p3 Direct-S2 Pillar B n=100 w/ samples"
else
    run_cmd "M1.3a: p3 Direct-S2 Pillar B n=100 w/ samples" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_S2" \
        --pillars B --max-per-task 100 --kb-path "$KB_PATH" \
        --save-samples "$DIAG_ROOT/samples_m1_p3_s2_b100.jsonl" \
        --out-json "$DIAG_ROOT/m1_p3_s2_b100.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m1_p3_s2_uncapped_d40.json"; then
    log_msg "[SKIP-DONE] Module 1.3b: p3 Direct-S2 uncapped code/math n=40"
else
    run_cmd "M1.3b: p3 Direct-S2 uncapped code/math n=40" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_S2" \
        --pillars D --tasks math500,humaneval_plus,mbpp --max-per-task 40 \
        --code-max-tokens 512 --math-max-tokens 2048 \
        --save-samples "$DIAG_ROOT/samples_m1_p3_s2_uncapped_d40.jsonl" \
        --out-json "$DIAG_ROOT/m1_p3_s2_uncapped_d40.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m1_p3_s1_uncapped_d40.json"; then
    log_msg "[SKIP-DONE] Module 1.4: p3 S1 uncapped code/math n=40"
else
    run_cmd "M1.4: p3 S1 uncapped code/math n=40" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_S1" \
        --pillars D --tasks math500,humaneval_plus,mbpp --max-per-task 40 \
        --code-max-tokens 512 --math-max-tokens 2048 \
        --save-samples "$DIAG_ROOT/samples_m1_p3_s1_uncapped_d40.jsonl" \
        --out-json "$DIAG_ROOT/m1_p3_s1_uncapped_d40.json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m1_p4_mlp60_de_n40.json"; then
    log_msg "[SKIP-DONE] Module 1.5: p4_mlp60 Pillar D+E n=40"
else
    run_cmd "M1.5: Complete p4_mlp60 (6.05B) Pillar D+E n=40" 30 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P4_S1" \
        --pillars D,E --max-per-task 40 \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_PATH" \
        --save-samples "$DIAG_ROOT/samples_m1_p4_mlp60_d_n40.jsonl" \
        --out-json "$DIAG_ROOT/m1_p4_mlp60_de_n40.json" \
        --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m1_parent9b_think3072_math40.json"; then
    log_msg "[SKIP-DONE] Module 1.6a: Parent 9B think=3072 math500 n=40"
else
    run_cmd "M1.6a: Parent 9B think (3072 tok) math500 n=40" 35 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$M9B" \
        --think-mode think --think-max-tokens 3072 --pillars D --tasks math500 --max-per-task 40 \
        --save-samples "$DIAG_ROOT/samples_m1_parent9b_think3072_math40.jsonl" \
        --out-json "$DIAG_ROOT/m1_parent9b_think3072_math40.json" \
        --max-wall-minutes 50 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m1_p3_soup_think3072_math40.json"; then
    log_msg "[SKIP-DONE] Module 1.6b: p3 Soup think=3072 math500 n=40"
else
    run_cmd "M1.6b: p3 Soup think (3072 tok) math500 n=40" 25 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_SOUP" \
        --think-mode think --think-max-tokens 3072 --pillars D --tasks math500 --max-per-task 40 \
        --save-samples "$DIAG_ROOT/samples_m1_p3_soup_think3072_math40.jsonl" \
        --out-json "$DIAG_ROOT/m1_p3_soup_think3072_math40.json" \
        --max-wall-minutes 40 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# MODULE 2: Decisive 2x2 Causal Control — Unpruned Qwen3.5-4B + Stage-2 RLVR
# ==============================================================================
if eval_complete_ok "$DIAG_ROOT/m2_parent4b_n40.json"; then
    log_msg "[SKIP-DONE] Module 2.1: Unpruned Qwen3.5-4B n=40 baseline"
else
    run_cmd "M2.1: Unpruned Qwen3.5-4B A-E n=40 baseline" 30 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$M4B" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_PATH" \
        --save-samples "$DIAG_ROOT/samples_m2_parent4b_n40.jsonl" \
        --out-json "$DIAG_ROOT/m2_parent4b_n40.json" \
        --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$U4B_S2/s2a_merged/pruning_report.json" ] || [ -f "$U4B_S2/final_model/pruning_report.json" ] || [ -f "$U4B_SOUP/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Module 2.2a: unpruned_4b_s2 SFT already complete"
else
    run_cmd "M2.2a: Train Unpruned 4B Stage-2A SFT (750 steps)" 60 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$M4B" \
        --out-dir "$U4B_S2" \
        --stage sft_only \
        --sft-jsonl "$DATA_S2/stage2_v2_sft.jsonl" \
        --extra-sft-jsonl "$DATA_S2/teacher_rft_qwen35_9b.jsonl" \
        --extra-sft-repeat 2 \
        --kl-anchor-weight 0.0 \
        --lora-rank 128 --lora-alpha 256 \
        --sft-steps 750 --sft-lr 6e-5 --sft-grad-accum 16 --max-seq-len 1024 \
        --max-wall-minutes 85 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ -f "$U4B_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Module 2.2b: unpruned_4b_s2 GRPO already complete"
else
    run_cmd "M2.2b: Train Unpruned 4B Stage-2B Balanced GRPO (120 steps)" 55 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$M4B" \
        --out-dir "$U4B_S2" \
        --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --max-wall-minutes 85 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m2_unpruned_4b_s2_n40.json"; then
    log_msg "[SKIP-DONE] Module 2.3a: eval unpruned_4b_s2 n=40"
else
    run_cmd "M2.3a: Eval Unpruned 4B Direct-S2 n=40" 25 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U4B_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_PATH" \
        --save-samples "$DIAG_ROOT/samples_m2_unpruned_4b_s2_n40.jsonl" \
        --out-json "$DIAG_ROOT/m2_unpruned_4b_s2_n40.json" \
        --max-wall-minutes 40 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m2_unpruned_4b_soup_n40.json"; then
    log_msg "[SKIP-DONE] Module 2.3b: unpruned_4b_s2_soup eval n=40"
else
    if [ "$DRY_RUN" = "1" ] || [ -f "$U4B_S2/s2a_merged/pruning_report.json" ]; then
        if [ ! -f "$U4B_SOUP/pruning_report.json" ]; then
            run_cmd "M2.3b-merge: Soup 0.35 S2A + 0.65 S2B (4B)" 5 \
                "$PYTHON" scripts/merge_model_soup.py \
                --model-a "$U4B_S2/s2a_merged" --model-b "$U4B_S2/final_model" \
                --weight-a 0.35 --out-dir "$U4B_SOUP" || exit 0
        fi
        run_cmd "M2.3b: Eval Unpruned 4B Soup n=40" 25 \
            "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$U4B_SOUP" \
            --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop \
            --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_PATH" \
            --save-samples "$DIAG_ROOT/samples_m2_unpruned_4b_soup_n40.jsonl" \
            --out-json "$DIAG_ROOT/m2_unpruned_4b_soup_n40.json" \
            --max-wall-minutes 40 --stop-before-local "$STOP_BEFORE" || exit 0
        if [ "$DRY_RUN" = "0" ] && eval_complete_ok "$DIAG_ROOT/m2_unpruned_4b_soup_n40.json" && [ -d "$U4B_S2/s2a_merged" ]; then
            rm -rf "$U4B_S2/s2a_merged"
            log_msg "[CLEANUP] Removed $U4B_S2/s2a_merged after soup eval"
        fi
    fi
fi

U4B_WINNER="$(select_u4b_winner)"
if eval_complete_ok "$DIAG_ROOT/m2_unpruned_4b_winner_n100.json"; then
    log_msg "[SKIP-DONE] Module 2.4: unpruned 4B winner n=100"
else
    run_cmd "M2.4: Eval Unpruned 4B RLVR Winner ($U4B_WINNER) n=100" 50 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U4B_WINNER" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_PATH" \
        --save-samples "$DIAG_ROOT/samples_m2_unpruned_4b_winner_n100.jsonl" \
        --out-json "$DIAG_ROOT/m2_unpruned_4b_winner_n100.json" \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# Tri-World 4-condition causal reliance probes (n=50)
declare -a TRIWORLD_SPECS=(
    "parent_4b|stock_instruct|$M4B"
    "unpruned_4b_s2|stock_instruct|$U4B_S2/final_model"
    "unpruned_4b_soup|stock_instruct|$U4B_SOUP"
    "parent_9b|stock_instruct|$M9B"
    "p3_s1|stock_instruct|$P3_S1"
    "p3_s2|stock_instruct|$P3_S2"
    "p3_soup|stock_instruct|$P3_SOUP"
    "p4_mlp60_s1|stock_instruct|$P4_S1"
)
for spec in "${TRIWORLD_SPECS[@]}"; do
    IFS='|' read -r tlabel ttype tpath <<< "$spec"
    tjson="$DIAG_ROOT/m2_triworld_${tlabel}.json"
    if eval_complete_ok "$tjson"; then
        log_msg "[SKIP-DONE] TriWorld $tlabel"
    elif [ "$DRY_RUN" = "1" ] || [ -e "$tpath" ]; then
        run_cmd "M2.5 TriWorld: $tlabel" 6 \
            "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
            --mode triworld --model-type "$ttype" --model-id "$tpath" --label "$tlabel" \
            --triworld-n 50 --out-json "$tjson" --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || exit 0
    fi
done

if eval_complete_ok "$DIAG_ROOT/m2_triworld_cogcore_3.1b_v3.json"; then
    log_msg "[SKIP-DONE] TriWorld cogcore_3.1b_v3"
else
    run_cmd "M2.5 TriWorld: cogcore_3.1b_v3" 6 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type cogcore --pruned-dir "$V3_4B_PRUNED" --checkpoint "$V3_4B_CKPT" \
        --layer-split auto --label cogcore_3.1b_v3 --triworld-n 50 \
        --out-json "$DIAG_ROOT/m2_triworld_cogcore_3.1b_v3.json" --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# MODULE 3: Stage-2 Regression & Refusal Autopsy
# ==============================================================================
if eval_complete_ok "$DIAG_ROOT/m3_p3_soup_fin_no_abstain_n100.json"; then
    log_msg "[SKIP-DONE] M3.1a FinanceBench --no-finance-abstain p3_soup"
else
    run_cmd "M3.1a: FinanceBench --no-finance-abstain p3 Soup n=100" 8 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_SOUP" \
        --pillars C --tasks finance_bench --max-per-task 100 --no-finance-abstain \
        --save-samples "$DIAG_ROOT/samples_m3_p3_soup_fin_no_abstain.jsonl" \
        --out-json "$DIAG_ROOT/m3_p3_soup_fin_no_abstain_n100.json" \
        --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$DIAG_ROOT/m3_p3_s2_fin_no_abstain_n100.json"; then
    log_msg "[SKIP-DONE] M3.1b FinanceBench --no-finance-abstain p3_s2"
else
    run_cmd "M3.1b: FinanceBench --no-finance-abstain p3 Direct-S2 n=100" 8 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P3_S2" \
        --pillars C --tasks finance_bench --max-per-task 100 --no-finance-abstain \
        --save-samples "$DIAG_ROOT/samples_m3_p3_s2_fin_no_abstain.jsonl" \
        --out-json "$DIAG_ROOT/m3_p3_s2_fin_no_abstain_n100.json" \
        --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# S1 <-> Direct-S2 linear weight interpolation sweep at weight_a in {0.25, 0.50, 0.75}
for wa in 0.25 0.50 0.75; do
    wa_tag="wa_${wa//./}"
    out_j="$DIAG_ROOT/m3_interp_${wa_tag}_n40.json"
    tmp_m="$DIAG_ROOT/_tmp_interp_${wa_tag}"
    if eval_complete_ok "$out_j"; then
        log_msg "[SKIP-DONE] M3.2 S1<->S2 interp $wa"
        continue
    fi
    run_cmd "M3.2-merge: S1 ($wa) + S2" 4 \
        "$PYTHON" scripts/merge_model_soup.py \
        --model-a "$P3_S1" --model-b "$P3_S2" --weight-a "$wa" --out-dir "$tmp_m" || exit 0
    run_cmd "M3.2-eval: S1<->S2 ($wa) n=40" 20 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$tmp_m" \
        --pillars B,C,D --tasks finance_bench,legal_qa,gsm8k,math500,humaneval_plus,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --save-samples "$DIAG_ROOT/samples_m3_interp_${wa_tag}_n40.jsonl" \
        --out-json "$out_j" \
        --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" || exit 0
    if [ "$DRY_RUN" = "0" ] && [ -d "$tmp_m" ]; then
        rm -rf "$tmp_m"
        log_msg "[CLEANUP] Removed temporary $tmp_m"
    fi
done

# ==============================================================================
# MODULE 4: Open-Book & Distraction Forensics (Distractor vs Oracle)
# ==============================================================================
declare -a OB_MODELS=(
    "parent_9b|$M9B"
    "p3_s1|$P3_S1"
    "p3_soup|$P3_SOUP"
    "unpruned_4b_s2|$U4B_S2/final_model"
)
for spec in "${OB_MODELS[@]}"; do
    IFS='|' read -r olabel opath <<< "$spec"
    for cmode in distractor oracle; do
        ojson="$DIAG_ROOT/m4_${olabel}_${cmode}.json"
        if eval_complete_ok "$ojson"; then
            log_msg "[SKIP-DONE] M4 $olabel $cmode"
        elif [ "$DRY_RUN" = "1" ] || [ -e "$opath" ]; then
            run_cmd "M4 OpenBook ($olabel / $cmode)" 12 \
                "$PYTHON" scripts/slot1_eval_4pillar.py \
                --model-type stock_instruct --model-id "$opath" \
                --pillars A,D --tasks 2wiki,musique,arc_challenge_openbook,mmlu_redux_openbook \
                --max-per-task 40 --mcq-context-mode "$cmode" --kb-path "$KB_PATH" \
                --save-samples "$DIAG_ROOT/samples_m4_${olabel}_${cmode}.jsonl" \
                --out-json "$ojson" \
                --max-wall-minutes 20 --stop-before-local "$STOP_BEFORE" || exit 0
        fi
    done
done

# ==============================================================================
# MODULE 5B/C/D: Mechanistic Neuron Overlap, 32-Layer Drop Scan & Quant Bench
# ==============================================================================
if file_exists_ok "$DIAG_ROOT/m5_neuron_overlap.json"; then
    log_msg "[SKIP-DONE] M5B: neuron_overlap"
else
    run_cmd "M5B: Code vs Math vs Facts vs Grounding Taylor neuron overlap" 18 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode neuron_overlap --model-id "$M9B" --samples-per-domain 32 \
        --out-json "$DIAG_ROOT/m5_neuron_overlap.json" \
        --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if file_exists_ok "$DIAG_ROOT/m5_layer_drop_p3.json"; then
    log_msg "[SKIP-DONE] M5C: layer_drop_p3"
else
    run_cmd "M5C: 32-Layer identity-bypass scan on p3_mlp50" 22 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode layer_drop --model-id "$P3_S1" --samples-per-domain 16 \
        --out-json "$DIAG_ROOT/m5_layer_drop_p3.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if file_exists_ok "$DIAG_ROOT/m5_quant_bench.json"; then
    log_msg "[SKIP-DONE] M5D: quant_bench"
else
    run_cmd "M5D: BF16 vs 4-bit NF4 VRAM & speed benchmark" 18 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode quant_bench --out-json "$DIAG_ROOT/m5_quant_bench.json" \
        --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" || exit 0
fi

log_msg "=== Slot 8 Diagnosis Pipeline Complete (remaining_mins=$(minutes_until_stop "$STOP_BEFORE")) ==="
