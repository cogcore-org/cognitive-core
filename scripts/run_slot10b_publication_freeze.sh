#!/usr/bin/env bash
# Self-chaining, resumable, time-guarded Slot 10B Publication-Freeze Runner (ZERO BypassSandbox / network calls).
# Stage 1: Finish CogCore-1.86B (ex-SmolLM3-3B) GRPO + TriWorld + n=40 + 4-bit NF4 (~1.3h)
# Stage 2: Upgrade all paper headline tables to n=100 + p5_direct_s2 complete 4-bit NF4 parity (~4.9h)
# Stage 3: Close Open-Book ARC/MMLU Dense-Hybrid retrieval loop + Zero-Reload KB swap bench (~1.0h)
# Stage 4: Cross-family NF4 VRAM/throughput bench + CogCore-1.86B S1 full n=40 + p5_soup10 check (~1.4h)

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
SMOLLM_SNAP="/home/moy/llm/cache/huggingface/hub/models--HuggingFaceTB--SmolLM3-3B/snapshots/a07cc9a04f16550a088caea529712d1d335b0ac1"
P3_SOUP="/home/moy/llm/outputs/cognitive-core/slot2_qwen3.5_9b/p3_mlp50_direct_s2_soup/final_model"
OUT_S9="/home/moy/llm/outputs/cognitive-core/slot9_p5"
OUT_S10="/home/moy/llm/outputs/cognitive-core/slot10_smollm3"
OUT_REL="/home/moy/llm/outputs/cognitive-core/slot10b_release"
P5_S1="$OUT_S9/p5_pruned/healed_model"
P5_S2="$OUT_S9/p5_direct_s2/final_model"
C18_S1="$OUT_S10/cogcore_1.86b_s1/healed_model"
C18_S2="$OUT_S10/cogcore_1.86b_s2"
U3B_S2="$OUT_S10/unpruned_smollm3_s2/final_model"
KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
KB_HYBRID="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/general_knowledge_memory.db"
DATA_S2="/home/moy/llm/datasets/cognitive-core/slot2_qwen3.5_9b"
LOG_FILE="$OUT_REL/slot10b_pipeline.log"

mkdir -p "$OUT_REL" "$MPLCONFIGDIR"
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

for req in "$M9B/config.json" "$SMOLLM_SNAP/config.json" "$P3_SOUP/pruning_report.json" "$P5_S1/pruning_report.json" "$P5_S2/pruning_report.json" "$C18_S1/pruning_report.json" "$U3B_S2/pruning_report.json" "$KB_DEFAULT" "$KB_HYBRID" "$DATA_S2/code_exec_train_rlvr.jsonl"; do
    if [ ! -e "$req" ]; then
        log_msg "ERROR: Missing required input $req"
        exit 1
    fi
done

log_msg "=== Slot 10B Publication-Freeze Pipeline Start (stop_before=$STOP_BEFORE | dry_run=$DRY_RUN) ==="

# ==============================================================================
# STAGE 1: COMPLETE CROSS-FAMILY SmolLM3-3B 2x2 CAUSAL MATRIX (~1.3h)
# ==============================================================================
if [ -f "$C18_S2/final_model/pruning_report.json" ]; then
    log_msg "[SKIP-DONE] Stage 1.1: CogCore-1.86B Stage-2B GRPO already complete"
else
    run_cmd "Stage 1.1: CogCore-1.86B Stage-2B Balanced GRPO (120 steps)" 35 \
        "$PYTHON" scripts/slot3_direct_stage2_align.py \
        --healed-dir "$C18_S1" \
        --out-dir "$C18_S2" --stage grpo_only \
        --extra-code-rlvr-jsonl "$DATA_S2/code_exec_train_rlvr.jsonl" \
        --grpo-domain-schedule "math,code,ifeval,faitheval,vertical_qa,search_qa,math,code,ifeval,faitheval,vertical_qa,tool_call" \
        --lora-rank 64 --lora-alpha 128 \
        --grpo-steps 120 --prompts-per-step 4 --group-size 4 --grpo-lr 1.5e-5 --kl-coef 0.15 --grpo-max-new-tokens 640 \
        --cleanup-ckpts --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if [ "$DRY_RUN" = "0" ] && [ -f "$C18_S2/final_model/pruning_report.json" ] && [ -d "$C18_S2/s2a_merged" ]; then
    log_msg "[CLEANUP] Removing $C18_S2/s2a_merged after GRPO completion"
    rm -rf "$C18_S2/s2a_merged"
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_triworld.json"; then
    log_msg "[SKIP-DONE] Stage 1.2: CogCore-1.86B S2 TriWorld (n=50)"
else
    run_cmd "Stage 1.2: CogCore-1.86B S2 TriWorld (n=50)" 5 \
        "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
        --mode triworld --model-type stock_instruct --model-id "$C18_S2/final_model" --label "cogcore_1.86b_s2" \
        --triworld-n 50 --out-json "$OUT_S10/eval_cogcore_1.86b_s2_triworld.json" \
        --max-wall-minutes 10 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_n40.json"; then
    log_msg "[SKIP-DONE] Stage 1.3: CogCore-1.86B S2 Pillars A-E n=40"
else
    run_cmd "Stage 1.3: CogCore-1.86B S2 Pillars A-E n=40 (512/2048)" 22 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$C18_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_cogcore_1.86b_s2_n40.jsonl" \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s2_n40.json" \
        --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Stage 1.4: CogCore-1.86B S2 4-bit NF4 (n=40)"
else
    run_cmd "Stage 1.4: CogCore-1.86B S2 in 4-bit NF4 (n=40 Pillars B,D,E)" 15 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$C18_S2/final_model" --load-in-4bit \
        --pillars B,D,E --tasks gsm8k,math500,humaneval_plus,bfcl_tool_call,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s2_nf4_n40.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# STAGE 2: FULL n=100 HEADLINE TABLES + p5_direct_s2 COMPLETE NF4 PARITY (~4.9h)
# ==============================================================================
if eval_complete_ok "$OUT_S9/eval_p5_direct_s2_n100.json"; then
    log_msg "[SKIP-DONE] Stage 2.1: p5_direct_s2 Pillars A-E n=100"
else
    run_cmd "Stage 2.1: Eval p5_direct_s2 Pillars A-E n=100 (512/2048)" 80 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P5_S2" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S9/samples_p5_direct_s2_n100.jsonl" \
        --out-json "$OUT_S9/eval_p5_direct_s2_n100.json" \
        --max-wall-minutes 120 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S9/eval_p5_direct_s2_nf4_n40.json"; then
    log_msg "[SKIP-DONE] Stage 2.2: p5_direct_s2 4-bit NF4 complete check (n=40)"
else
    run_cmd "Stage 2.2: Eval p5_direct_s2 in 4-bit NF4 (n=40 complete)" 32 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$P5_S2" --load-in-4bit \
        --pillars B,D,E --tasks gsm8k,math500,humaneval_plus,mbpp,bfcl_tool_call,ifeval \
        --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT_S9/eval_p5_direct_s2_nf4_n40.json" \
        --max-wall-minutes 55 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s2_n100.json"; then
    log_msg "[SKIP-DONE] Stage 2.3: CogCore-1.86B S2 Pillars A-E n=100"
else
    run_cmd "Stage 2.3: Eval CogCore-1.86B S2 Pillars A-E n=100 (512/2048)" 55 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$C18_S2/final_model" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_cogcore_1.86b_s2_n100.jsonl" \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s2_n100.json" \
        --max-wall-minutes 95 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_unpruned_smollm3_s2_n100.json"; then
    log_msg "[SKIP-DONE] Stage 2.4: Unpruned SmolLM3-3B S2 Pillars A-E n=100"
else
    run_cmd "Stage 2.4: Eval Unpruned SmolLM3-3B S2 Pillars A-E n=100 (512/2048)" 55 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$U3B_S2" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_unpruned_smollm3_s2_n100.jsonl" \
        --out-json "$OUT_S10/eval_unpruned_smollm3_s2_n100.json" \
        --max-wall-minutes 95 --stop-before-local "$STOP_BEFORE" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_smollm3_base_n100.json"; then
    log_msg "[SKIP-DONE] Stage 2.5: Base SmolLM3-3B Pillars A-E n=100"
else
    run_cmd "Stage 2.5: Eval Base SmolLM3-3B Pillars A-E n=100 (512/2048)" 55 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$SMOLLM_SNAP" \
        --pillars A,B,C,D,E --max-per-task 100 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_smollm3_base_n100.jsonl" \
        --out-json "$OUT_S10/eval_smollm3_base_n100.json" \
        --max-wall-minutes 95 --stop-before-local "$STOP_BEFORE" || exit 0
fi

# ==============================================================================
# STAGE 3: HYBRID OPEN-BOOK ARC/MMLU RETRIEVAL (n=100) + ZERO-RELOAD SWAP BENCH (~1.0h)
# ==============================================================================
run_openbook_hybrid() {
    local name="$1"
    local model_dir="$2"
    local out_json="$OUT_REL/openbook_hybrid_${name}_n100.json"
    if eval_complete_ok "$out_json"; then
        log_msg "[SKIP-DONE] Stage 3.1 ($name): Hybrid OpenBook n=100"
        return 0
    fi
    run_cmd "Stage 3.1 ($name): Hybrid Dense+BM25 OpenBook ARC/MMLU n=100" 10 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$model_dir" \
        --pillars D --tasks arc_challenge_openbook,mmlu_redux_openbook \
        --max-per-task 100 --kb-path "$KB_HYBRID" \
        --out-json "$out_json" \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE"
}

run_openbook_hybrid "parent9b" "$M9B" || exit 0
run_openbook_hybrid "p3_soup" "$P3_SOUP" || exit 0
run_openbook_hybrid "p5_direct_s2" "$P5_S2" || exit 0
run_openbook_hybrid "unpruned_smollm3_s2" "$U3B_S2" || exit 0
run_openbook_hybrid "cogcore_1.86b_s2" "$C18_S2/final_model" || exit 0

if eval_complete_ok "$OUT_REL/swap_bench_cogcore_6.5b_p5_nf4.json"; then
    log_msg "[SKIP-DONE] Stage 3.2a: Swap Bench CogCore-6.5B p5 NF4"
else
    run_cmd "Stage 3.2a: Zero-Reload Swap Bench CogCore-6.5B p5 NF4" 6 \
        "$PYTHON" scripts/slot10b_release_benchmarks.py \
        --mode swap_bench --model-id "$P5_S2" --label "CogCore-6.5B_p5_nf4" --load-in-4bit \
        --queries-per-domain 10 --max-new-tokens 64 \
        --out-json "$OUT_REL/swap_bench_cogcore_6.5b_p5_nf4.json" || exit 0
fi

if eval_complete_ok "$OUT_REL/swap_bench_cogcore_1.86b_s2_nf4.json"; then
    log_msg "[SKIP-DONE] Stage 3.2b: Swap Bench CogCore-1.86B S2 NF4"
else
    run_cmd "Stage 3.2b: Zero-Reload Swap Bench CogCore-1.86B S2 NF4" 5 \
        "$PYTHON" scripts/slot10b_release_benchmarks.py \
        --mode swap_bench --model-id "$C18_S2/final_model" --label "CogCore-1.86B_S2_nf4" --load-in-4bit \
        --queries-per-domain 10 --max-new-tokens 64 \
        --out-json "$OUT_REL/swap_bench_cogcore_1.86b_s2_nf4.json" || exit 0
fi

# ==============================================================================
# STAGE 4: COMPLETE REMAINING PAPER TABLES & ABLATIONS (~1.4h)
# ==============================================================================
if eval_complete_ok "$OUT_REL/cross_family_nf4_bench.json"; then
    log_msg "[SKIP-DONE] Stage 4.1: Cross-Family BF16 vs NF4 VRAM/Speed Bench"
else
    run_cmd "Stage 4.1: Cross-Family BF16 vs NF4 VRAM/Speed Bench" 12 \
        "$PYTHON" scripts/slot10b_release_benchmarks.py \
        --mode cross_family_nf4 \
        --out-json "$OUT_REL/cross_family_nf4_bench.json" || exit 0
fi

if eval_complete_ok "$OUT_S10/eval_cogcore_1.86b_s1_n40.json"; then
    log_msg "[SKIP-DONE] Stage 4.2: CogCore-1.86B S1 Pillars A-E n=40 complete"
else
    run_cmd "Stage 4.2: Complete CogCore-1.86B S1 Pillars A-E n=40 (BFCL+Needle)" 25 \
        "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$C18_S1" \
        --pillars A,B,C,D,E --max-per-task 40 --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT_S10/samples_cogcore_1.86b_s1_n40.jsonl" \
        --out-json "$OUT_S10/eval_cogcore_1.86b_s1_n40.json" \
        --max-wall-minutes 55 --stop-before-local "$STOP_BEFORE" || exit 0
fi

P5_SOUP10="$OUT_S9/p5_soup10/final_model"
if eval_complete_ok "$OUT_REL/eval_p5_soup10_triworld.json" && eval_complete_ok "$OUT_REL/eval_p5_soup10_bcd_n40.json"; then
    log_msg "[SKIP-DONE] Stage 4.3: p5 0.10 S1 + 0.90 Direct-S2 blend check"
else
    if [ ! -f "$P5_SOUP10/pruning_report.json" ]; then
        run_cmd "Stage 4.3a: Merge 0.10 p5 S1 + 0.90 p5 Direct-S2" 5 \
            "$PYTHON" scripts/merge_model_soup.py \
            --model-a "$P5_S1" --model-b "$P5_S2" --weight-a 0.10 --out-dir "$P5_SOUP10" || exit 0
    fi
    if ! eval_complete_ok "$OUT_REL/eval_p5_soup10_triworld.json"; then
        run_cmd "Stage 4.3b: Eval p5_soup10 TriWorld (n=50)" 6 \
            "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
            --mode triworld --model-type stock_instruct --model-id "$P5_SOUP10" --label "p5_soup10" \
            --triworld-n 50 --out-json "$OUT_REL/eval_p5_soup10_triworld.json" \
            --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" || exit 0
    fi
    if ! eval_complete_ok "$OUT_REL/eval_p5_soup10_bcd_n40.json"; then
        run_cmd "Stage 4.3c: Eval p5_soup10 B+Legal+D n=40" 25 \
            "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$P5_SOUP10" \
            --pillars B,C,D --tasks legal_qa,gsm8k,math500,humaneval_plus,mbpp \
            --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
            --out-json "$OUT_REL/eval_p5_soup10_bcd_n40.json" \
            --max-wall-minutes 40 --stop-before-local "$STOP_BEFORE" || exit 0
    fi
    if [ "$DRY_RUN" = "0" ] && [ -f "$OUT_REL/eval_p5_soup10_bcd_n40.json" ] && [ -f "$OUT_REL/eval_p5_soup10_triworld.json" ]; then
        "$PYTHON" - "$OUT_REL" "$OUT_S9" "$OUT_S9/p5_soup10" << 'PYEOF'
import json, shutil, sys
from pathlib import Path

rel, s9, soup10_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
d_n40 = json.loads((rel / "eval_p5_soup10_bcd_n40.json").read_text())
d_tw = json.loads((rel / "eval_p5_soup10_triworld.json").read_text())
leg = d_n40.get("pillar_c", {}).get("legal_qa", {}).get("yes_no_acc", 0.0)
he = d_n40.get("pillar_d", {}).get("humaneval_plus", {}).get("pass@1", 0.0)
abs_acc = d_n40.get("pillar_b", {}).get("abstention_suite", {}).get("overall_acc", 0.0)
emp_ab = d_tw.get("M_empty_rag_abstain", 0.0)
keep = (leg >= 0.70 and he >= 0.625) or (he >= 0.65 and abs_acc >= 0.825 and emp_ab >= 0.70)
print(f"[p5_soup10 verdict] legal={leg:.3f} he={he:.3f} abs={abs_acc:.3f} emp_ab={emp_ab:.3f} -> keep={keep}")
if not keep and soup10_root.exists():
    for sf in soup10_root.rglob("*.safetensors"):
        sf.unlink()
    print(f"[CLEANUP] Removed {soup10_root} *.safetensors (keeping JSONs) because p5_direct_s2 remains preferred.")
PYEOF
    fi
fi

log_msg "=== Slot 10B Publication-Freeze Pipeline Complete (remaining_mins=$(minutes_until_stop "$STOP_BEFORE")) ==="
