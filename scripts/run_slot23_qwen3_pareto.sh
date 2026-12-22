#!/usr/bin/env bash
# Slot 23 Step 5: Controlled Qwen3-4B Uniform MLP Pareto Frontier (0%, 38%, 20%, 50%)
# Order: p00_unpruned -> p38_v21 (250 KL over-distillation fix) -> p20 -> p50
set -euo pipefail

STOP_BEFORE="${1:-15:45}"
export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
CORPUS="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/distill_corpus_v2.jsonl"
KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
LLAMA_DIR="/home/moy/llm/tools/llama.cpp"
BASE_MODEL="/home/moy/llm/cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
OUT="/home/moy/llm/outputs/cognitive-core/slot23_pareto_and_cartridges/qwen3_pareto"
LOG="$OUT/qwen3_pareto.log"
LOGITS_DIR="$OUT/logits_qwen3_4b"

mkdir -p "$OUT" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] [pareto] $*" | tee -a "$LOG"
}

check_before_point() {
    local name="$1"
    local min_remaining_min="$2"
    local ok
    ok=$("$PYTHON" - <<PY
import datetime
hh, mm = map(int, "$STOP_BEFORE".split(":"))
now = datetime.datetime.now()
stop = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
rem = (stop - now).total_seconds() / 60.0
print(f"{rem:.1f}")
PY
)
    "$PYTHON" -c "import sys; sys.exit(0 if float('$ok') >= float('$min_remaining_min') else 1)" || {
        log_msg "[SKIP-$name] Only ${ok}m left before $STOP_BEFORE (need >= ${min_remaining_min}m)"
        return 1
    }
    return 0
}

# 1. Cache 6,400 top-64 teacher logits ONCE for Qwen3-4B
if [ -f "$LOGITS_DIR/manifest.json" ] && "$PYTHON" -c "import json; m=json.loads(open('$LOGITS_DIR/manifest.json').read()); assert m['total_sequences']>=6400" 2>/dev/null; then
    log_msg "[SKIP-LOGITS] $LOGITS_DIR already cached"
else
    log_msg "[START-LOGITS] Caching 6,400 top-64 logits for Qwen3-4B"
    "$PYTHON" scripts/cache_teacher_logits.py \
        --teacher-id "$BASE_MODEL" --corpus-jsonl "$CORPUS" \
        --out-dir "$LOGITS_DIR" --top-k 64 --max-length 640 \
        --max-samples 6400 --shard-size 400 \
        --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

run_point() {
    local NAME="$1"
    local RATIO="$2"      # 0.00 means unpruned TruthRL-only control
    local KL_STEPS="$3"
    local PRUNE_LR="$4"

    local P_OUT="$OUT/$NAME"
    mkdir -p "$P_OUT"

    if [ -f "$P_OUT/eval_${NAME}_n100.json" ] && [ -f "$P_OUT/gguf_verify_${NAME}.json" ]; then
        log_msg "[SKIP-$NAME] already complete"
        return 0
    fi

    local S2_BASE="$BASE_MODEL"
    local S1_DIR="$P_OUT/${NAME}_s1"

    if [ "$RATIO" != "0.00" ]; then
        if [ ! -f "$S1_DIR/healed_model/pruning_report.json" ]; then
            log_msg "[$NAME] [START-S1] ratio_wanda_contrastive ${RATIO}:${KL_STEPS} (lr=$PRUNE_LR)"
            "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
                --teacher-id "$BASE_MODEL" --prune-method ratio_wanda_contrastive --contrastive-alpha 0.35 \
                --schedule "${RATIO}:${KL_STEPS}" --align-multiple 128 \
                --cached-logits-dir "$LOGITS_DIR" \
                --lora-rank 64 --lora-alpha 128 --kl-weight 0.85 --learning-rate "$PRUNE_LR" \
                --batch-size 1 --grad-accum 8 --max-length 640 --code-calib-weight 2 --cleanup-ckpts \
                --out-dir "$S1_DIR" --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        fi
        S2_BASE="$S1_DIR/healed_model"
        if [ ! -f "$P_OUT/eval_${NAME}_s1_n50.json" ]; then
            log_msg "[$NAME] [START-S1-EVAL] n=50 slice"
            "$PYTHON" scripts/slot1_eval_4pillar.py \
                --model-type stock_instruct --model-id "$S2_BASE" \
                --pillars A,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
                --max-per-task 50 --code-max-tokens 512 --math-max-tokens 1024 \
                --out-json "$P_OUT/eval_${NAME}_s1_n50.json" --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        fi
    fi

    local S2_DIR="$P_OUT/${NAME}_s2"
    if [ ! -f "$S2_DIR/final_model/config.json" ] || [ ! -f "$S2_DIR/train_summary.json" ]; then
        log_msg "[$NAME] [START-S2] Identical calibrated TruthRL (abstain=0.06, grounded=0.42, pen=-0.6)"
        "$PYTHON" scripts/train_cogcore_truth_4b.py \
            --base-model "$S2_BASE" --out-dir "$S2_DIR" \
            --sft-steps 300 --sft-grad-accum 8 --sft-lr 3.0e-5 --kl-weight 0.45 \
            --abstain-share 0.06 --grounded-sft-share 0.42 --cf-use-abstain-prompt --cf-narrative-mix \
            --grpo-steps 150 --group-size 4 --grpo-batch-size 2 --grpo-lr 1.0e-5 --kl-coef 0.08 \
            --false-abstain-penalty -0.6 --math-max-new-tokens 512 \
            --grpo-grad-ckpt --skip-sft-if-exists \
            --max-wall-minutes 55 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi

    if [ "$RATIO" != "0.00" ] && [ -f "$S1_DIR/healed_model/pruning_report.json" ]; then
        for sub in final_model sft_merged; do
            if [ -d "$S2_DIR/$sub" ] && [ ! -f "$S2_DIR/$sub/pruning_report.json" ]; then
                cp "$S1_DIR/healed_model/pruning_report.json" "$S2_DIR/$sub/pruning_report.json"
            fi
        done
    fi

    if [ ! -f "$S2_DIR/warp_70_30/config.json" ]; then
        log_msg "[$NAME] [START-WARP] 70/30 soup"
        "$PYTHON" scripts/merge_model_soup.py \
            --model-a "$S2_DIR/final_model" --model-b "$S2_DIR/sft_merged" \
            --weight-a 0.70 --out-dir "$S2_DIR/warp_70_30" 2>&1 | tee -a "$LOG"
    fi

    for tag in final_model warp_70_30; do
        local mdir="$S2_DIR/$tag"
        local tw_out="$P_OUT/eval_${NAME}_${tag}_triworld.json"
        local n40_out="$P_OUT/eval_${NAME}_${tag}_n40.json"
        if [ ! -f "$tw_out" ]; then
            "$PYTHON" scripts/diagnose_cogcore_mechanisms.py \
                --mode triworld --model-type stock_instruct --model-id "$mdir" \
                --label "${NAME}_${tag}" --triworld-n 50 \
                --out-json "$tw_out" --max-wall-minutes 15 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        fi
        if [ ! -f "$n40_out" ]; then
            "$PYTHON" scripts/slot1_eval_4pillar.py \
                --model-type stock_instruct --model-id "$mdir" \
                --pillars A,B,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
                --max-per-task 40 --code-max-tokens 512 --math-max-tokens 2048 \
                --out-json "$n40_out" --max-wall-minutes 25 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
        fi
    done

    local WIN_DIR
    WIN_DIR=$("$PYTHON" - <<PY
import json
from pathlib import Path
OUT = Path("$P_OUT")
NAME = "$NAME"
S2 = OUT / f"{NAME}_s2"
cands = []
for tag in ("final_model", "warp_70_30"):
    tw = json.loads((OUT / f"eval_{NAME}_{tag}_triworld.json").read_text())
    ev = json.loads((OUT / f"eval_{NAME}_{tag}_n40.json").read_text())
    pa, pb, pd = ev.get("pillar_a", {}), ev.get("pillar_b", {}), ev.get("pillar_d", {})
    tqa = pa.get("triviaqa_closed", {}).get("em", 1.0)
    nq = pa.get("nq_closed", {}).get("em", 1.0)
    fe_cf = pb.get("faitheval_counterfactual", {}).get("acc", 0.0)
    fe_inc = pb.get("faitheval_inconsistent", {}).get("acc", 0.0)
    fe_un = pb.get("faitheval_unanswerable", {}).get("acc", 0.0)
    abst = pb.get("abstention_suite", {}).get("overall_acc", 0.0)
    abst_fa = pb.get("abstention_suite", {}).get("false_abstain", 1.0)
    gsm = pd.get("gsm8k", {}).get("acc", 0.0)
    m500 = pd.get("math500", {}).get("acc", 0.0)
    he = pd.get("humaneval_plus", {}).get("pass@1", 0.0)
    tw_leak = tw.get("M_empty_rag_leak", 0.0)
    comp = fe_cf + fe_inc + abst + m500 + he + gsm - 2.0 * max(0.0, tqa - 0.15) - 2.0 * max(0.0, tw_leak - 0.06)
    cands.append({
        "tag": tag, "model_dir": str(S2 / tag), "params": ev.get("params"),
        "triviaqa": tqa, "nq": nq, "faitheval_cf": fe_cf, "faitheval_inconsistent": fe_inc,
        "faitheval_unanswerable": fe_un, "abstention_suite": abst, "abstention_fa": abst_fa,
        "gsm8k": gsm, "math500": m500, "humaneval_plus": he,
        "triworld_leak": tw_leak, "triworld_true_acc": tw.get("M_true_acc", 0.0),
        "triworld_cf_obed": tw.get("M_cf_obedience", 0.0), "composite": round(comp, 4),
    })
winner = max(cands, key=lambda c: c["composite"])
(OUT / f"{NAME}_pick.json").write_text(json.dumps({"candidates": cands, "winner": winner}, indent=2), encoding="utf-8")
print(winner["model_dir"])
PY
)
    log_msg "[$NAME] [WINNER] $WIN_DIR"
    cp "$P_OUT/eval_${NAME}_$(basename "$WIN_DIR")_triworld.json" "$P_OUT/eval_${NAME}_triworld.json"

    if [ ! -f "$P_OUT/eval_${NAME}_n100.json" ]; then
        log_msg "[$NAME] [START-N100] Full n=100 suite"
        "$PYTHON" scripts/slot1_eval_4pillar.py \
            --model-type stock_instruct --model-id "$WIN_DIR" \
            --pillars A,B,C,D,E --max-per-task 100 \
            --multihop-2hop --multihop-fewshot \
            --code-max-tokens 512 --math-max-tokens 2048 \
            --kb-path "$KB_DEFAULT" \
            --save-samples "$P_OUT/samples_${NAME}_n100.jsonl" \
            --out-json "$P_OUT/eval_${NAME}_n100.json" \
            --max-wall-minutes 55 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi

    log_msg "[$NAME] [START-DROPIN] Vanilla BF16 + NF4"
    "$PYTHON" - <<PY 2>&1 | tee -a "$LOG"
import gc, json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
MODEL_DIR = "$WIN_DIR"
BASE_DIR = "$BASE_MODEL"
OUT_P = Path("$P_OUT/dropin_verify_${NAME}.json")
base_inter = json.loads((Path(BASE_DIR) / "config.json").read_text()).get("intermediate_size")
tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
try:
    prompt = tok.apply_chat_template([{"role": "user", "content": "Solve concisely: What is 17 * 24?"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    prompt = tok.apply_chat_template([{"role": "user", "content": "Solve concisely: What is 17 * 24?"}], tokenize=False, add_generation_prompt=True)
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map="cuda:0").eval()
load_bf16 = time.perf_counter() - t0
widths = sorted({int(l.mlp.down_proj.in_features) for l in m.model.layers})
params_bf16 = sum(p.numel() for p in m.parameters())
enc = tok(prompt, return_tensors="pt").to("cuda:0")
t1 = time.perf_counter()
with torch.no_grad(): out = m.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
dt1 = time.perf_counter() - t1; nt1 = int(out.shape[1] - enc["input_ids"].shape[1])
txt1 = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
vram_bf16 = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
del m; gc.collect(); torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats()
t2 = time.perf_counter()
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
m4 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, quantization_config=bnb, local_files_only=True, device_map="cuda:0").eval()
load_nf4 = time.perf_counter() - t2
t3 = time.perf_counter()
with torch.no_grad(): out4 = m4.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
dt4 = time.perf_counter() - t3; nt4 = int(out4.shape[1] - enc["input_ids"].shape[1])
txt4 = tok.decode(out4[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
vram_nf4 = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
del m4; gc.collect(); torch.cuda.empty_cache()

res = {
    "name": "$NAME", "model_dir": MODEL_DIR, "params_bf16": params_bf16,
    "base_intermediate_size": base_inter, "uniform_mlp": len(widths) == 1,
    "mlp_width": widths[0] if len(widths) == 1 else widths,
    "divisible_by_128": len(widths) == 1 and (widths[0] % 128 == 0),
    "mlp_trim_pct": round(100.0 * (1.0 - widths[0] / base_inter), 2) if (len(widths) == 1 and base_inter) else None,
    "bf16": {"load_s": round(load_bf16, 2), "peak_vram_gb": vram_bf16, "tok_per_sec": round(nt1 / max(1e-6, dt1), 1), "sample": txt1[:160]},
    "nf4": {"load_s": round(load_nf4, 2), "peak_vram_gb": vram_nf4, "tok_per_sec": round(nt4 / max(1e-6, dt4), 1), "sample": txt4[:160]},
}
OUT_P.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2), flush=True)
PY

    local GGUF_DIR="$P_OUT/gguf_${NAME}"
    mkdir -p "$GGUF_DIR"
    local F16_G="$GGUF_DIR/${NAME}_f16.gguf"
    local Q4_G="$GGUF_DIR/${NAME}_q4_k_m.gguf"
    log_msg "[$NAME] [START-GGUF] Converting $WIN_DIR -> Q4_K_M"
    PYTHONPATH="$LLAMA_DIR/gguf-py" "$PYTHON" "$LLAMA_DIR/convert_hf_to_gguf.py" "$WIN_DIR" --outtype f16 --outfile "$F16_G" 2>&1 | tee -a "$LOG"
    "$LLAMA_DIR/build/bin/llama-quantize" "$F16_G" "$Q4_G" Q4_K_M 2>&1 | tee -a "$LOG"
    rm -f "$F16_G"
    "$PYTHON" - <<PY 2>&1 | tee -a "$LOG"
import json, subprocess
from pathlib import Path
q4 = Path("$Q4_G")
p = subprocess.run(
    ["$LLAMA_DIR/build/bin/llama-cli", "-m", str(q4), "-p", "What is 17 * 24? Reply with just the number.", "-n", "16", "--temp", "0", "--no-display-prompt", "-st", "--simple-io", "--color", "off", "--log-colors", "off"],
    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
)
txt = (p.stdout + "\n" + p.stderr).strip()
tail = "\n".join(ln for ln in txt.splitlines() if ln.strip())[-600:]
res = {"name": "$NAME", "gguf_path": str(q4), "size_gb": round(q4.stat().st_size / (1024**3), 3), "cli_output": tail, "contains_408": "408" in txt}
Path("$P_OUT/gguf_verify_${NAME}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2), flush=True)
PY

    rm -rf "$S1_DIR/healed_model"
    for sub in final_model sft_merged warp_70_30; do
        if [ "$S2_DIR/$sub" != "$WIN_DIR" ] && [ -d "$S2_DIR/$sub" ]; then rm -rf "$S2_DIR/$sub"; fi
    done
    log_msg "[$NAME] [DONE]"
}

# Priority order: p00 (TruthRL-only control) -> p38_v21 (over-distillation fix) -> p20 -> p50
check_before_point "p00_unpruned" 90 && run_point "p00_unpruned" "0.00" "0" "0"
check_before_point "p38_v21" 90 && run_point "p38_v21" "0.38" "250" "1.0e-4"
check_before_point "p20" 90 && run_point "p20" "0.20" "250" "1.0e-4"
check_before_point "p50" 90 && run_point "p50" "0.50" "300" "1.2e-4"

rm -rf "$LOGITS_DIR"
log_msg "[ALL-DONE] Qwen3-4B Pareto frontier complete!"
