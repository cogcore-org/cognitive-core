#!/usr/bin/env bash
# Reusable Slot 22 runner: Cache logits -> Minitron ablation -> Deep KL -> Calibrated TruthRL (--cf-narrative-mix)
# -> WARP 70/30 -> Tri-World + n=40 pick -> Full n=100 -> Vanilla BF16/NF4 Drop-In -> Optional llama.cpp GGUF Q4_K_M
set -euo pipefail

NAME="$1"
BASE_MODEL="$2"
PRUNE_RATIO="$3"
DO_GGUF="${4:-0}"
STOP_BEFORE="${5:-19:45}"

export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
CORPUS="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/distill_corpus_v2.jsonl"
KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
LLAMA_DIR="/home/moy/llm/tools/llama.cpp"
OUT="/home/moy/llm/outputs/cognitive-core/slot22_cogcore_v2_family"
LOG="$OUT/${NAME}.log"

mkdir -p "$OUT" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] [$NAME] $*" | tee -a "$LOG"
}

LOGITS_DIR="$OUT/logits_${NAME}"
# 1. Cache 6,400 top-64 teacher logits
if [ -f "$LOGITS_DIR/manifest.json" ] && "$PYTHON" -c "import json; m=json.loads(open('$LOGITS_DIR/manifest.json').read()); assert m['total_sequences']>=6400" 2>/dev/null; then
    log_msg "[SKIP-LOGITS] $LOGITS_DIR already cached"
else
    log_msg "[START-LOGITS] Caching 6,400 top-64 logits for $BASE_MODEL"
    "$PYTHON" scripts/cache_teacher_logits.py \
        --teacher-id "$BASE_MODEL" --corpus-jsonl "$CORPUS" \
        --out-dir "$LOGITS_DIR" --top-k 64 --max-length 640 \
        --max-samples 6400 --shard-size 400 \
        --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

# 2. Controlled Minitron Ablation (wanda_reason vs ratio_wanda_contrastive at 150 KL steps)
ABL_W="$OUT/${NAME}_abl_wanda_reason"
ABL_C="$OUT/${NAME}_abl_contrastive"
S1_DIR="$OUT/${NAME}_s1"

run_ablation() {
    local tag="$1"
    local method="$2"
    local dir="$3"
    local ev_json="$OUT/eval_${NAME}_ablation_${tag}_n50.json"
    if [ -f "$ev_json" ] && "$PYTHON" -c "import json; d=json.loads(open('$ev_json').read()); assert 'pillar_d' in d" 2>/dev/null; then
        log_msg "[SKIP-ABL-$tag] already evaluated"
        return
    fi
    if [ ! -f "$dir/healed_model/pruning_report.json" ]; then
        log_msg "[START-ABL-$tag] method=$method ratio=$PRUNE_RATIO:150"
        "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
            --teacher-id "$BASE_MODEL" --prune-method "$method" --contrastive-alpha 0.35 \
            --schedule "${PRUNE_RATIO}:150" --align-multiple 128 \
            --cached-logits-dir "$LOGITS_DIR" \
            --lora-rank 64 --lora-alpha 128 --kl-weight 0.85 --learning-rate 1.5e-4 \
            --batch-size 1 --grad-accum 8 --max-length 640 --code-calib-weight 2 --cleanup-ckpts \
            --out-dir "$dir" --max-wall-minutes 45 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi
    log_msg "[START-ABL-EVAL-$tag] n=50 slice"
    "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$dir/healed_model" \
        --pillars A,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
        --max-per-task 50 --code-max-tokens 512 --math-max-tokens 1024 \
        --out-json "$ev_json" --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    if [ -f "$dir/healed_model/pruning_report.json" ]; then
        cp "$dir/healed_model/pruning_report.json" "$OUT/report_${NAME}_ablation_${tag}.json"
    fi
}

run_ablation "wanda_reason" "wanda_reason" "$ABL_W"
rm -rf "$ABL_W/healed_model"
run_ablation "contrastive" "ratio_wanda_contrastive" "$ABL_C"

# 3. Deep Reasoning-Only KL Recovery (+650 steps = 800 total)
if [ -f "$S1_DIR/healed_model/pruning_report.json" ]; then
    log_msg "[SKIP-S1] $S1_DIR/healed_model exists"
else
    log_msg "[START-S1] Deep KL recovery (+650 steps = 800 total)"
    "$PYTHON" scripts/slot1_pareto_iterative_prune.py \
        --teacher-id "$BASE_MODEL" --init-from-dir "$ABL_C/healed_model" \
        --heal-only-steps 650 --cached-logits-dir "$LOGITS_DIR" \
        --lora-rank 64 --lora-alpha 128 --kl-weight 0.85 --learning-rate 1.2e-4 \
        --batch-size 1 --grad-accum 8 --max-length 640 --cleanup-ckpts \
        --out-dir "$S1_DIR" --max-wall-minutes 60 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi
rm -rf "$ABL_C/healed_model"

if [ -f "$OUT/eval_${NAME}_s1_n50.json" ] && "$PYTHON" -c "import json; d=json.loads(open('$OUT/eval_${NAME}_s1_n50.json').read()); assert 'pillar_d' in d" 2>/dev/null; then
    log_msg "[SKIP-S1-EVAL] already done"
else
    log_msg "[START-S1-EVAL] n=50 recovery & firewall check"
    "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$S1_DIR/healed_model" \
        --pillars A,D --tasks triviaqa_closed,nq_closed,gsm8k,math500,humaneval_plus \
        --max-per-task 50 --code-max-tokens 512 --math-max-tokens 2048 \
        --out-json "$OUT/eval_${NAME}_s1_n50.json" \
        --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

# 4. Calibrated Stage 3 TruthRL (--cf-narrative-mix) + WARP 70/30
S2_DIR="$OUT/${NAME}_s2"
if [ -f "$S2_DIR/final_model/config.json" ] && [ -f "$S2_DIR/train_summary.json" ]; then
    log_msg "[SKIP-S2] $S2_DIR/final_model exists"
else
    log_msg "[START-S2] Calibrated TruthRL (--cf-narrative-mix, abstain=0.06, grounded=0.42, pen=-0.6)"
    "$PYTHON" scripts/train_cogcore_truth_4b.py \
        --base-model "$S1_DIR/healed_model" --out-dir "$S2_DIR" \
        --sft-steps 300 --sft-grad-accum 8 --sft-lr 3.0e-5 --kl-weight 0.45 \
        --abstain-share 0.06 --grounded-sft-share 0.42 --cf-use-abstain-prompt --cf-narrative-mix \
        --grpo-steps 150 --group-size 4 --grpo-batch-size 2 --grpo-lr 1.0e-5 --kl-coef 0.08 \
        --false-abstain-penalty -0.6 --math-max-new-tokens 512 \
        --grpo-grad-ckpt --skip-sft-if-exists \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

for sub in final_model sft_merged; do
    if [ -f "$S1_DIR/healed_model/pruning_report.json" ] && [ -d "$S2_DIR/$sub" ] && [ ! -f "$S2_DIR/$sub/pruning_report.json" ]; then
        cp "$S1_DIR/healed_model/pruning_report.json" "$S2_DIR/$sub/pruning_report.json"
    fi
done

if [ ! -f "$S2_DIR/warp_70_30/config.json" ]; then
    log_msg "[START-WARP] Merging final_model (0.70) + sft_merged (0.30)"
    "$PYTHON" scripts/merge_model_soup.py \
        --model-a "$S2_DIR/final_model" --model-b "$S2_DIR/sft_merged" \
        --weight-a 0.70 --out-dir "$S2_DIR/warp_70_30" 2>&1 | tee -a "$LOG"
fi

for tag in final_model warp_70_30; do
    mdir="$S2_DIR/$tag"
    tw_out="$OUT/eval_${NAME}_${tag}_triworld.json"
    n40_out="$OUT/eval_${NAME}_${tag}_n40.json"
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
            --out-json "$n40_out" --max-wall-minutes 35 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
    fi
done

# 5. Pick winner
WIN_DIR=$("$PYTHON" - <<PY
import json
from pathlib import Path

OUT = Path("$OUT")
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
log_msg "[WINNER] $WIN_DIR"
cp "$OUT/eval_${NAME}_$(basename "$WIN_DIR")_triworld.json" "$OUT/eval_${NAME}_triworld.json"

# 6. Full n=100 4-Pillar + Systems + Vanilla BF16/NF4 Drop-In Check
if [ ! -f "$OUT/eval_${NAME}_n100.json" ]; then
    log_msg "[START-N100] Full n=100 suite on $WIN_DIR"
    "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$WIN_DIR" \
        --pillars A,B,C,D,E --max-per-task 100 \
        --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 \
        --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT/samples_${NAME}_n100.jsonl" \
        --out-json "$OUT/eval_${NAME}_n100.json" \
        --max-wall-minutes 75 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

log_msg "[START-DROPIN] Vanilla AutoModelForCausalLM BF16 + standard BitsAndBytes NF4 check"
"$PYTHON" - <<PY 2>&1 | tee -a "$LOG"
import gc, json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_DIR = "$WIN_DIR"
BASE_DIR = "$BASE_MODEL"
OUT_P = Path("$OUT/dropin_verify_${NAME}.json")

base_cfg = json.loads((Path(BASE_DIR) / "config.json").read_text())
base_inter = base_cfg.get("intermediate_size") or base_cfg.get("text_config", {}).get("intermediate_size")
tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
msgs = [{"role": "user", "content": "Solve concisely: What is 17 * 24?"}]
try:
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map="cuda:0").eval()
load_bf16 = time.perf_counter() - t0
inner = getattr(m, "model", m)
if hasattr(inner, "language_model"):
    inner = inner.language_model
widths = sorted({int(l.mlp.down_proj.in_features) for l in inner.layers})
params_bf16 = sum(p.numel() for p in m.parameters())
enc = tok(prompt, return_tensors="pt").to("cuda:0")
t1 = time.perf_counter()
with torch.no_grad():
    out = m.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
dt1 = time.perf_counter() - t1
nt1 = int(out.shape[1] - enc["input_ids"].shape[1])
txt1 = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
vram_bf16 = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
del m; gc.collect(); torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats()
t2 = time.perf_counter()
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
m4 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, quantization_config=bnb, local_files_only=True, device_map="cuda:0").eval()
load_nf4 = time.perf_counter() - t2
t3 = time.perf_counter()
with torch.no_grad():
    out4 = m4.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
dt4 = time.perf_counter() - t3
nt4 = int(out4.shape[1] - enc["input_ids"].shape[1])
txt4 = tok.decode(out4[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
vram_nf4 = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
del m4; gc.collect(); torch.cuda.empty_cache()

res = {
    "name": "$NAME", "model_dir": MODEL_DIR, "params_bf16": params_bf16,
    "base_intermediate_size": base_inter,
    "uniform_mlp": len(widths) == 1,
    "mlp_width": widths[0] if len(widths) == 1 else widths,
    "divisible_by_128": len(widths) == 1 and (widths[0] % 128 == 0),
    "mlp_trim_pct": round(100.0 * (1.0 - widths[0] / base_inter), 2) if (len(widths) == 1 and base_inter) else None,
    "bf16": {"load_s": round(load_bf16, 2), "peak_vram_gb": vram_bf16, "tok_per_sec": round(nt1 / max(1e-6, dt1), 1), "sample": txt1[:160]},
    "nf4": {"load_s": round(load_nf4, 2), "peak_vram_gb": vram_nf4, "tok_per_sec": round(nt4 / max(1e-6, dt4), 1), "sample": txt4[:160]},
}
OUT_P.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2), flush=True)
PY

# 7. Native llama.cpp GGUF Q4_K_M Proof (for pure GQA models: Qwen3 & Llama-3.2)
if [ "$DO_GGUF" = "1" ]; then
    GGUF_DIR="$OUT/gguf_${NAME}"
    mkdir -p "$GGUF_DIR"
    F16_G="$GGUF_DIR/${NAME}_f16.gguf"
    Q4_G="$GGUF_DIR/${NAME}_q4_k_m.gguf"
    log_msg "[START-GGUF] Converting $WIN_DIR -> F16 -> Q4_K_M via llama.cpp"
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
res = {
    "name": "$NAME",
    "gguf_path": str(q4),
    "size_gb": round(q4.stat().st_size / (1024**3), 3),
    "cli_output": tail,
    "contains_408": "408" in txt,
}
Path("$OUT/gguf_verify_${NAME}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2), flush=True)
PY
fi

# 8. Clean up temporary logit shards & intermediate checkpoints (keep winner, GGUF, JSONs)
rm -rf "$LOGITS_DIR" "$S1_DIR/healed_model"
for sub in final_model sft_merged warp_70_30; do
    if [ "$S2_DIR/$sub" != "$WIN_DIR" ] && [ -d "$S2_DIR/$sub" ]; then
        rm -rf "$S2_DIR/$sub"
    fi
done
log_msg "[DONE] $NAME complete!"
