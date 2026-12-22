#!/usr/bin/env bash
# Slot 21 Step 6: Full n=100 4-Pillar + Systems, Tri-World, Vanilla HF BF16/NF4 Drop-In & NF4 Parity Eval
set -euo pipefail

STOP_BEFORE="${1:-15:45}"

export HF_HOME="/home/moy/llm/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="/tmp/mpl"

REPO_DIR="/home/moy/workspaces/projects/cognitive-core"
PYTHON="/home/moy/llm/envs/train/bin/python"
OUT="/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2"
FINAL_V2="$OUT/cogcore_v2_u35_s2/warp_70_30"
KB_DEFAULT="/home/moy/llm/datasets/cognitive-core/slot1_4pillar/wiki_leads_full.db"
LOG="$OUT/step6.log"

mkdir -p "$OUT" "$MPLCONFIGDIR"
cd "$REPO_DIR"

log_msg() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "$LOG"
}

# 1. Copy Tri-World n=50 JSON for flagship checkpoint
cp "$OUT/eval_u35_warp_70_30_triworld.json" "$OUT/eval_cogcore_v2_triworld.json"

# 2. Full 4-Pillar + Systems Benchmark (n=100, Pillars A,B,C,D,E)
if [ -f "$OUT/eval_cogcore_v2_n100.json" ] && "$PYTHON" -c "import json; d=json.loads(open('$OUT/eval_cogcore_v2_n100.json').read()); assert 'pillar_e_systems' in d" 2>/dev/null; then
    log_msg "[SKIP-N100] already done"
else
    log_msg "[START-N100] Full 4-Pillar + Systems (n=100) on $FINAL_V2"
    "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$FINAL_V2" \
        --pillars A,B,C,D,E --max-per-task 100 \
        --multihop-2hop --multihop-fewshot \
        --code-max-tokens 512 --math-max-tokens 2048 \
        --kb-path "$KB_DEFAULT" \
        --save-samples "$OUT/samples_cogcore_v2_n100.jsonl" \
        --out-json "$OUT/eval_cogcore_v2_n100.json" \
        --max-wall-minutes 85 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi

# 3. Vanilla HF Drop-In Verification (ZERO cogcore imports! BF16 & standard BitsAndBytes NF4)
log_msg "[START-DROPIN] Verifying vanilla AutoModelForCausalLM BF16 & 4-bit NF4 load/gen"
"$PYTHON" - <<'PY' 2>&1 | tee -a "$LOG"
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_DIR = "/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2/cogcore_v2_u35_s2/warp_70_30"
PARENT_PARAMS = 8952180736
OUT = Path("/home/moy/llm/outputs/cognitive-core/slot21_cogcore_v2/dropin_verify.json")

tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
prompt = tok.apply_chat_template(
    [{"role": "user", "content": "Solve concisely: What is 17 * 24?"}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

# Check A: Pure vanilla BF16 load (NO cogcore imports)
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
m_bf16 = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map="cuda:0"
).eval()
load_bf16_s = time.perf_counter() - t0
widths = sorted({int(l.mlp.down_proj.in_features) for l in m_bf16.model.layers})
params_bf16 = sum(p.numel() for p in m_bf16.parameters())
enc = tok(prompt, return_tensors="pt").to("cuda:0")
t1 = time.perf_counter()
with torch.no_grad():
    out = m_bf16.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
dt1 = time.perf_counter() - t1
nt1 = int(out.shape[1] - enc["input_ids"].shape[1])
txt1 = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
vram_bf16 = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
del m_bf16
gc.collect()
torch.cuda.empty_cache()

# Check B: Pure vanilla standard BitsAndBytesConfig 4-bit NF4 load (NO cogcore custom quantizer!)
torch.cuda.reset_peak_memory_stats()
t2 = time.perf_counter()
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
m_nf4 = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, quantization_config=bnb_cfg, local_files_only=True, device_map="cuda:0"
).eval()
load_nf4_s = time.perf_counter() - t2
t3 = time.perf_counter()
with torch.no_grad():
    out4 = m_nf4.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
dt4 = time.perf_counter() - t3
nt4 = int(out4.shape[1] - enc["input_ids"].shape[1])
txt4 = tok.decode(out4[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
vram_nf4 = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
del m_nf4
gc.collect()
torch.cuda.empty_cache()

res = {
    "model_dir": MODEL_DIR,
    "params_bf16": params_bf16,
    "parent_params": PARENT_PARAMS,
    "param_reduction_pct": round(100.0 * (1.0 - params_bf16 / PARENT_PARAMS), 2),
    "uniform_mlp": len(widths) == 1,
    "mlp_width": widths[0] if len(widths) == 1 else widths,
    "divisible_by_128": len(widths) == 1 and (widths[0] % 128 == 0),
    "bf16": {
        "load_s": round(load_bf16_s, 2),
        "peak_vram_gb": vram_bf16,
        "gen_tokens": nt1,
        "tok_per_sec": round(nt1 / max(1e-6, dt1), 1),
        "sample_output": txt1[:200],
    },
    "nf4": {
        "load_s": round(load_nf4_s, 2),
        "peak_vram_gb": vram_nf4,
        "gen_tokens": nt4,
        "tok_per_sec": round(nt4 / max(1e-6, dt4), 1),
        "sample_output": txt4[:200],
    },
}
OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2), flush=True)
PY

# 4. Standard 4-bit NF4 Parity Check (n=40 on Pillars A,B,D)
if [ -f "$OUT/eval_cogcore_v2_nf4_n40.json" ] && "$PYTHON" -c "import json; d=json.loads(open('$OUT/eval_cogcore_v2_nf4_n40.json').read()); assert 'pillar_b' in d and 'pillar_d' in d" 2>/dev/null; then
    log_msg "[SKIP-NF4-N40] already done"
else
    log_msg "[START-NF4-N40] Standard 4-bit NF4 n=40 parity eval"
    "$PYTHON" scripts/slot1_eval_4pillar.py \
        --model-type stock_instruct --model-id "$FINAL_V2" \
        --load-in-4bit --pillars A,B,D --tasks triviaqa_closed,nq_closed,gsm8k,math500 \
        --max-per-task 40 --math-max-tokens 2048 \
        --out-json "$OUT/eval_cogcore_v2_nf4_n40.json" \
        --max-wall-minutes 30 --stop-before-local "$STOP_BEFORE" 2>&1 | tee -a "$LOG"
fi
