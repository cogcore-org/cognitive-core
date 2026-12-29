# Cognitive Core `v1.2` Open Reproducibility Benchmarks

Clean, self-contained Apache-2.0 evaluation suites and a one-command runner for reproducing key **`Cognitive Core v1.2`** faithfulness, precedence, and `<1 ms` linear-probe claims.

## Included Suites

| File | Size (`n`) | License | Purpose |
| :--- | :---: | :---: | :--- |
| [`policy_precedence_n200.json`](policy_precedence_n200.json) | `200` | Apache-2.0 | Versioned enterprise policies: amended rules, explicit supersession (`E1`/`E2` balanced), equal-authority conflicts, missing clauses, and derived deadlines. |
| [`implicit_authority_ood_n80.json`](implicit_authority_ood_n80.json) | `80` | Apache-2.0 | **Zero-lexical-cue** OOD authority suite (`20` implicit temporal date/version pairs, `20` implicit hierarchy/jurisdiction pairs, `40` matched contemporaneous conflicts; `0` explicit supersession verbs). |
| [`eval_v1_2_benchmark.py`](eval_v1_2_benchmark.py) | CLI | Apache-2.0 | One-command evaluator for policy precedence, linear probe OOD scoring, and SHA-256 verification of the frozen 4-state swap benchmark (`fb82956fe4f4`). |

## Quickstart Commands

Install evaluation dependencies:

```bash
pip install -e ".[kv]"
```

### 1. Evaluate Versioned Policy Precedence (`n=200`)

```bash
python benchmarks/eval_v1_2_benchmark.py \
  --task policy_precedence \
  --model cogcore/CogCore-1.2-7.9B-Qwen3.5 \
  --dtype bf16 \
  --out-json results_policy_7.9b.json
```

### 2. Evaluate `<1 ms` Precedence Probe on Zero-Cue Implicit Authority (`n=80`)

Download `probes/precedence_probe.npz` from the matching HuggingFace model repo, then run:

```bash
hf download cogcore/CogCore-1.2-3.5B-Qwen3 probes/precedence_probe.npz --local-dir ./probes_3.5b

python benchmarks/eval_v1_2_benchmark.py \
  --task implicit_authority \
  --model cogcore/CogCore-1.2-3.5B-Qwen3 \
  --probe-npz ./probes_3.5b/probes/precedence_probe.npz \
  --dtype bf16
```

### 3. Verify Frozen 4-State Swap Benchmark Integrity

```bash
python benchmarks/eval_v1_2_benchmark.py \
  --task swap_verify \
  --swap-json /path/to/confirmatory_swap_n1000.json
```

## Reference Results (`v1.2.0`)

| Model | `policy_precedence_n200` (Single-Pass) | Explicit Probe `pol50` (`AUROC` / Calibrated Acc) | Zero-Cue Implicit Probe `n=80` (`AUROC`) |
| :--- | :---: | :---: | :---: |
| **`CogCore-1.2-7.9B-Qwen3.5`** | `80.5%` | `1.000` / **`100.0%`** (`tau=0.0019`) | **`0.802`** *(implicit-trained: `0.979`)* |
| **`CogCore-1.2-3.5B-Qwen3`** | `80.5%` | `1.000` / **`100.0%`** (`tau=0.2812`) | **`0.886`** *(implicit-trained: `1.000`)* |

> **Honest note:** Explicit-trained precedence probes generalize above `0.80` AUROC without explicit supersession verbs, though probability scales shift between explicit and implicit phrasings. Always calibrate operating thresholds on a held-out dev split matching your deployment document style.
