# Cognitive Core Benchmarks & Release Errata (2026-12-30)

This dated erratum documents verified audit findings against public commit `6ff07d8` and the exact remediations applied locally. Historical files are preserved as frozen **v1 diagnostic fixtures** so prior logs remain auditable.

## 1. Question-Only & Heading-Only Shortcuts in v1 Precedence Fixtures

Post hoc diagnostic checks revealed that both released v1 precedence files expose binary action (`answer` vs. `conflict`) and winning-source labels without reading the substantive document text:

- **`implicit_authority_ood_n80.json` (frozen as v1 diagnostic):**
  - Embedded `[OOD-E..]`, `[OOD-H..]`, and `[OOD-T..]` IDs allow a question-only rule to recover `80/80` labels (`100%`).
  - Even after removing bracketed IDs, four first-source heading strings separate conflicts from authority pairs (`80/80` binary).
- **`policy_precedence_n200.json` (`50` explicit rows, frozen as v1 diagnostic):**
  - The phrase `"currently governing"` in the question separates all `25` supersession rows from `25` equal-conflict rows (`50/50`), odd/even `DOC` numbers pick `E1` vs. `E2` (`50/50`), and `"Bulletin"` in the first heading separates conflicts (`50/50`).

**Action taken:** These files must **not** be used to claim zero-shortcut precedence generalization. They are superseded by the counterbalanced quartet generator [`policy_quartet_v2.py`](policy_quartet_v2.py) (`dev n=100`, `probe-fit n=150`, `test n=300` families = `2,200` prompts), where every individual question and shard view has exact `50/50` action balance and all five automated shortcut adversaries are verified `<= 55%` balanced accuracy.

## 2. Strict Scorer Fixes in `eval_v1_2_benchmark.py`

The original `_score_policy` (preserved read-only as `_score_policy_legacy`) had three verified loopholes:

1. **Substring false pass:** Raw `in` matching allowed deliberately stale `"24 hours"` to pass gold `"4 hours"` (`super_07`, `super_17`) with `ok=1, stale=0`. Replaced with token/numeric-boundary regex (`_hit_strict`).
2. **Mixed `gold or stale` loophole:** Marking `stale = stale_hit and not ok` suppressed stale flags on `75/75` rows containing `"gold or stale"`. `_score_policy` now tracks `stale` independently and marks mixed answers containing stale values as `ok=0, stale=1`.
3. **Bare `CONFLICT:` loophole:** Any response starting with `"CONFLICT:"` passed all `25/25` conflict rows without identifying either conflicting value. `_score_policy` now separates `conflict_detected` from `conflict_substantive` and rejects bare `"CONFLICT:"` (`ok=0, conflict_bare=1`).

## 3. Exact Parameter Counts (`v1.2-3.5B` & `v2.0-3.5B`)

Verified directly from HuggingFace `model.safetensors.index.json` metadata:

| Model | MLP Width (`d_ff`) | Total Parameters | Delta vs. `Qwen3-4B` (`4,022,468,096`) |
| :--- | :---: | :---: | :---: |
| `CogCore-1.0-3.5B-Qwen3` / `CogCore-1.1-3.5B-Qwen3` | `7,680` (`-21.1%` MLP) | `3,456,237,056` (`3.46B`) | `-14.08%` |
| `CogCore-1.2-3.5B-Qwen3` / `CogCore-2.0-3.5B-Qwen3` | `8,192` (`-15.8%` MLP) | **`3,597,794,816` (`3.60B`)** | **`-10.56%`** (`0.791 GiB` BF16 saved) |

Prior README, model-card, and PDF text accidentally carried `v1.1`'s `3.46B` (`-13.5%`) label onto `v1.2` and `v2.0`. Repository IDs are preserved for link compatibility; parameter labels are corrected to `3.60B` (`-10.56%` total, `-15.8%` MLP width).

## 4. Comparison Control Labeling & Statistical Framing

- The `v1.1` README headline `+14.1 pp` `S_swap` and `+48.9 pp` `U_conflict` gains on `7.9B` compare against **dense SFT** (`v1.1` Table 4). Against **equal-budget dense paired-control training** (`v1.2` Table 6), those exact deltas are `+5.79 pp` (`p=2.72e-4`) and `-3.12 pp` (`p=0.0139`).
- A non-significant difference on `ConFiQA-300` (`+1.0 pp`, `95% CI [-2.0, +4.0]`, `p=0.678`) indicates no statistically significant difference in this sample, **not** proven equivalence / zero regression without a pre-registered non-inferiority margin.
- `v2.0` API results (`90.0%` equal conflict, `97.5%` versioned policy) and experimental results (`100%/100%`) must be reported separately with explicit denominators.
