# Cognitive Core Scripts

Public tooling for model preparation, release verification, evaluation, and visual asset generation.

| Script | Purpose |
| :--- | :--- |
| [`publish_hf_release.py`](publish_hf_release.py) | Offline validator (`--dry-run`) and HuggingFace Hub uploader (`v1.2`, `v1.1`, `v1.0`) for weights, GGUFs, model cards, and linear probes |
| [`cache_teacher_logits.py`](cache_teacher_logits.py) | Precompute top-$k$ teacher logit shards for KL-distillation healing |
| [`extract_qwen35_text.py`](extract_qwen35_text.py) | Extract the text decoder checkpoint from multimodal `Qwen3.5` weights |
| [`merge_model_soup.py`](merge_model_soup.py) | Linear interpolation helper for combining two fine-tuned checkpoints |
| [`scrub_train_eval_leakage.py`](scrub_train_eval_leakage.py) | Automated decontamination checker ensuring zero train/eval question overlap |
| [`demo_live_swap.py`](demo_live_swap.py) | Interactive live knowledge-cartridge swap demo |
| [`eval_cogcore_2_cas_scaling.py`](eval_cogcore_2_cas_scaling.py) | Disk-paged `.kvcart` scaling evaluation (`N=1,000`, bounded RAM) |
| [`eval_cogcore_1_1_multihop.py`](eval_cogcore_1_1_multihop.py) | Multi-hop swap and contradiction evaluation runner |
| [`train_cogcore_1_1_multihop.py`](train_cogcore_1_1_multihop.py) | Multi-hop grounded training script for clean-room checkpoints |
| [`generate_banner.py`](generate_banner.py) | Generates the repository hero banner (`docs/figures/cogcore_banner.png`) |
| [`generate_architecture_figure.py`](generate_architecture_figure.py) | Generates the runtime architecture diagram (`docs/figures/cogcore_architecture.png`) |
| [`generate_og_and_diff_card.py`](generate_og_and_diff_card.py) | Generates the OpenGraph preview and verified `cogcore diff` terminal card |

> **Open evaluation suites:** See [`benchmarks/README.md`](../benchmarks/README.md) for the standalone Apache-2.0 `v1.2` evaluation runner and datasets.
