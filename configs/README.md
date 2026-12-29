# Cognitive Core Configurations

| Config File | Scope | Description |
| :--- | :--- | :--- |
| [`cogcore_1_2.yaml`](cogcore_1_2.yaml) | **`Cognitive Core v1.2.0`** | Canonical manifest for the 2 code-protected Apache-2.0 cores (`CogCore-1.2-7.9B-Qwen3.5` & `CogCore-1.2-3.5B-Qwen3` GGUF), bundled `<1 ms` linear probes, and open benchmarks |
| [`cogcore_1_1.yaml`](cogcore_1_1.yaml) | **`Cognitive Core v1.1.0`** | Canonical manifest for the 2 clean-room Apache-2.0 cores (`CogCore-1.1-7.9B-Qwen3.5` & `CogCore-1.1-3.5B-Qwen3` GGUF) and paired-control grounding recipe |
| [`cogcore_1_0.yaml`](cogcore_1_0.yaml) | **`Cognitive Core v1.0.0`** | Canonical manifest for the 4 initial Apache-2.0 models (2 pruned cores + 2 unpruned dense controls) and zero-overlap multi-format calibration |
| [`cogcore_kv_cas.yaml`](cogcore_kv_cas.yaml) | **`.kvcart` Research Preview** | Disk-paged modular KV scaling (`CAS`, `shard_size=10/25`, `max_resident_mb=96`) |
