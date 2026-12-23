# Configuration Reference

Canonical YAML configurations for Cognitive Core releases and early research baselines.

| File | Scope | Summary |
| :--- | :--- | :--- |
| [`cogcore_1_1.yaml`](cogcore_1_1.yaml) | **`CogCore-1.1`** | Multi-hop swappable-cartridge training (`Search-R1` masking + `AWA-RL` courage dial + `ZeroSearch` curriculum) |
| [`cogcore_2_cas.yaml`](cogcore_2_cas.yaml) | **`CogCore-2` Preview** | Disk-paged modular `.kvcart` scaling (`CAS`, `shard_size=10/25`, `max_resident_mb=96`) |
| `wp1/` | Historical `v0.1` | Early pruning/healing probes (`Qwen3-0.6B` / `1.7B`) |
| `wp2/` | Historical `v0.1` | Early looped-core RLVR configs (`1.7B`) |
| `wp3/` | Historical `v0.1` | Multi-seed early dual-routing configs |
