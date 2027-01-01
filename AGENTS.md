# Agent Collaboration Guide — `shiqimei/metal-rl-engine`

Pure **C++20 + `libmlx` + custom `.metal`** Rollout-as-a-Service (RaaS) unified inference & RL training engine for Apple Silicon clusters. Multiple autonomous agents optimize this repo in parallel — follow these rules strictly:

## 1. North-Star Optimization Metrics
All engine optimizations are evaluated by **continuous multi-task pipeline efficiency** (NOT single-task wall-clock):
- **Primary North-Star**: **Sustained Pipeline Throughput (`rollouts/s`)** on `./build/metal_raas_server --bench-pipeline --tick 16` (5 diverse task families × 48 = **240 continuous multi-turn rollouts** + **5× 2-node KL-RLOO `L34..41`** + **5× async `AuditGate`** + real POSIX sandboxes).
- **Guardrail & System Metrics**:
  - **Zero-Regression Audit Gate**: `AuditService` (`GEN_CACHED`) must pass `>= baseline` on every policy update (auto-rollback `<10ms` on any drop).
  - **Heterogeneous GPU Saturation**: `avgB / maxB` and decode balance across Jarvis (32 slots) + Mac Mini (12 slots).
  - **Staleness & Sync**: `max_staleness <= 1`, zero-`scp` binary LoRA sync (`<15ms`), Pi agent `/v1/responses` Prefix-KV TTFT (`<450ms`).
  - **Kernel Ceilings**: Cluster decode (`tok/s`) & synchronized ORPO train (`tok/s`), always passing `--test-kernels`.

## 2. Engineering Rules
- **100% Pure C++20 Runtime**: Zero Python in `src/` or any runtime binary (`metal_rl_engine`, `metal_rl_worker`, `metal_raas_server`). Only offline chart scripts live in `scripts/`.
- **Sync Before Every Edit & Push**: Always `git pull --rebase origin main` before editing/pushing; push every verified milestone immediately.
- **Real Hardware Numbers Only**: Never fabricate numbers. Measure on `shiqis-jarvis` + `192.168.1.132`, append to `benchmarks/e2e_history.jsonl` / `benchmarks/history.jsonl`, run `python3 scripts/plot_history.py`, and update `README.md`.
- **Keep MLX Compatibility**: Maintain `sdpa_compat` in `src/engine.hpp` for both MLX 0.30/0.31 and MLX 0.33+. Never disturb `shiqis-jarvis:8090`.

## 3. Cluster Topology (`0.76ms` Gigabit LAN)
- **Rank 0 (`shiqis-jarvis`, `192.168.1.159`)**: Apple M4 Pro (20 GPU cores, 64 GB, `273 GB/s`, `/tmp/mlx_exp65/lib/python3.12/site-packages/mlx`).
- **Rank 1 (`shiqi@192.168.1.132`)**: Apple M4 Mac Mini (10 GPU cores, 16 GB, `120 GB/s`, `/Users/shiqi/nce-omlx/.venv/lib/python3.12/site-packages/mlx`).
