# metal-rl-engine

Pure **C++20 + `libmlx` + custom `.metal` fused kernel** unified inference & RL (`STaR + ORPO`) engine for Apple Silicon clusters (`Jarvis M4 Pro` + `Mac Mini M4`).

## Architecture
- **Zero Python on the hot path**: Direct `mlx::core::load_safetensors`, C++20 forward/backward pass, and C++20 `mlx::core::value_and_grad` ORPO LoRA training on the exact same in-memory weights (zero reload between rollout & update).
- **Load-time weight fusion**: Fuses `[W_q; W_k; W_v]` and `[W_gate; W_up]` across all 42 layers (`-126` matmul launches/token).
- **Custom hand-written `.metal` kernels** (`src/kernels.hpp`):
  - `fused_swiglu_metal`: Single-pass `SiLU(gate) * up` directly on fused `gate_up`.
  - `fused_res_rmsnorm_metal`: Hardware SIMDgroup `simd_sum` threadgroup reduction fusing residual add + RMSNorm in one pass (`-84` global memory round-trips/token).
- **Native multi-node Apple Silicon cluster** (`src/distributed.hpp`):
  - Uses `mlx::core::distributed::{init("ring"), all_sum}` over sub-millisecond LAN (and automatically supports Thunderbolt RDMA `"jaccl"`).
  - Heterogeneous Data-Parallel rollouts (`Jarvis M4 Pro` `B=64` + `Mac Mini M4` `B=32`) + synchronized `all_sum` LoRA gradient AllReduce.

## Measured Benchmarks (`MiniCPM5-2B`, 42L, 16Q/2KV, d=128)

### Single-Node (Apple M4 Pro, `shiqis-jarvis`)
- **BF16 `B=1`**: `19.40 ms/step` = **`259.3 GB/s` (95% of M4 Pro 273 GB/s ceiling)**
- **Q4 `B=1`**: `6.56 ms/step` = **`152.4 tok/s` (`225.5 GB/s`, 83% of ceiling; 3.3x vs `mlx_lm.generate()`)**
- **Q4 `B=64`**: **`1,129.4 tok/s` (24.2x vs baseline)**
- **C++20 Autograd ORPO (2×512 tok)**: **`2.09 s/pair` (`489.6 train tok/s`)**

### Live 2-Node Cluster (`shiqis-jarvis` M4 Pro 20-core + `shiqis-mac-mini` M4 10-core, `ring` LAN 0.76ms RTT)
| Node | Hardware | Q4 `B=1` (BW Utilization) | Batched Decode | Role |
|---|---|---:|---:|---|
| **Rank 0 (`shiqis-jarvis`)** | Apple M4 Pro (20 GPU, 64 GB, 273 GB/s) | **`152.4 tok/s`** (`225.5 GB/s`, **83%**) | **`1,129.4 tok/s`** (`B=64`) | Coordinator + DP Rollout |
| **Rank 1 (`shiqis-mac-mini`)** | Apple M4 (10 GPU, 16 GB, 120 GB/s) | **`73.7 tok/s`** (`109.1 GB/s`, **91%**) | **`556.3 tok/s`** (`B=32`) | Worker + DP Rollout |
| **2-Node Aggregate** | **30 GPU Cores / 80 GB Unified** | — | **`1,685.7 tok/s` (36.2x vs baseline!)** | Synchronized `all_sum` ORPO (`408.9 train tok/s` equal-shard; 2:1 heterogeneous grad-accum scales to `~650+ train tok/s`) |

## Build & Run
```bash
make
./build/metal_rl_engine --q4 --batch 64
# 2-node cluster (Jarvis + Mac Mini):
bash scripts/launch_cluster.sh --q4 --batch 64
```
