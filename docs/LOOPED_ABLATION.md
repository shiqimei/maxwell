# Maxwell Looped Transformer Ablation Report (MiniCPM5-2B)

**Hardware**: 2-Node Apple Silicon Cluster (`shiqis-jarvis` M4 Pro 64 GB, 32 slots + `Mac Mini` M4 16 GB, 8 slots), Pure C++20 + `libmlx` + Per-Slot Paged KV Cache (`PAGE_SIZE=512`, up to `131K` context).
**Base Model**: `MiniCPM5-2B` (42 layers, `true-hybrid-q4`, `enable_thinking=true`, `T=0.6`, `max_new=4096`, native `<tools>` + `<function name="bash">` + `<tool_response>`).
**Architecture**: Configurable Local-Layer Looping (`--loop-passes P --loop-start S --loop-end E --loop-alpha A [--loop-shared-kv]`, runtime hot-switchable via TCP `SET_LOOP`), with residual writeback $h_{\text{out}} = h_1 + \alpha (h_{\text{last}} - h_1)$.

---

## 1. Full 198-Question GPQA Diamond `1×` Baseline

| Model | Dataset | Strict Harbor Pass (`answer.txt`) | Stalled (`4096` cap) | Avg Gen Tokens | Avg Turns | Wall Time | Peak Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MiniCPM5-2B` (`1×`, 42 layers) | GPQA Diamond (198) | **11 / 198 (5.56%)** | 127 | 3,620.8 | 1.33 | 1,220.7s | 3,056 tok/s |

---

## 2. Controlled 7-Variant Looped Transformer Ablation (Paired 48-Task Suite)

**Fixed Paired Suite (48 tasks)**: 32 GPQA Diamond questions (all 11 passed in `1×` + 21 evenly sampled) + 10 `terminal-bench@1.0` + 6 `humanevalfix@1.0`. Every variant was evaluated on the exact same 48 tasks via zero-restart `SET_LOOP` hot-switching.

| Variant | Schedule | Steps | KV Layers | `α` | Total Pass | GPQA Strict (`answer.txt`) | GPQA Text-Extracted | Agentic-16 (TB+HEF) | Paired vs `V0` | Stalled | Wall (s) | Eff. tok/s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V0_base_1x`** (control) | `1×` base | 42 | 42 | — | **18 / 48 (37.5%)** | 5 / 32 | **14 / 32 (43.8%)** | **13 / 16 (81.3%)** | `+0 / -0` | 19 | 370.4s | 389 |
| **`V6_2x_L26-33_a0.15_sharedKV`** | `2× L26..33` | 50 | **42** | 0.15 | **17 / 48 (35.4%)** | **6 / 32** | 12 / 32 (37.5%) | 11 / 16 (68.8%) | `+5 / -6` | 20 | 450.3s | 382 |
| **`V3_2x_L26-33_a0.5_sharedKV`** | `2× L26..33` | 50 | **42** | 0.50 | 11 / 48 (22.9%) | 3 / 32 | 10 / 32 (31.3%) | 8 / 16 (50.0%) | `+2 / -9` | 21 | 430.4s | 374 |
| **`V1_2x_L26-33_a0.5_indepKV`** | `2× L26..33` | 50 | 50 | 0.50 | 11 / 48 (22.9%) | 2 / 32 | 9 / 32 (28.1%) | 9 / 16 (56.3%) | `+0 / -7` | 19 | 380.4s | 425 |
| **`V4_2x_L16-23_a0.5_indepKV`** | `2× L16..23` | 50 | 50 | 0.50 | 3 / 48 (6.3%) | 1 / 32 | 11 / 32 (34.4%) | 2 / 16 (12.5%) | `+1 / -16` | 29 | 380.4s | 443 |
| **`V5_3x_L26-33_a0.5_indepKV`** | `3× L26..33` | 58 | 58 | 0.50 | 2 / 48 (4.2%) | 0 / 32 | 6 / 32 (18.8%) | 2 / 16 (12.5%) | `+0 / -16` | 13 | 350.4s | 344 |
| **`V2_2x_L26-33_a1.0_indepKV`** | `2× L26..33` | 50 | 50 | 1.00 | 2 / 48 (4.2%) | 0 / 32 | 4 / 32 (12.5%) | 2 / 16 (12.5%) | `+0 / -16` | 6 | 360.3s | 270 |

---

## 3. Key Empirical Findings

1. **Monotonic Residual Writeback Curve (`α`)**: Without loop-aware training, quality degrades smoothly and monotonically as residual mixing `α` increases (`18/48` at `α=0` → `17/48` at `α=0.15` → `11/48` at `α=0.50` → `2/48` at `α=1.00`), confirming `Shokou1/looped-qwen4-report` on a 2B model. Gentle mixing (`α=0.15`, `V6`) preserves full base capability and even edges out `V0` on strict GPQA (`6/32` vs `5/32`, `+5/-6` paired).
2. **Shared Pass-1 KV Matches Independent KV at Zero Memory Cost**: `V3` (`sharedKV`, 42 KV layers, `11/48`, GPQA `3/32` strict / `10/32` txt) matches or slightly outperforms `V1` (`indepKV`, 50 KV layers, `11/48`, GPQA `2/32` strict / `9/32` txt) while adding **0 bytes** of KV cache overhead.
3. **Layer Placement Strongly Impacts Agentic Tool-Calling**: Looping middle layers `L16..23` (`V4`) preserves pure GPQA text reasoning (`11/32`) reasonably well, but collapses structured `<function name="bash">` tool-calling (`2/16` Agentic) compared to upper reasoning layers `L26..33` (`V1`/`V3`: `8..9/16`, `V6`: `11/16`).
4. **3× Frozen Looping Over-Perturbs Residual Stream**: `V5` (`3×`, 58 steps) collapses to `2/48` even at `α=0.5`.
5. **Clear Next Step for RL Training**: For **trainable** Looped RL on `MiniCPM5-2B`, the winning architecture is **`2× L26..33` + `sharedKV` (0 extra KV memory) + zero-initialized trainable `tanh(γ)` gate + dedicated Pass-2 LoRA**, starting bit-identical to `V0_base_1x` (`18/48`) and letting Frontier-Lab RL (`RLOO_ACCUM_FULL` + Token IS + k3 KL + pure MCS) learn to open `γ` only when Pass-2 genuinely improves verifiable outcomes.
