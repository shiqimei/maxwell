#pragma once
// Custom Hand-Written Metal 4 Kernels for Apple Silicon (M4 / M4 Pro / M5 Pro)
// Compiled JIT inside libmlx via mlx::core::fast::metal_kernel with ZERO Python overhead.

#include <optional>
#include <string>
#include <utility>
#include "mlx/mlx.h"

namespace mrl {
namespace mx = mlx::core;

// Kernel 1: Fused SwiGLU directly on contiguous [B, L, 2*H] fused gate_up output -> [B, L, H]
// Eliminates split + sigmoid + 2*mul intermediate global-memory buffers across all 42 layers!
inline mx::fast::CustomKernelFunction make_fused_swiglu_kernel() {
  const std::string src = R"(
    uint elem = thread_position_in_grid.x;
    uint row = elem / H;
    uint col = elem % H;
    uint base = row * (2 * H);
    float g = static_cast<float>(gu[base + col]);
    float u = static_cast<float>(gu[base + H + col]);
    float silu = g / (1.0f + metal::exp(-g));
    out[elem] = static_cast<T>(silu * u);
  )";
  return mx::fast::metal_kernel(
      "fused_swiglu_metal",
      {"gu"},
      {"out"},
      src,
      "",
      /*ensure_row_contiguous=*/true);
}

// Kernel 2: Fused Residual Add + RMSNorm using hardware SIMDgroup reductions (`simd_sum`).
// Reads (x, delta, w) ONCE per row (256 threads/row), writes BOTH updated residual `x_out = x + delta`
// AND normalized output `h_out = rms_norm(x_out, w, eps)` in ONE Metal pass (-84 global round-trips/token!).
inline mx::fast::CustomKernelFunction make_fused_res_rmsnorm_kernel() {
  const std::string src = R"(
    constexpr uint TG = 256;
    threadgroup float sdata[TG / 32];

    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint base = row * D;

    float local_ss = 0.0f;
    for (uint c = tid; c < D; c += TG) {
      float v = static_cast<float>(x[base + c]) + static_cast<float>(delta[base + c]);
      x_out[base + c] = static_cast<T>(v);
      local_ss += v * v;
    }
    float sg_sum = simd_sum(local_ss);
    if (simd_lane == 0) {
      sdata[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
      float v = (simd_lane < (TG / 32)) ? sdata[simd_lane] : 0.0f;
      float total_ss = simd_sum(v);
      if (simd_lane == 0) {
        sdata[0] = metal::rsqrt(total_ss / static_cast<float>(D) + 1e-6f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sdata[0];

    for (uint c = tid; c < D; c += TG) {
      float v = static_cast<float>(x_out[base + c]) * inv_rms * static_cast<float>(w[c]);
      h_out[base + c] = static_cast<T>(v);
    }
  )";
  return mx::fast::metal_kernel(
      "fused_res_rmsnorm_metal",
      {"x", "delta", "w"},
      {"x_out", "h_out"},
      src,
      "",
      /*ensure_row_contiguous=*/true);
}

// Kernel 3: GPU-Side Speculative Decoding Verify & First-Mismatch Locator (Zero CPU intervention!)
// Compares draft_toks[0..K-1] against target_argmax[0..K-1] on GPU, computes:
//   - n_accept[0]: number of consecutive accepted draft tokens in [0..K]
//   - bonus_tok[0]: target_argmax[n_accept] (the exact corrected/bonus next token!)
inline mx::fast::CustomKernelFunction make_spec_verify_kernel() {
  const std::string src = R"(
    uint tid = thread_position_in_grid.x;
    if (tid > 0) return;
    int acc = 0;
    for (int i = 0; i < K; ++i) {
      if (draft_toks[i] == target_toks[i]) {
        acc++;
      } else {
        break;
      }
    }
    n_accept[0] = acc;
    bonus_tok[0] = target_toks[acc];
  )";
  return mx::fast::metal_kernel(
      "spec_verify_metal",
      {"draft_toks", "target_toks"},
      {"n_accept", "bonus_tok"},
      src,
      "",
      /*ensure_row_contiguous=*/true);
}

}  // namespace mrl
