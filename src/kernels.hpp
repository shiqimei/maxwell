#pragma once
// Custom Hand-Written Metal 4 Kernels for Apple Silicon (M4 / M4 Pro / M5 Pro)
// Compiled JIT inside libmlx via mlx::core::fast::metal_kernel with ZERO Python overhead.

#include <optional>
#include <stdexcept>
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

// Kernel 4: Fused QKV Split + Transpose + NeoX RoPE in ONE single Metal pass!
// Replaces 3x slice + 3x reshape + 3x transpose + 2x rope (11 ops/layer * 42 = 462 ops/tok eliminated!)
// Input: qkv (B, 1, 2560) = [Q(16*128) | K(2*128) | V(2*128)], pos_arr (1,) for a batch or (B,) for consecutive positions
// Outputs: q_out (B, 16, 1, 128), k_out (B, 2, 1, 128), v_out (B, 2, 1, 128)
inline mx::fast::CustomKernelFunction make_fused_qkv_rope_kernel() {
  const std::string src = R"(
    // Grid = B * 20 * 64 threads (heads 0..15 = Q, 16..17 = K, 18..19 = V; 64 pairs per head)
    uint tid = thread_position_in_grid.x;
    uint pair = tid & 63u;
    uint rem = tid >> 6;
    uint head = rem % 20u;
    uint b = rem / 20u;

    uint in_base = b * 2560u + head * 128u;
    float x0 = static_cast<float>(qkv[in_base + pair]);
    float x1 = static_cast<float>(qkv[in_base + pair + 64u]);

    if (head < 18u) {
      float inv_freq = metal::pow(5000000.0f, -2.0f * static_cast<float>(pair) / 128.0f);
      float theta = static_cast<float>(pos_arr[pos_arr_shape[0] == 1 ? 0u : b]) * inv_freq;
      float c = metal::cos(theta);
      float s = metal::sin(theta);
      float y0 = x0 * c - x1 * s;
      float y1 = x1 * c + x0 * s;
      if (head < 16u) {
        uint out_base = (b * 16u + head) * 128u;
        q_out[out_base + pair] = static_cast<T>(y0);
        q_out[out_base + pair + 64u] = static_cast<T>(y1);
      } else {
        uint kh = head - 16u;
        uint out_base = (b * 2u + kh) * 128u;
        k_out[out_base + pair] = static_cast<T>(y0);
        k_out[out_base + pair + 64u] = static_cast<T>(y1);
      }
    } else {
      uint vh = head - 18u;
      uint out_base = (b * 2u + vh) * 128u;
      v_out[out_base + pair] = static_cast<T>(x0);
      v_out[out_base + pair + 64u] = static_cast<T>(x1);
    }
  )";
  return mx::fast::metal_kernel(
      "fused_qkv_rope_metal",
      {"qkv", "pos_arr"},
      {"q_out", "k_out", "v_out"},
      src,
      "",
      /*ensure_row_contiguous=*/true);
}


// In verification a short block must use the same dot-product reduction as
// single-token Q4 GEMV. The normal batched projection can round differently.
// One SIMD group accumulates four output channels for two consecutive inputs.
inline mx::array lookup_q4(const mx::array& x, const mx::array& packed,
                           const mx::array& scales, const mx::array& biases, int group) {
  static const auto kernel = mx::fast::metal_kernel(
      "lookup_q4_metal", {"activ", "packed", "scales", "biases"}, {"out"}, R"(
    uint row = (thread_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * 4;
    uint lane = thread_index_in_simdgroup;
    uint start = threadgroup_position_in_grid.x * 2;
    float sums[2][4] = {};
    for (uint k = lane * 16; k < D; k += 512) {
      ushort4 weights[4];
      float scale[4], bias[4];
      for (uint r = 0; r < 4; ++r) {
        uint idx = (row + r) * D + k;
        weights[r] = reinterpret_cast<const device ushort4*>(packed)[idx / 16];
        scale[r] = scales[idx / G];
        bias[r] = biases[idx / G];
      }
      for (uint i = 0; i < 2; ++i) {
        uint a = min(start + i, uint(N - 1)) * D + k;
        float v[16], sum = 0.0f;
        for (uint j = 0; j < 16; ++j) v[j] = float(activ[a + j]);
        // Compensate for the bit positions once, outside the output loop.
        for (uint j = 0; j < 16; j += 4) {
          sum += v[j] + v[j+1] + v[j+2] + v[j+3];
          v[j+1] /= 16.0f;
          v[j+2] /= 256.0f;
          v[j+3] /= 4096.0f;
        }
        for (uint r = 0; r < 4; ++r) {
          float product = 0;
          for (uint j = 0; j < 4; ++j) {
            uint w = weights[r][j];
            product += v[4*j] * (w & 0xf) + v[4*j+1] * (w & 0xf0)
                     + v[4*j+2] * (w & 0xf00) + v[4*j+3] * (w & 0xf000);
          }
          sums[i][r] += scale[r] * product + sum * bias[r];
        }
      }
    }
    for (uint i = 0; i < 2; ++i) {
      for (uint r = 0; r < 4; ++r) {
        float z = simd_sum(sums[i][r]);
        if (!lane && start + i < N) out[(start + i) * O + row + r] = static_cast<T>(z);
      }
    }
  )", "", true);
  const int n = x.shape(0), d = x.shape(2), out = packed.shape(0);
  if (n < 1 || x.shape(1) != 1 || d % 512 || out % 8 || (group != 64 && group != 128)
      || packed.shape(1) != d / 8 || scales.shape(1) != d / group)
    throw std::invalid_argument("Unsupported Q4 lookup projection shape");
  return kernel({x, packed, scales, biases}, {{n, 1, out}}, {x.dtype()},
                {64 * ((n + 1) / 2), out / 8, 1}, {64, 1, 1},
                {{"T", x.dtype()}, {"N", n}, {"O", out}, {"D", d}, {"G", group}},
                std::nullopt, false, {})[0];
}

// The differentiable tail needs the BF16 rounding points of MLX's elementwise
// sigmoid and multiplications. The decode kernel uses FP32 intermediates.
inline auto make_train_swiglu() {
  const std::string common = R"(
    uint t = thread_position_in_grid.x;
    uint i = (t / H) * (2 * H) + t % H;
    T g = gu[i];
    T u = gu[i + H];
    auto low = 1 / (1 + metal::precise::exp(metal::abs(g)));
    T s = static_cast<T>((g < 0) ? low : 1 - low);
    T silu = static_cast<T>(g * s);
  )";
  auto fwd = mx::fast::metal_kernel("train_swiglu_fwd", {"gu"}, {"out"}, common + R"(
    out[t] = static_cast<T>(silu * u);
  )", "", true);
  auto bwd = mx::fast::metal_kernel("train_swiglu_bwd", {"gu", "dy"}, {"dgu"}, common + R"(
    T d_silu = static_cast<T>(dy[t] * u);
    T ds = static_cast<T>(d_silu * g);
    T sp = static_cast<T>(s * static_cast<T>(T(1) - s));
    T direct = static_cast<T>(d_silu * s);
    T through_s = static_cast<T>(ds * sp);
    dgu[i] = static_cast<T>(direct + through_s);
    dgu[i + H] = static_cast<T>(dy[t] * silu);
  )", "", true);
  using Arrays = std::vector<mx::array>;
  return mx::custom_vjp(
      [fwd](const Arrays& inputs) {
        auto& gu = inputs[0];
        auto shape = gu.shape();
        shape.back() /= 2;
        return fwd({gu}, {shape}, {gu.dtype()},
                   {int(gu.size() / 2), 1, 1}, {256, 1, 1},
                   {{"T", gu.dtype()}, {"H", shape.back()}}, std::nullopt, false, {});
      },
      [bwd](const Arrays& inputs, const Arrays& cotangents, const Arrays&) {
        auto& gu = inputs[0];
        return bwd({gu, cotangents[0]}, {gu.shape()}, {gu.dtype()},
                   {int(gu.size() / 2), 1, 1}, {256, 1, 1},
                   {{"T", gu.dtype()}, {"H", gu.shape(-1) / 2}}, std::nullopt, false, {});
      });
}


// The backward pass writes both halves of d[gate,up] in a single dispatch
// and recomputes sigmoid locally instead of retaining its activation buffer.
inline mx::array train_swiglu(const mx::array& gu) {
  static const auto fn = make_train_swiglu();
  return fn({gu})[0];
}

// Kernel 6: Differentiable Fused Residual Add + RMSNorm + BF16 Cast (custom_vjp).
// Fuses `x_out = x + delta; h_out = bf16(rms_norm(x_out, w, 1e-6))` into ONE forward Metal dispatch
// and ONE backward Metal dispatch (skipping frozen `dw` reduction) — eliminates ~312 dispatches/step!
inline auto make_train_res_rmsnorm_bf16() {
  const std::string fwd_src = R"(
    constexpr uint TG = 256;
    threadgroup float sdata[TG / 32];
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint base = row * D;

    float ss = 0.0f;
    for (uint c = tid; c < D; c += TG) {
      float v = static_cast<float>(x[base + c]) + static_cast<float>(delta[base + c]);
      x_out[base + c] = static_cast<To>(v);
      ss += v * v;
    }
    float sg_s = simd_sum(ss);
    if (lane == 0) sdata[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < (TG / 32)) ? sdata[lane] : 0.0f;
      float tot = simd_sum(v);
      if (lane == 0) {
        float ir = metal::rsqrt(tot / static_cast<float>(D) + 1e-6f);
        sdata[0] = ir;
        inv_rms[row] = ir;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ir = sdata[0];
    for (uint c = tid; c < D; c += TG) {
      float v = static_cast<float>(x_out[base + c]) * ir * static_cast<float>(w[c]);
      h_out[base + c] = static_cast<bfloat16_t>(v);
    }
  )";
  const std::string bwd_src = R"(
    constexpr uint TG = 256;
    threadgroup float sdata[TG / 32];
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint base = row * D;
    float ir = inv_rms[row];

    float local_dot = 0.0f;
    for (uint c = tid; c < D; c += TG) {
      float xv = static_cast<float>(x_out[base + c]);
      float dh = static_cast<float>(dh_out[base + c]) * static_cast<float>(w[c]);
      local_dot += dh * xv;
    }
    float sg_d = simd_sum(local_dot);
    if (lane == 0) sdata[sg] = sg_d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < (TG / 32)) ? sdata[lane] : 0.0f;
      float tot = simd_sum(v);
      if (lane == 0) sdata[0] = tot * ir * ir * ir / static_cast<float>(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float coeff = sdata[0];

    for (uint c = tid; c < D; c += TG) {
      float xv = static_cast<float>(x_out[base + c]);
      float g = static_cast<float>(dx_out[base + c])
              + static_cast<float>(dh_out[base + c]) * static_cast<float>(w[c]) * ir
              - xv * coeff;
      dx[base + c] = static_cast<Tx>(g);
      ddelta[base + c] = static_cast<Td>(g);
    }
  )";
  auto fwd = mx::fast::metal_kernel("train_res_rmsnorm_bf16_fwd", {"x", "delta", "w"}, {"x_out", "h_out", "inv_rms"}, fwd_src, "", true);
  auto bwd = mx::fast::metal_kernel("train_res_rmsnorm_bf16_bwd", {"x_out", "w", "inv_rms", "dx_out", "dh_out"}, {"dx", "ddelta"}, bwd_src, "", true);

  using Arrays = std::vector<mx::array>;
  return mx::custom_vjp(
      [fwd](const Arrays& inputs) {
        const auto& x = inputs[0];
        const auto& delta = inputs[1];
        const auto& w = inputs[2];
        int D = x.shape(-1);
        int rows = static_cast<int>(x.size() / D);
        mx::Dtype out_dt = (x.dtype() == mx::float32 || delta.dtype() == mx::float32) ? mx::float32 : x.dtype();
        return fwd({x, delta, w}, {x.shape(), x.shape(), {rows}}, {out_dt, mx::bfloat16, mx::float32},
                   {rows * 256, 1, 1}, {256, 1, 1},
                   {{"To", out_dt}, {"D", D}}, std::nullopt, false, {});
      },
      [bwd](const Arrays& inputs, const Arrays& cotangents, const Arrays& outputs) {
        const auto& x = inputs[0];
        const auto& delta = inputs[1];
        const auto& w = inputs[2];
        int D = x.shape(-1);
        int rows = static_cast<int>(x.size() / D);
        auto grads = bwd(
            {outputs[0], w, outputs[2], cotangents[0], cotangents[1]},
            {x.shape(), delta.shape()},
            {x.dtype(), delta.dtype()},
            {rows * 256, 1, 1}, {256, 1, 1},
            {{"Tx", x.dtype()}, {"Td", delta.dtype()}, {"D", D}}, std::nullopt, false, {});
        return Arrays{grads[0], grads[1], mx::zeros_like(w)};
      });
}

inline std::pair<mx::array, mx::array> train_res_rmsnorm_bf16(
    const mx::array& x, const mx::array& delta, const mx::array& w) {
  static const auto fn = make_train_res_rmsnorm_bf16();
  auto outs = fn({x, delta, w});
  return {outs[0], outs[1]};
}

}  // namespace mrl
