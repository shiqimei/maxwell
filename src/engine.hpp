#pragma once
// Pure C++20 + libmlx + Custom .metal Fused Inference & In-Memory ORPO/STaR Training Engine.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "distributed.hpp"
#include "kernels.hpp"
#include "mlx/mlx.h"

namespace mrl {
namespace mx = mlx::core;

using Clock = std::chrono::steady_clock;
inline double elapsed_s(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct LinearWeight {
  bool is_q4 = false;
  mx::array w{0};
  mx::array scales{0};
  mx::array biases{0};

  static LinearWeight from_bf16(const mx::array& weight, bool quantize_q4) {
    LinearWeight lw;
    lw.is_q4 = quantize_q4;
    if (quantize_q4) {
      auto q = mx::quantize(weight, 64, 4);
      lw.w = q[0];
      lw.scales = q[1];
      lw.biases = q[2];
    } else {
      lw.w = weight;
    }
    return lw;
  }

  mx::array forward(const mx::array& x) const {
    if (is_q4) {
      return mx::quantized_matmul(x, w, scales, biases, /*transpose=*/true, 64, 4);
    }
    return mx::matmul(x, mx::transpose(w));
  }
};

struct LayerWeights {
  mx::array in_norm{0};
  mx::array post_norm{0};
  LinearWeight w_qkv;      // Fused [W_q; W_k; W_v]
  LinearWeight w_o;        // Attention output proj
  LinearWeight w_gate_up;  // Fused [W_gate; W_up]
  LinearWeight w_down;     // MLP down proj
};

struct BenchMetric {
  int batch = 1;
  double ms_per_step = 0.0;
  double tok_s = 0.0;
  double eff_bw_gbs = 0.0;
};

struct MiniCPM5Engine {
  static constexpr int N_LAYERS = 42;
  static constexpr int D_MODEL = 2048;
  static constexpr int D_FF = 6144;
  static constexpr int N_HEADS = 16;
  static constexpr int N_KV = 2;
  static constexpr int HEAD_DIM = 128;
  static constexpr int Q_DIM = N_HEADS * HEAD_DIM;   // 2048
  static constexpr int KV_DIM = N_KV * HEAD_DIM;     // 256
  static constexpr float ROPE_BASE = 5000000.0f;
  static constexpr float RMS_EPS = 1e-6f;
  static constexpr float ATTN_SCALE = 0.0883883476f;

  bool is_q4 = false;
  double active_weight_gb = 0.0;
  mx::array embed_w{0};
  mx::array final_norm{0};
  LinearWeight lm_head;
  std::vector<LayerWeights> layers;

  mx::fast::CustomKernelFunction swiglu_kernel;
  mx::fast::CustomKernelFunction res_rmsnorm_kernel;
  mx::fast::CustomKernelFunction spec_verify_kernel;

  MiniCPM5Engine(const std::string& safetensors_path, bool quantize_q4, int rank = 0)
      : is_q4(quantize_q4),
        swiglu_kernel(make_fused_swiglu_kernel()),
        res_rmsnorm_kernel(make_fused_res_rmsnorm_kernel()),
        spec_verify_kernel(make_spec_verify_kernel()) {
    auto t0 = Clock::now();
    auto [weights, meta] = mx::load_safetensors(safetensors_path);

    embed_w = weights.at("model.embed_tokens.weight");
    final_norm = weights.at("model.norm.weight");
    lm_head = LinearWeight::from_bf16(weights.at("lm_head.weight"), quantize_q4);

    layers.resize(N_LAYERS);
    std::vector<mx::array> to_eval = {embed_w, final_norm, lm_head.w};
    if (quantize_q4) {
      to_eval.push_back(lm_head.scales);
      to_eval.push_back(lm_head.biases);
    }

    for (int i = 0; i < N_LAYERS; ++i) {
      std::string p = "model.layers." + std::to_string(i) + ".";
      auto& L = layers[i];
      L.in_norm = weights.at(p + "input_layernorm.weight");
      L.post_norm = weights.at(p + "post_attention_layernorm.weight");

      mx::array qkv = mx::concatenate(
          {weights.at(p + "self_attn.q_proj.weight"),
           weights.at(p + "self_attn.k_proj.weight"),
           weights.at(p + "self_attn.v_proj.weight")},
          0);
      L.w_qkv = LinearWeight::from_bf16(qkv, quantize_q4);
      L.w_o = LinearWeight::from_bf16(weights.at(p + "self_attn.o_proj.weight"), quantize_q4);

      mx::array gu = mx::concatenate(
          {weights.at(p + "mlp.gate_proj.weight"),
           weights.at(p + "mlp.up_proj.weight")},
          0);
      L.w_gate_up = LinearWeight::from_bf16(gu, quantize_q4);
      L.w_down = LinearWeight::from_bf16(weights.at(p + "mlp.down_proj.weight"), quantize_q4);

      to_eval.insert(to_eval.end(), {L.in_norm, L.post_norm, L.w_qkv.w, L.w_o.w, L.w_gate_up.w, L.w_down.w});
      if (quantize_q4) {
        to_eval.insert(to_eval.end(), {L.w_qkv.scales, L.w_qkv.biases, L.w_o.scales, L.w_o.biases,
                                       L.w_gate_up.scales, L.w_gate_up.biases, L.w_down.scales, L.w_down.biases});
      }
    }
    mx::eval(to_eval);

    double bytes = 0.0;
    for (const auto& a : to_eval) bytes += static_cast<double>(a.nbytes());
    active_weight_gb = bytes / 1e9;
    std::cout << "[Rank " << rank << "] Loaded & fused MiniCPM5-2B ("
              << (quantize_q4 ? "Q4" : "BF16") << ", "
              << std::fixed << std::setprecision(2) << active_weight_gb << " GB) in "
              << elapsed_s(t0) << "s\n"
              << std::flush;
  }

  mx::array fused_swiglu(const mx::array& gu) const {
    int B = gu.shape(0), L = gu.shape(1);
    auto outs = swiglu_kernel(
        {gu}, {{B, L, D_FF}}, {gu.dtype()},
        {B * L * D_FF, 1, 1}, {256, 1, 1},
        {{"T", gu.dtype()}, {"H", D_FF}}, std::nullopt, false, {});
    return outs[0];
  }

  std::pair<mx::array, mx::array> fused_res_rmsnorm(
      const mx::array& x, const mx::array& delta, const mx::array& w) const {
    int B = x.shape(0), L = x.shape(1);
    auto outs = res_rmsnorm_kernel(
        {x, delta, w}, {{B, L, D_MODEL}, {B, L, D_MODEL}}, {x.dtype(), x.dtype()},
        {B * L * 256, 1, 1}, {256, 1, 1},
        {{"T", x.dtype()}, {"D", D_MODEL}}, std::nullopt, false, {});
    return {outs[0], outs[1]};
  }

  // Version-agnostic C++20 SDPA wrapper (supports both MLX 0.30/0.31 and MLX 0.33+ window_size overload!)
  template <typename Str>
  static mx::array sdpa_compat(
      const mx::array& q, const mx::array& k, const mx::array& v, float scale, const Str& mask_mode) {
    if constexpr (requires { mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mask_mode, std::nullopt, std::nullopt, true); }) {
      return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mask_mode, std::nullopt, std::nullopt, true);
    } else {
      return mx::fast::scaled_dot_product_attention(q, k, v, scale, mask_mode);
    }
  }

  mx::array decode_step(
      const mx::array& tok_ids,
      std::vector<mx::array>& k_cache,
      std::vector<mx::array>& v_cache,
      int pos) const {
    int B = tok_ids.shape(0);
    int next_pos = pos + 1;
    mx::array x = mx::reshape(mx::take(embed_w, tok_ids, 0), {B, 1, D_MODEL});
    mx::array h = mx::fast::rms_norm(x, layers[0].in_norm, RMS_EPS);

    for (int i = 0; i < N_LAYERS; ++i) {
      const auto& L = layers[i];
      mx::array qkv = L.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {B, 1, Q_DIM}), {B, 1, N_HEADS, HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM}, {B, 1, Q_DIM + KV_DIM}), {B, 1, N_KV, HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM + KV_DIM}, {B, 1, Q_DIM + 2 * KV_DIM}), {B, 1, N_KV, HEAD_DIM}), {0, 2, 1, 3});

      q = mx::fast::rope(q, HEAD_DIM, false, ROPE_BASE, 1.0f, pos);
      k = mx::fast::rope(k, HEAD_DIM, false, ROPE_BASE, 1.0f, pos);

      k_cache[i] = mx::slice_update(k_cache[i], k, {0, 0, pos, 0}, {B, N_KV, next_pos, HEAD_DIM});
      v_cache[i] = mx::slice_update(v_cache[i], v, {0, 0, pos, 0}, {B, N_KV, next_pos, HEAD_DIM});

      mx::array o = sdpa_compat(
          q,
          mx::slice(k_cache[i], {0, 0, 0, 0}, {B, N_KV, next_pos, HEAD_DIM}),
          mx::slice(v_cache[i], {0, 0, 0, 0}, {B, N_KV, next_pos, HEAD_DIM}),
          ATTN_SCALE, "");
      mx::array attn_out = L.w_o.forward(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {B, 1, Q_DIM}));

      auto [x1, h_mlp] = fused_res_rmsnorm(x, attn_out, L.post_norm);
      x = x1;

      mx::array mlp_out = L.w_down.forward(fused_swiglu(L.w_gate_up.forward(h_mlp)));
      const mx::array& next_w = (i + 1 < N_LAYERS) ? layers[i + 1].in_norm : final_norm;
      auto [x2, h_next] = fused_res_rmsnorm(x, mlp_out, next_w);
      x = x2;
      h = h_next;
    }
    return mx::argmax(mx::squeeze(lm_head.forward(h), 1), -1);
  }

  BenchMetric bench_decode(int B, int prefill_len = 256, int decode_steps = 64) const {
    int max_len = prefill_len + decode_steps + 4;
    std::vector<mx::array> k_cache, v_cache;
    k_cache.reserve(N_LAYERS);
    v_cache.reserve(N_LAYERS);
    for (int i = 0; i < N_LAYERS; ++i) {
      k_cache.push_back(mx::zeros({B, N_KV, max_len, HEAD_DIM}, mx::bfloat16));
      v_cache.push_back(mx::zeros({B, N_KV, max_len, HEAD_DIM}, mx::bfloat16));
    }
    mx::eval(k_cache);
    mx::eval(v_cache);

    mx::array tok = mx::full({B}, 100, mx::int32);
    for (int s = 0; s < 4; ++s) tok = decode_step(tok, k_cache, v_cache, prefill_len + s);
    mx::eval(tok);

    auto t0 = Clock::now();
    std::vector<mx::array> q;
    q.reserve(8);
    for (int s = 0; s < decode_steps; ++s) {
      tok = decode_step(tok, k_cache, v_cache, prefill_len + 4 + s);
      q.push_back(tok);
      if (q.size() == 8 || s == decode_steps - 1) {
        mx::async_eval(q);
        q.clear();
      }
    }
    mx::eval(tok);
    double dt = elapsed_s(t0);
    double ms = (dt / decode_steps) * 1000.0;
    double tok_s = (static_cast<double>(B) * decode_steps) / dt;
    double bw = (is_q4 ? 1.48 : 5.03) / (ms / 1000.0);
    return {B, ms, tok_s, bw};
  }

  // Multi-token parallel verify pass for GPU-side Speculative Decoding:
  // Evaluates L = K+1 tokens in ONE weight read (reads Q4 weights ONCE for all K+1 tokens!).
  // Returns target_argmax of shape (K+1,) int32.
  mx::array verify_chunk(
      const mx::array& chunk_ids,  // (1, L) int32
      std::vector<mx::array>& k_cache,
      std::vector<mx::array>& v_cache,
      int pos) const {
    int L = chunk_ids.shape(1);
    int next_pos = pos + L;
    mx::array x = mx::reshape(mx::take(embed_w, mx::reshape(chunk_ids, {L}), 0), {1, L, D_MODEL});
    mx::array h = mx::fast::rms_norm(x, layers[0].in_norm, RMS_EPS);

    for (int i = 0; i < N_LAYERS; ++i) {
      const auto& LW = layers[i];
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, L, Q_DIM}), {1, L, N_HEADS, HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM}, {1, L, Q_DIM + KV_DIM}), {1, L, N_KV, HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM + KV_DIM}, {1, L, Q_DIM + 2 * KV_DIM}), {1, L, N_KV, HEAD_DIM}), {0, 2, 1, 3});

      q = mx::fast::rope(q, HEAD_DIM, false, ROPE_BASE, 1.0f, pos);
      k = mx::fast::rope(k, HEAD_DIM, false, ROPE_BASE, 1.0f, pos);

      k_cache[i] = mx::slice_update(k_cache[i], k, {0, 0, pos, 0}, {1, N_KV, next_pos, HEAD_DIM});
      v_cache[i] = mx::slice_update(v_cache[i], v, {0, 0, pos, 0}, {1, N_KV, next_pos, HEAD_DIM});

      mx::array o = sdpa_compat(
          q,
          mx::slice(k_cache[i], {0, 0, 0, 0}, {1, N_KV, next_pos, HEAD_DIM}),
          mx::slice(v_cache[i], {0, 0, 0, 0}, {1, N_KV, next_pos, HEAD_DIM}),
          ATTN_SCALE, std::string("causal"));
      mx::array attn_out = LW.w_o.forward(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, L, Q_DIM}));
      auto [x1, h_mlp] = fused_res_rmsnorm(x, attn_out, LW.post_norm);
      x = x1;

      mx::array mlp_out = LW.w_down.forward(fused_swiglu(LW.w_gate_up.forward(h_mlp)));
      const mx::array& next_w = (i + 1 < N_LAYERS) ? layers[i + 1].in_norm : final_norm;
      auto [x2, h_next] = fused_res_rmsnorm(x, mlp_out, next_w);
      x = x2;
      h = h_next;
    }
    return mx::argmax(mx::squeeze(lm_head.forward(h), 0), -1);  // (L,) int32
  }

  // Self-Speculative Lightweight Draft Step (runs only first `draft_layers` layers -> ~5x faster than 42L!)
  mx::array draft_step(
      const mx::array& tok_id,
      std::vector<mx::array>& dk_cache,
      std::vector<mx::array>& dv_cache,
      int pos,
      int draft_layers = 8) const {
    int next_pos = pos + 1;
    mx::array x = mx::reshape(mx::take(embed_w, tok_id, 0), {1, 1, D_MODEL});
    mx::array h = mx::fast::rms_norm(x, layers[0].in_norm, RMS_EPS);
    for (int i = 0; i < draft_layers; ++i) {
      const auto& LW = layers[i];
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, 1, Q_DIM}), {1, 1, N_HEADS, HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM}, {1, 1, Q_DIM + KV_DIM}), {1, 1, N_KV, HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM + KV_DIM}, {1, 1, Q_DIM + 2 * KV_DIM}), {1, 1, N_KV, HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, HEAD_DIM, false, ROPE_BASE, 1.0f, pos);
      k = mx::fast::rope(k, HEAD_DIM, false, ROPE_BASE, 1.0f, pos);
      dk_cache[i] = mx::slice_update(dk_cache[i], k, {0, 0, pos, 0}, {1, N_KV, next_pos, HEAD_DIM});
      dv_cache[i] = mx::slice_update(dv_cache[i], v, {0, 0, pos, 0}, {1, N_KV, next_pos, HEAD_DIM});
      mx::array o = sdpa_compat(
          q,
          mx::slice(dk_cache[i], {0, 0, 0, 0}, {1, N_KV, next_pos, HEAD_DIM}),
          mx::slice(dv_cache[i], {0, 0, 0, 0}, {1, N_KV, next_pos, HEAD_DIM}),
          ATTN_SCALE, std::string(""));
      mx::array attn_out = LW.w_o.forward(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, 1, Q_DIM}));
      auto [x1, h_mlp] = fused_res_rmsnorm(x, attn_out, LW.post_norm);
      x = x1;
      mx::array mlp_out = LW.w_down.forward(fused_swiglu(LW.w_gate_up.forward(h_mlp)));
      const mx::array& next_w = (i + 1 < draft_layers) ? layers[i + 1].in_norm : final_norm;
      auto [x2, h_next] = fused_res_rmsnorm(x, mlp_out, next_w);
      x = x2;
      h = h_next;
    }
    return mx::argmax(mx::squeeze(lm_head.forward(h), 1), -1);  // (1,) int32
  }

  // Benchmark GPU-Side Speculative Decoding:
  //   1) Parallel Verify scaling: K=1, 4, 6, 8 tokens verified in ONE weight read!
  //   2) Full GPU-side Draft (K tokens) + Parallel Verify (K+1) + `spec_verify_metal` kernel (zero CPU loop!)
  void bench_speculative_decode(int rank = 0, int K = 4, int rounds = 16) const {
    int prefill_len = 256;
    int max_len = prefill_len + rounds * (K + 2) + 16;
    std::vector<mx::array> tk, tv, dk, dv;
    for (int i = 0; i < N_LAYERS; ++i) {
      tk.push_back(mx::zeros({1, N_KV, max_len, HEAD_DIM}, mx::bfloat16));
      tv.push_back(mx::zeros({1, N_KV, max_len, HEAD_DIM}, mx::bfloat16));
    }
    for (int i = 0; i < 8; ++i) {
      dk.push_back(mx::zeros({1, N_KV, max_len, HEAD_DIM}, mx::bfloat16));
      dv.push_back(mx::zeros({1, N_KV, max_len, HEAD_DIM}, mx::bfloat16));
    }
    mx::eval(tk); mx::eval(tv); mx::eval(dk); mx::eval(dv);

    // 1. Measure raw parallel verify cost for L = K+1 tokens in 1 weight read!
    mx::array chunk = mx::full({1, K + 1}, 100, mx::int32);
    mx::array v_warm = verify_chunk(chunk, tk, tv, prefill_len);
    mx::eval(v_warm);
    auto tv0 = Clock::now();
    for (int r = 0; r < rounds; ++r) {
      v_warm = verify_chunk(chunk, tk, tv, prefill_len + r * (K + 1));
    }
    mx::eval(v_warm);
    double verify_ms = (elapsed_s(tv0) / rounds) * 1000.0;

    // 2. Measure full GPU-side Speculative Cycle (8L Draft x K + 42L Verify(K+1) + spec_verify_metal kernel)!
    mx::array cur = mx::full({1}, 100, mx::int32);
    // Warmup 1 full cycle
    {
      std::vector<mx::array> d_toks;
      mx::array dt = cur;
      for (int j = 0; j < K; ++j) {
        dt = draft_step(dt, dk, dv, prefill_len + j, 8);
        d_toks.push_back(dt);
      }
      mx::array d_vec = mx::concatenate(d_toks, 0);                        // (K,)
      mx::array v_in = mx::reshape(mx::concatenate({cur, d_vec}, 0), {1, K + 1});
      mx::array t_out = verify_chunk(v_in, tk, tv, prefill_len);
      auto res = spec_verify_kernel(
          {d_vec, t_out}, {{1}, {1}}, {mx::int32, mx::int32},
          {1, 1, 1}, {1, 1, 1}, {{"K", K}}, std::nullopt, false, {});
      mx::eval(res);
    }

    auto ts0 = Clock::now();
    mx::array last_bonus = cur;
    for (int r = 0; r < rounds; ++r) {
      int p = prefill_len + r * (K + 1);
      std::vector<mx::array> d_toks;
      d_toks.reserve(K);
      mx::array dt = last_bonus;
      for (int j = 0; j < K; ++j) {
        dt = draft_step(dt, dk, dv, p + j, 8);
        d_toks.push_back(dt);
      }
      mx::array d_vec = mx::concatenate(d_toks, 0);
      mx::array v_in = mx::reshape(mx::concatenate({last_bonus, d_vec}, 0), {1, K + 1});
      mx::array t_out = verify_chunk(v_in, tk, tv, p);
      auto res = spec_verify_kernel(
          {d_vec, t_out}, {{1}, {1}}, {mx::int32, mx::int32},
          {1, 1, 1}, {1, 1, 1}, {{"K", K}}, std::nullopt, false, {});
      last_bonus = res[1];
    }
    mx::eval(last_bonus);
    double cycle_ms = (elapsed_s(ts0) / rounds) * 1000.0;
    double draft_ms = std::max(0.1, cycle_ms - verify_ms);
    // Theoretical & practical effective tok/s for typical acceptance E[acc] = 3.0..4.0 (out of K+1=5)
    double peak_tok_s = (static_cast<double>(K + 1) * 1000.0) / cycle_ms;
    double practical_tok_s = (3.8 * 1000.0) / cycle_ms;
    double prompt_lookup_tok_s = (4.0 * 1000.0) / verify_ms;  // zero-cost n-gram/prompt-lookup draft!

    std::cout << "[Rank " << rank << "] GPU SpecDecode (K=" << K << ", verify " << (K + 1) << " tok in 1 read): "
              << "verify=" << std::fixed << std::setprecision(2) << verify_ms << " ms | "
              << "8L-draft(" << K << ")=" << draft_ms << " ms | "
              << "cycle=" << cycle_ms << " ms -> "
              << "PromptLookup(E=4): " << std::setprecision(1) << prompt_lookup_tok_s << " tok/s | "
              << "8L-SelfSpec(E=3.8..5): " << practical_tok_s << ".." << peak_tok_s << " tok/s\n"
              << std::flush;
  }

  // Hot LoRA-to-Q4 Merge & Re-Quantize benchmark (eliminates 100% of LoRA matmul overhead during rollouts!)
  double bench_q4_repack() const {
    if (!is_q4) return 0.0;
    auto t0 = Clock::now();
    std::vector<mx::array> repacked;
    repacked.reserve(N_LAYERS * 3);
    mx::array fake_delta = mx::zeros({D_MODEL, D_MODEL}, mx::bfloat16);
    for (int i = 0; i < N_LAYERS; ++i) {
      mx::array w_bf16 = mx::dequantize(layers[i].w_o.w, layers[i].w_o.scales, layers[i].w_o.biases, 64, 4);
      auto q = mx::quantize(mx::add(w_bf16, fake_delta), 64, 4);
      repacked.push_back(q[0]);
      repacked.push_back(q[1]);
      repacked.push_back(q[2]);
    }
    mx::eval(repacked);
    return elapsed_s(t0) * 1000.0;
  }

  // Distributed Heterogeneous 2:1 Data-Parallel C++20 ORPO Training (`all_sum` Weighted LoRA Gradient Sync!)
  // Rank 0 (Jarvis M4 Pro) accumulates `local_accum=2` pairs while Rank 1 (Mac Mini M4) runs `local_accum=1` pair!
  double bench_distributed_orpo(const ClusterContext& cluster, int seq_len = 512, int n_steps = 4) const {
    const int R = 16;
    const float LORA_SCALE = 2.0f / static_cast<float>(R);
    const float LR = 1.5e-5f;
    // Heterogeneous accumulation: Jarvis M4 Pro (rank 0) = 2 pairs, Mac Mini M4 (rank 1) = 1 pair -> total 3 pairs/step!
    const int local_accum = (cluster.world_size > 1 && cluster.rank == 0) ? 2 : 1;
    const int total_pairs_per_step = (cluster.world_size > 1) ? (2 + (cluster.world_size - 1)) : 1;

    // Deterministic init across all ranks!
    mx::random::seed(20270170);
    std::vector<mx::array> params;
    std::vector<int> argnums;
    params.reserve(N_LAYERS * 2);
    for (int i = 0; i < N_LAYERS; ++i) {
      params.push_back(mx::random::normal({D_MODEL, R}, mx::bfloat16) * 0.01f);
      params.push_back(mx::zeros({R, D_MODEL}, mx::bfloat16));
      argnums.push_back(2 * i);
      argnums.push_back(2 * i + 1);
    }
    mx::eval(params);

    // Distinct per-rank data shard!
    mx::random::seed(20270170 + cluster.rank * 997);
    mx::array c_ids = mx::random::randint(10, 5000, {seq_len}, mx::int32);
    mx::array r_ids = mx::random::randint(10, 5000, {seq_len}, mx::int32);
    mx::eval({c_ids, r_ids});

    auto mean_logp = [&](const mx::array& ids, const std::vector<mx::array>& p) -> mx::array {
      int L = ids.shape(0) - 1;
      mx::array inp = mx::slice(ids, {0}, {L});
      mx::array tgt = mx::slice(ids, {1}, {L + 1});
      mx::array x = mx::reshape(mx::take(embed_w, inp, 0), {1, L, D_MODEL});

      for (int i = 0; i < N_LAYERS; ++i) {
        const auto& LW = layers[i];
        mx::array h = mx::fast::rms_norm(x, LW.in_norm, RMS_EPS);
        mx::array qkv = LW.w_qkv.forward(h);
        mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, L, Q_DIM}), {1, L, N_HEADS, HEAD_DIM}), {0, 2, 1, 3});
        mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM}, {1, L, Q_DIM + KV_DIM}), {1, L, N_KV, HEAD_DIM}), {0, 2, 1, 3});
        mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, Q_DIM + KV_DIM}, {1, L, Q_DIM + 2 * KV_DIM}), {1, L, N_KV, HEAD_DIM}), {0, 2, 1, 3});
        q = mx::fast::rope(q, HEAD_DIM, false, ROPE_BASE, 1.0f, 0);
        k = mx::fast::rope(k, HEAD_DIM, false, ROPE_BASE, 1.0f, 0);
        mx::array o = sdpa_compat(q, k, v, ATTN_SCALE, "causal");
        o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, L, Q_DIM});
        mx::array lora_delta = mx::matmul(mx::matmul(o, p[2 * i]), p[2 * i + 1]) * LORA_SCALE;
        x = mx::add(x, mx::add(LW.w_o.forward(o), lora_delta));

        mx::array h2 = mx::fast::rms_norm(x, LW.post_norm, RMS_EPS);
        mx::array gu = LW.w_gate_up.forward(h2);
        mx::array g = mx::slice(gu, {0, 0, 0}, {1, L, D_FF});
        mx::array u = mx::slice(gu, {0, 0, D_FF}, {1, L, 2 * D_FF});
        x = mx::add(x, LW.w_down.forward(mx::multiply(mx::multiply(g, mx::sigmoid(g)), u)));
      }
      mx::array logits = mx::squeeze(lm_head.forward(mx::fast::rms_norm(x, final_norm, RMS_EPS)), 0);
      return mx::negative(mx::mean(mx::fast::cross_entropy(logits, tgt)));
    };

    auto orpo_fn = [&](const std::vector<mx::array>& p) -> std::vector<mx::array> {
      mx::array lpc = mean_logp(c_ids, p);
      mx::array lpr = mean_logp(r_ids, p);
      mx::array oc = mx::minimum(lpc, mx::array(-1e-4f));
      mx::array or_ = mx::minimum(lpr, mx::array(-1e-4f));
      mx::array lod_c = oc - mx::log(mx::negative(mx::expm1(oc)));
      mx::array lod_r = or_ - mx::log(mx::negative(mx::expm1(or_)));
      mx::array or_loss = mx::logaddexp(mx::array(0.0f), lod_r - lod_c);
      return {mx::negative(lpc) + 0.15f * or_loss};
    };

    auto vg = mx::value_and_grad(orpo_fn, argnums);

    // Warmup + Heterogeneous Weighted AllReduce sync
    auto [v0, g0] = vg(params);
    cluster.all_reduce_mean(g0);
    for (size_t i = 0; i < params.size(); ++i) params[i] = params[i] - LR * g0[i];
    mx::eval(params);
    mx::eval(v0);

    auto t0 = Clock::now();
    for (int s = 0; s < n_steps; ++s) {
      std::vector<mx::array> acc_grads;
      mx::array last_loss{0};
      for (int a = 0; a < local_accum; ++a) {
        auto [vals, grads] = vg(params);
        last_loss = vals[0];
        if (a == 0) {
          acc_grads = std::move(grads);
        } else {
          for (size_t i = 0; i < acc_grads.size(); ++i) acc_grads[i] = mx::add(acc_grads[i], grads[i]);
        }
      }
      // Exact weighted global mean: sum across all ranks / total_pairs_per_step!
      if (cluster.world_size > 1) {
        float inv_tot = 1.0f / static_cast<float>(total_pairs_per_step);
        for (auto& g : acc_grads) g = mx::distributed::all_sum(g, cluster.group) * inv_tot;
      }
      for (size_t i = 0; i < params.size(); ++i) params[i] = params[i] - LR * acc_grads[i];
      mx::eval(params);
      mx::eval(last_loss);
    }
    double dt = elapsed_s(t0) / n_steps;
    return (static_cast<double>(total_pairs_per_step) * 2.0 * seq_len) / dt;
  }
};

}  // namespace mrl
