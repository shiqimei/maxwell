#pragma once
// Pure C++20 + libmlx + Custom .metal Fused Inference & In-Memory ORPO/STaR Training Engine.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "distributed.hpp"
#include "kernels.hpp"
#include "orpo_pairs.hpp"
#include "work.hpp"
#include "mlx/mlx.h"

namespace mrl {
namespace mx = mlx::core;

using Clock = std::chrono::steady_clock;
inline double elapsed_s(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct LinearWeight {
  bool is_q = false;
  int bits = 4;
  int group_size = 64;
  mx::array w{0};
  mx::array scales{0};
  mx::array biases{0};
  // Optional for frozen projections. Keep the packed weights for bandwidth-bound GEMV.
  std::optional<mx::array> dense_batch;

  void cache_for_batches() {
    if (is_q && !dense_batch)
      dense_batch = mx::dequantize(w, scales, biases, group_size, bits);
  }

  // Keep 100% original lossless BF16 in dense_batch (for rows >= min_dense) and attach a quantized
  // fast-path ONLY for small-batch memory-bandwidth-bound tail decode (rows < min_dense)!
  void attach_q_tail(int gsize = 128, int qbits = 4, int min_dense = 12) {
    if (is_q) return;
    dense_batch = w;
    auto q = mx::quantize(w, gsize, qbits);
    w = q[0];
    scales = q[1];
    biases = q[2];
    is_q = true;
    bits = qbits;
    group_size = gsize;
    dense_min_rows = min_dense;
  }

  static LinearWeight from_bf16(const mx::array& weight, bool quantize_q, int gsize = 64, int qbits = 4) {
    LinearWeight lw;
    lw.is_q = quantize_q;
    lw.bits = qbits;
    lw.group_size = gsize;
    if (quantize_q) {
      auto q = mx::quantize(weight, gsize, qbits);
      lw.w = q[0];
      lw.scales = q[1];
      lw.biases = q[2];
    } else {
      lw.w = weight;
    }
    return lw;
  }

  static constexpr int DENSE_MIN_ROWS = 64;
  int dense_min_rows = DENSE_MIN_ROWS;

  bool use_dense(size_t rows) const {
    return dense_batch && rows >= static_cast<size_t>(dense_min_rows);
  }

  size_t weight_bytes(size_t rows) const {
    if (!is_q) return w.nbytes();
    if (use_dense(rows)) return dense_batch->nbytes();
    return w.nbytes() + scales.nbytes() + biases.nbytes();
  }

  mx::array forward(const mx::array& x) const {
    if (is_q) {
      if (use_dense(x.size() / x.shape(-1)))
        return mx::matmul(x, mx::transpose(*dense_batch));
      return mx::quantized_matmul(x, w, scales, biases, /*transpose=*/true, group_size, bits);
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
  double flops_per_token = 0.0;
};

struct MiniCPM5Engine {
  static constexpr int N_LAYERS = 42;
  static constexpr int D_MODEL = 2048;
  static constexpr int LORA_RANK = 16;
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
  int q_bits = 4;
  int q4_group = 64;
  double active_weight_gb = 0.0;
  mx::array embed_w{0};
  mx::array final_norm{0};
  LinearWeight lm_head;
  std::optional<mx::array> train_head_fp32;
  std::vector<LayerWeights> layers;

  mx::fast::CustomKernelFunction swiglu_kernel;
  mx::fast::CustomKernelFunction res_rmsnorm_kernel;
  mx::fast::CustomKernelFunction spec_verify_kernel;
  mx::fast::CustomKernelFunction qkv_rope_kernel;
  // GQA-MMA: fold the 8 query heads that share a KV head into SDPA's query axis during batched decode,
  // padded to 9 rows so MLX dispatches the simdgroup-MMA (steel) attention kernel instead of the
  // latency-bound one-pass vector kernel (B=128: 17.6 -> 9.0 ms/step of SDPA, 90 -> 178 GB/s of KV).
  bool gqa_fold = true;
  int gqa_mma_min_batch = 2;
  int projection_batch = 0;

  MiniCPM5Engine(const std::string& safetensors_path, bool quantize_q4, int rank = 0, int group_size = 64, int bits = 4)
      : is_q4(quantize_q4),
        q_bits(bits),
        q4_group(group_size),
        swiglu_kernel(make_fused_swiglu_kernel()),
        res_rmsnorm_kernel(make_fused_res_rmsnorm_kernel()),
        spec_verify_kernel(make_spec_verify_kernel()),
        qkv_rope_kernel(make_fused_qkv_rope_kernel()) {
    auto t0 = Clock::now();
    auto [weights, meta] = mx::load_safetensors(safetensors_path);

    embed_w = weights.at("model.embed_tokens.weight");
    final_norm = weights.at("model.norm.weight");
    lm_head = LinearWeight::from_bf16(weights.at("lm_head.weight"), quantize_q4, q4_group, q_bits);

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
      L.w_qkv = LinearWeight::from_bf16(qkv, quantize_q4, q4_group, q_bits);
      L.w_o = LinearWeight::from_bf16(weights.at(p + "self_attn.o_proj.weight"), quantize_q4, q4_group, q_bits);

      mx::array gu = mx::concatenate(
          {weights.at(p + "mlp.gate_proj.weight"),
           weights.at(p + "mlp.up_proj.weight")},
          0);
      L.w_gate_up = LinearWeight::from_bf16(gu, quantize_q4, q4_group, q_bits);
      L.w_down = LinearWeight::from_bf16(weights.at(p + "mlp.down_proj.weight"), quantize_q4, q4_group, q_bits);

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
              << (quantize_q4 ? ("Q" + std::to_string(q_bits) + " g" + std::to_string(q4_group)) : "BF16") << ", "
              << std::fixed << std::setprecision(2) << active_weight_gb << " GB) in "
              << elapsed_s(t0) << "s\n"
              << std::flush;
  }

  // Materialize from the packed data only once. Keep the adapter trainable,
  // and reuse only frozen base matrices. These caches live with this model.
  void cache_batch_weights(bool full = false, bool include_head = true) {
    if (!is_q4) return;
    auto t0 = Clock::now();
    std::vector<mx::array> cached;
    size_t bytes = 0;
    auto prepare = [&](LinearWeight& projection) {
      if (projection.dense_batch) return;
      projection.cache_for_batches();
      cached.push_back(*projection.dense_batch);
      bytes += cached.back().nbytes();
    };
    for (auto& layer : layers) {
      prepare(layer.w_gate_up);
      if (full) {
        prepare(layer.w_qkv);
        prepare(layer.w_o);
        prepare(layer.w_down);
      }
    }
    if (full && include_head) prepare(lm_head);
    if (cached.empty()) return;
    mx::eval(cached);
    std::cout << "BF16 " << (full ? "training" : "gate/up") << " cache from Q"
              << q_bits << ": +" << bytes / (1024 * 1024)
              << " MiB in " << std::setprecision(3) << elapsed_s(t0) << "s\n" << std::flush;
  }

  void cache_gate_up() { cache_batch_weights(); }

  void cache_all_for_training() {
    if (!is_q4) return;
    cache_batch_weights(/*full=*/true, /*include_head=*/false);
    if (train_head_fp32) return;
    // The FP32 vocabulary projection uses FP32 scale and bias arithmetic.
    // Expanding in BF16 first would introduce another rounding step.
    train_head_fp32 = mx::dequantize(lm_head.w, mx::astype(lm_head.scales, mx::float32),
                                     mx::astype(lm_head.biases, mx::float32),
                                     lm_head.group_size, lm_head.bits);
    mx::eval(*train_head_fp32);
    std::cout << "FP32 training lm_head cache: +" << train_head_fp32->nbytes() / 1048576
              << " MiB\n" << std::flush;
  }

  void cache_decode_head() {
    if (!is_q4 || lm_head.dense_batch) return;
    auto t0 = Clock::now();
    lm_head.cache_for_batches();
    mx::eval(*lm_head.dense_batch);
    std::cout << "BF16 lm_head cache from Q" << q_bits << ": +"
              << lm_head.dense_batch->nbytes() / (1024 * 1024) << " MiB in "
              << std::setprecision(3) << elapsed_s(t0) << "s\n" << std::flush;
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
      const mx::array& q, const mx::array& k, const mx::array& v, float scale, const Str& mask_mode,
      bool force_fused = true, const std::optional<mx::array>& mask = std::nullopt) {
    if constexpr (requires { mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mask_mode, mask, std::nullopt, true); }) {
      int q_len = q.shape(2);
      int gqa = std::max(1, q.shape(1) / std::max(1, k.shape(1)));
      bool safe_fused = force_fused && !(q_len > 1 && q_len <= 8 && q_len * gqa > 32);
      return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, mask_mode, mask, std::nullopt, safe_fused);
    } else {
      return mx::fast::scaled_dot_product_attention(q, k, v, scale, mask_mode, mask);
    }
  }

  // In consecutive mode rows are successive positions of one request.
  // Keep each query's KV slice identical to a one-token decode, including
  // after a rejected suffix was written to the cache in an earlier round.
  template <bool Consecutive = false>
  mx::array decode_step(
      const mx::array& tok_ids,
      std::vector<mx::array>& k_cache,
      std::vector<mx::array>& v_cache,
      int pos) const {
    int B = tok_ids.shape(0);
    int next_pos = pos + (Consecutive ? B : 1);
    mx::array pos_arr = Consecutive ? mx::arange(pos, next_pos, 1, mx::int32)
                                    : mx::array({pos}, mx::int32);
    auto project = [](const LinearWeight& w, const mx::array& x) {
      if constexpr (Consecutive) {
        if (!w.is_q || w.bits != 4) throw std::invalid_argument("Lookup requires Q4 weights");
        return lookup_q4(x, w.w, w.scales, w.biases, w.group_size);
      }
      return w.forward(x);
    };
    // MLX can change the reduction order of the two 2048-output matrix
    // products at larger batch sizes. Tile just these projections so the
    // other products and attention still see the full batch.
    auto project_out = [&](const LinearWeight& w, const mx::array& x) {
      if constexpr (Consecutive) return project(w, x);
      if (projection_batch <= 0 || B <= projection_batch) return project(w, x);
      if (B % projection_batch || projection_batch < LinearWeight::DENSE_MIN_ROWS)
        throw std::invalid_argument("Invalid decode projection batch");
      auto pieces = mx::split(x, B / projection_batch, 0);
      for (auto& piece : pieces) piece = w.forward(piece);
      return mx::concatenate(pieces, 0);
    };
    mx::array x = mx::reshape(mx::take(embed_w, tok_ids, 0), {B, 1, D_MODEL});
    mx::array h = mx::fast::rms_norm(x, layers[0].in_norm, RMS_EPS);

    for (int i = 0; i < N_LAYERS; ++i) {
      const auto& L = layers[i];
      mx::array qkv = project(L.w_qkv, h);
      // 1-pass custom .metal fused QKV split + transpose + NeoX RoPE (-462 ops/token across 42L!)
      auto qkv_outs = qkv_rope_kernel(
          {qkv, pos_arr},
          {{B, N_HEADS, 1, HEAD_DIM}, {B, N_KV, 1, HEAD_DIM}, {B, N_KV, 1, HEAD_DIM}},
          {qkv.dtype(), qkv.dtype(), qkv.dtype()},
          {B * 20 * 64, 1, 1}, {256, 1, 1},
          {{"T", qkv.dtype()}}, std::nullopt, false, {});
      mx::array q = qkv_outs[0], k = qkv_outs[1], v = qkv_outs[2];

      if constexpr (Consecutive) {
        k = mx::transpose(k, {2, 1, 0, 3});
        v = mx::transpose(v, {2, 1, 0, 3});
      }
      int requests = Consecutive ? 1 : B;
      mx::Shape end{requests, N_KV, next_pos, HEAD_DIM};
      k_cache[i] = mx::slice_update(k_cache[i], k, {0, 0, pos, 0}, end);
      v_cache[i] = mx::slice_update(v_cache[i], v, {0, 0, pos, 0}, end);

      auto attend = [&](const mx::array& query, int until) {
        mx::Shape stop{requests, N_KV, until, HEAD_DIM};
        return sdpa_compat(query, mx::slice(k_cache[i], {0, 0, 0, 0}, stop),
                           mx::slice(v_cache[i], {0, 0, 0, 0}, stop), ATTN_SCALE, "");
      };
      auto o = [&]() {
        if constexpr (!Consecutive) {
          constexpr int G = N_HEADS / N_KV;
          if (gqa_fold && B >= gqa_mma_min_batch && next_pos > G) {
            // Rows 0..7 = the 8 query heads of KV group g (same decode position -> no mask), row 8 = zero
            // pad. The sliced (B, N_KV, G, HEAD_DIM) output is head-major, the same order as (B, N_HEADS, 1, HEAD_DIM).
            mx::array qf = mx::concatenate({mx::reshape(q, {B, N_KV, G, HEAD_DIM}),
                                            mx::zeros({B, N_KV, 1, HEAD_DIM}, q.dtype())}, 2);
            return mx::slice(attend(qf, next_pos), {0, 0, 0, 0}, {B, N_KV, G, HEAD_DIM});
          }
          return attend(q, next_pos);
        }
        std::vector<mx::array> rows;
        rows.reserve(B);
        for (int t = 0; t < B; ++t) {
          auto qt = mx::slice(q, {t, 0, 0, 0}, {t + 1, N_HEADS, 1, HEAD_DIM});
          rows.push_back(attend(qt, pos + t + 1));
        }
        return mx::concatenate(rows, 0);
      }();
      // Each row is (N_HEADS, 1, HEAD_DIM), including consecutive queries.
      mx::array attn_out = project_out(L.w_o, mx::reshape(o, {B, 1, Q_DIM}));

      auto [x1, h_mlp] = fused_res_rmsnorm(x, attn_out, L.post_norm);
      x = x1;

      mx::array mlp_out = project_out(L.w_down, fused_swiglu(project(L.w_gate_up, h_mlp)));
      const mx::array& next_w = (i + 1 < N_LAYERS) ? layers[i + 1].in_norm : final_norm;
      auto [x2, h_next] = fused_res_rmsnorm(x, mlp_out, next_w);
      x = x2;
      h = h_next;
    }
    return mx::argmax(mx::squeeze(project(lm_head, h), 1), -1);
  }

  ModelWork work() const {
    return {N_LAYERS, D_MODEL, D_FF, Q_DIM, KV_DIM, lm_head.w.shape(0)};
  }

  // One pass over the selected projections, norms and one embedding row per
  // sequence. Excludes activation and KV traffic, cache hits and re-reads.
  size_t decode_weight_bytes(int batch) const {
    size_t bytes = final_norm.nbytes() + lm_head.weight_bytes(batch)
                 + batch * (embed_w.nbytes() / embed_w.shape(0));
    for (const auto& layer : layers) {
      bytes += layer.in_norm.nbytes() + layer.post_norm.nbytes()
             + layer.w_qkv.weight_bytes(batch) + layer.w_o.weight_bytes(batch)
             + layer.w_gate_up.weight_bytes(batch) + layer.w_down.weight_bytes(batch);
    }
    return bytes;
  }

  BenchMetric bench_decode(int B, int prefill_len = 256, int decode_steps = 64) const {
    constexpr int warmup = 4;
    int max_len = prefill_len + decode_steps + warmup;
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
    for (int s = 0; s < warmup; ++s) tok = decode_step(tok, k_cache, v_cache, prefill_len + s);
    mx::eval(tok);

    auto t0 = Clock::now();
    std::vector<mx::array> q;
    q.reserve(8);
    for (int s = 0; s < decode_steps; ++s) {
      tok = decode_step(tok, k_cache, v_cache, prefill_len + warmup + s);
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
    double bw = decode_weight_bytes(B) / 1e9 / (ms / 1000.0);
    double mean_context = prefill_len + warmup + (decode_steps + 1) / 2.0;
    return {B, ms, tok_s, bw, work().decode_flops(mean_context)};
  }

  // The cost microbenchmark scores the whole chunk. For prefill only the
  // cached keys and values are needed, so skip the last block's tail and head.
  mx::array verify_chunk(
      const mx::array& chunk_ids,  // (1, L) int32
      std::vector<mx::array>& k_cache,
      std::vector<mx::array>& v_cache,
      int pos, bool prefill_only = false) const {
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

      if (prefill_only && i == N_LAYERS - 1) return k_cache[i];
      mx::array o = sdpa_compat(
          q,
          mx::slice(k_cache[i], {0, 0, 0, 0}, {1, N_KV, next_pos, HEAD_DIM}),
          mx::slice(v_cache[i], {0, 0, 0, 0}, {1, N_KV, next_pos, HEAD_DIM}),
          ATTN_SCALE, std::string("causal"), !prefill_only);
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
    double practical_tok_s = (0.75 * static_cast<double>(K + 1) * 1000.0) / cycle_ms;
    double prompt_lookup_tok_s = (0.80 * static_cast<double>(K + 1) * 1000.0) / verify_ms;  // zero-cost n-gram/prompt-lookup draft!

    std::cout << "[Rank " << rank << "] SpecDecode cost estimate (K=" << K << ", verify " << (K + 1) << " positions): "
              << "verify=" << std::fixed << std::setprecision(2) << verify_ms << " ms | "
              << "8L-draft(" << K << ")=" << draft_ms << " ms | "
              << "cycle=" << cycle_ms << " ms -> "
              << "PromptLookup(80%): " << std::setprecision(1) << prompt_lookup_tok_s << " tok/s | "
              << "8L-SelfSpec(75..100%): " << practical_tok_s << ".." << peak_tok_s << " tok/s\n"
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
      mx::array w_bf16 = mx::dequantize(layers[i].w_o.w, layers[i].w_o.scales, layers[i].w_o.biases, q4_group, q_bits);
      auto q = mx::quantize(mx::add(w_bf16, fake_delta), q4_group, q_bits);
      repacked.push_back(q[0]);
      repacked.push_back(q[1]);
      repacked.push_back(q[2]);
    }
    mx::eval(repacked);
    return elapsed_s(t0) * 1000.0;
  }

  // Compare every cached key/value and prediction with serial greedy decoding.
  // Use nonzero positions and both odd and even verification lengths.
  bool verify_lookup() const {
    if (!is_q4 || q_bits != 4) return true;
    std::vector<mx::array> keys, values;
    for (int i = 0; i < N_LAYERS; ++i) {
      mx::Shape shape{1, N_KV, 12, HEAD_DIM};
      keys.push_back(mx::zeros(shape, mx::bfloat16));
      values.push_back(mx::zeros(shape, mx::bfloat16));
    }
    auto serial_keys = keys, serial_values = values;
    int pos = 0;
    for (int n : {2, 3, 4}) {
      auto ids = mx::arange(27 + pos, 27 + pos + n, 1, mx::int32);
      std::vector<mx::array> expected;
      for (int j = 0; j < n; ++j)
        expected.push_back(decode_step(mx::slice(ids, {j}, {j + 1}), serial_keys, serial_values, pos + j));
      auto got = decode_step<true>(ids, keys, values, pos);
      auto same = mx::array_equal(got, mx::concatenate(expected, 0));
      for (int i = 0; i < N_LAYERS; ++i) {
        same = mx::logical_and(same, mx::array_equal(keys[i], serial_keys[i]));
        same = mx::logical_and(same, mx::array_equal(values[i], serial_values[i]));
      }
      if (!same.item<bool>()) return false;
      pos += n;
    }
    return true;
  }

  // Compare inference and training kernels with the corresponding MLX operations.
  bool verify_custom_kernels() const {
    mx::random::seed(42);
    // 1. fused_swiglu_metal vs reference silu(g)*u
    mx::array gu = mx::random::normal({4, 1, 2 * D_FF}, mx::bfloat16);
    mx::array s_our = fused_swiglu(gu);
    mx::array g_ref = mx::slice(gu, {0, 0, 0}, {4, 1, D_FF});
    mx::array u_ref = mx::slice(gu, {0, 0, D_FF}, {4, 1, 2 * D_FF});
    mx::array s_ref = mx::multiply(mx::multiply(g_ref, mx::sigmoid(g_ref)), u_ref);
    mx::array err_swi = mx::max(mx::abs(mx::subtract(mx::astype(s_our, mx::float32), mx::astype(s_ref, mx::float32))));

    // 2. fused_res_rmsnorm_metal vs reference x+d & fast::rms_norm
    mx::array x = mx::random::normal({4, 1, D_MODEL}, mx::bfloat16);
    mx::array d = mx::random::normal({4, 1, D_MODEL}, mx::bfloat16);
    mx::array w = mx::random::normal({D_MODEL}, mx::bfloat16);
    auto [xo, ho] = fused_res_rmsnorm(x, d, w);
    mx::array xr = mx::add(x, d);
    mx::array hr = mx::fast::rms_norm(xr, w, RMS_EPS);
    mx::array err_rms = mx::max(mx::abs(mx::subtract(mx::astype(ho, mx::float32), mx::astype(hr, mx::float32))));

    // 3. fused_qkv_rope_metal vs reference slice + transpose + fast::rope
    mx::array qkv = mx::random::normal({4, 1, Q_DIM + 2 * KV_DIM}, mx::bfloat16);
    mx::array pos_arr = mx::array({137}, mx::int32);
    auto qkv_o = qkv_rope_kernel(
        {qkv, pos_arr},
        {{4, N_HEADS, 1, HEAD_DIM}, {4, N_KV, 1, HEAD_DIM}, {4, N_KV, 1, HEAD_DIM}},
        {qkv.dtype(), qkv.dtype(), qkv.dtype()},
        {4 * 20 * 64, 1, 1}, {256, 1, 1},
        {{"T", qkv.dtype()}}, std::nullopt, false, {});
    mx::array qr = mx::fast::rope(mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {4, 1, Q_DIM}), {4, 1, N_HEADS, HEAD_DIM}), {0, 2, 1, 3}), HEAD_DIM, false, ROPE_BASE, 1.0f, 137);
    mx::array err_rope = mx::max(mx::abs(mx::subtract(mx::astype(qkv_o[0], mx::float32), mx::astype(qr, mx::float32))));

    // 4. spec_verify_metal exact token match test
    mx::array dr = mx::array({10, 20, 99, 40}, mx::int32);
    mx::array tg = mx::array({10, 20, 30, 40, 50}, mx::int32);
    auto sv = spec_verify_kernel({dr, tg}, {{1}, {1}}, {mx::int32, mx::int32}, {1, 1, 1}, {1, 1, 1}, {{"K", 4}}, std::nullopt, false, {});

    mx::eval({err_swi, err_rms, err_rope, sv[0], sv[1]});
    float e1 = err_swi.item<float>(), e2 = err_rms.item<float>(), e3 = err_rope.item<float>();
    int acc = sv[0].item<int>(), bon = sv[1].item<int>();
    // The trainable path preserves the reference rounding at each product.
    auto reference = [](const mx::array& packed) {
      auto parts = mx::split(packed, 2, -1);
      return (parts[0] * mx::sigmoid(parts[0])) * parts[1];
    };
    bool train_ok = true;
    for (auto dtype : {mx::bfloat16, mx::float16, mx::float32}) {
      auto packed = mx::random::normal({2, 3, 2 * D_FF}, dtype);
      auto dy = mx::random::normal({2, 3, D_FF}, dtype);
      auto [y, dgu] = mx::vjp(train_swiglu, packed, dy);
      auto [y_ref, dgu_ref] = mx::vjp(reference, packed, dy);
      auto match = mx::logical_and(mx::array_equal(y, y_ref), mx::array_equal(dgu, dgu_ref));
      train_ok &= match.item<bool>();
    }
    bool train_res_ok = true;
    {
      mx::array rx = mx::random::normal({2, 4, D_MODEL}, mx::float32);
      mx::array rd = mx::random::normal({2, 4, D_MODEL}, mx::bfloat16);
      mx::array rw = mx::random::normal({D_MODEL}, mx::bfloat16);
      mx::array dxo = mx::random::normal({2, 4, D_MODEL}, mx::float32);
      mx::array dho = mx::random::normal({2, 4, D_MODEL}, mx::bfloat16);
      auto ref_fn = [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        mx::array xo = mx::add(in[0], in[1]);
        mx::array ho = mx::astype(mx::fast::rms_norm(xo, in[2], RMS_EPS), mx::bfloat16);
        return {xo, ho};
      };
      auto our_fn = [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        auto [xo, ho] = train_res_rmsnorm_bf16(in[0], in[1], in[2]);
        return {xo, ho};
      };
      auto [yo, go] = mx::vjp(our_fn, {rx, rd, rw}, {dxo, dho});
      auto [yr, gr] = mx::vjp(ref_fn, {rx, rd, rw}, {dxo, dho});
      mx::array ef = mx::max(mx::abs(mx::subtract(mx::astype(yo[1], mx::float32), mx::astype(yr[1], mx::float32))));
      mx::array egx = mx::max(mx::abs(mx::subtract(go[0], gr[0])));
      mx::array egd = mx::max(mx::abs(mx::subtract(mx::astype(go[1], mx::float32), mx::astype(gr[1], mx::float32))));
      mx::eval({ef, egx, egd});
      train_res_ok = (ef.item<float>() < 0.05f) && (egx.item<float>() < 0.05f) && (egd.item<float>() < 0.05f);
    }
    bool lookup_ok = verify_lookup();
    bool ok = train_ok && train_res_ok && lookup_ok && (e1 < 0.05f) && (e2 < 0.05f) && (e3 < 0.05f) && (acc == 2) && (bon == 30);
    std::cout << "[Kernel Parity Audit] swiglu_err=" << e1 << " res_rmsnorm_err=" << e2
              << " train_swiglu_fwd_vjp=" << (train_ok ? "PASS" : "FAIL")
              << " train_res_rms_vjp=" << (train_res_ok ? "PASS" : "FAIL")
              << " lookup_kv=" << (!is_q4 || q_bits != 4 ? "n/a" : (lookup_ok ? "PASS" : "FAIL"))
              << " qkv_rope_err=" << e3 << " spec_verify=(acc=" << acc << ",bonus=" << bon
              << ") -> " << (ok ? "PASS" : "FAIL") << "\n" << std::flush;
    return ok;
  }

  // Both branches see their own full K/V sequence. With shared attention
  // only one branch issues queries for the common causal prefix. MLX aligns
  // a shorter query with the end of the key sequence for the causal mask.
  static mx::array orpo_attention(const mx::array& packed, const OrpoPairs& layout,
                                  bool share_attention, bool split_qkv = false) {
    int b = layout.pairs, p = layout.prompt, l = layout.length;
    auto heads = [](const mx::array& x, int count) {
      auto shaped = mx::reshape(x, {x.shape(0), x.shape(1), count, HEAD_DIM});
      return mx::transpose(shaped, {0, 2, 1, 3});
    };
    auto attention = [&](const mx::array& queries, const mx::array& keys, const mx::array& values) {
      int rows = queries.shape(1);
      auto q = mx::fast::rope(heads(queries, N_HEADS), HEAD_DIM, false, ROPE_BASE, 1.0f, l - rows);
      auto k = mx::fast::rope(heads(keys, N_KV), HEAD_DIM, false, ROPE_BASE, 1.0f, 0);
      auto y = sdpa_compat(q, k, heads(values, N_KV), ATTN_SCALE, std::string("causal"));
      return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {queries.shape(0), rows, Q_DIM});
    };
    auto attend = [&](const mx::array& queries, const mx::array& kv, int kv_start) {
      auto columns = [](const mx::array& x, int start, int width) {
        return mx::slice(x, {0, 0, start}, {x.shape(0), x.shape(1), start + width});
      };
      return attention(columns(queries, 0, Q_DIM), columns(kv, kv_start, KV_DIM),
                       columns(kv, kv_start + KV_DIM, KV_DIM));
    };
    if (!share_attention) {
      auto full = layout.expand_qkv(packed);
      return layout.compact_attention(attend(full, full, Q_DIM));
    }
    if (!layout.shared || packed.shape(1) != 2 * l - p)
      throw std::invalid_argument("Shared attention requires packed prompt pairs");
    if (split_qkv) {
      // Split disjoint columns and rows together. Autograd can concatenate
      // their gradients, adding only the two contributions to prompt K/V.
      auto parts = mx::split(packed, mx::Shape{Q_DIM, Q_DIM + KV_DIM}, 2);
      auto q = mx::split(parts[0], mx::Shape{l}, 1);
      auto k = mx::split(parts[1], mx::Shape{p, l}, 1);
      auto v = mx::split(parts[2], mx::Shape{p, l}, 1);
      auto branch = [&](int j) {
        return attention(q[j], mx::concatenate({k[0], k[j + 1]}, 1),
                         mx::concatenate({v[0], v[j + 1]}, 1));
      };
      return mx::concatenate({branch(0), branch(1)}, 1);
    }
    constexpr int width = Q_DIM + 2 * KV_DIM;
    auto chosen = mx::slice(packed, {0, 0, 0}, {b, l, width});
    auto rejected = mx::slice(packed, {0, l, 0}, {b, 2 * l - p, width});
    // Slice off the wide Q columns once. Backprop can sum the two K/V
    // contributions without padding each one to the full QKV width.
    auto kv = mx::slice(packed, {0, 0, Q_DIM}, {b, 2 * l - p, width});
    auto chosen_kv = mx::slice(kv, {0, 0, 0}, {b, l, 2 * KV_DIM});
    auto rejected_kv = mx::concatenate(
        {mx::slice(kv, {0, 0, 0}, {b, p, 2 * KV_DIM}),
         mx::slice(kv, {0, l, 0}, {b, 2 * l - p, 2 * KV_DIM})}, 1);
    return mx::concatenate({attend(chosen, chosen_kv, 0), attend(rejected, rejected_kv, 0)}, 1);
  }

  double bench_distributed_orpo(
      const ClusterContext& cluster, int seq_len = 512, int n_steps = 4, int lora_start = 16,
      PromptMode mode = PromptMode::independent, std::vector<OrpoStep>* audit = nullptr) const {
    return bench_distributed_orpo(cluster, seq_len, n_steps, lora_start, OrpoOptions{mode}, audit);
  }

  double bench_distributed_orpo(
      const ClusterContext& cluster, int seq_len, int n_steps, int lora_start,
      OrpoOptions opts, std::vector<OrpoStep>* audit = nullptr) const {
    // Metal grid widths for the frozen SwiGLU dispatch are signed ints.
    if (seq_len < 3 || opts.rank0_pairs < 1 ||
        opts.rank0_pairs > std::numeric_limits<int>::max() / (2LL * (seq_len - 1) * D_FF))
      throw std::invalid_argument("invalid sequence length or pair count for the Metal grid");
    const auto mode = opts.prompts;
    if (opts.share_attention && mode != PromptMode::shared)
      throw std::invalid_argument("Shared attention requires matching prompts");
    if (opts.compact_tail && !opts.share_attention)
      throw std::invalid_argument("A compact tail requires shared attention");
    const int R = LORA_RANK;
    const float LORA_SCALE = 2.0f / static_cast<float>(R);
    const float LR = 1.5e-5f;
    const int local_pairs = (cluster.world_size > 1 && cluster.rank == 0) ? opts.rank0_pairs : 1;
    const int B_train = local_pairs * 2;
    const int total_pairs_per_step = static_cast<int>(cluster.all_sum_scalar(static_cast<double>(local_pairs)));
    const int prompt_len = seq_len / 2;
    const int active_layers = N_LAYERS - lora_start;

    mx::random::seed(opts.seed);
    std::vector<mx::array> params;
    std::vector<int> argnums;
    params.reserve(active_layers * 2);
    for (int i = 0; i < active_layers; ++i) {
      params.push_back(mx::random::normal({D_MODEL, R}, mx::bfloat16) * 0.01f);
      params.push_back(mx::zeros({R, D_MODEL}, opts.bf16_blocks ? mx::float32 : mx::bfloat16));
      if (opts.bf16_blocks) params[2 * i] = mx::astype(params[2 * i], mx::float32);
      argnums.push_back(2 * i);
      argnums.push_back(2 * i + 1);
    }
    mx::eval(params);

    mx::random::seed(opts.seed + cluster.rank * 997);
    mx::array batch_ids = mx::random::randint(10, 5000, {B_train, seq_len}, mx::int32);
    // Only the synthetic generator creates matching prompts. The packing
    // code below validates its inputs and never edits a provided example.
    if (mode != PromptMode::independent) {
      auto prompts = mx::slice(batch_ids, {0, 0}, {local_pairs, prompt_len});
      batch_ids = mx::slice_update(batch_ids, prompts, {local_pairs, 0}, {B_train, prompt_len});
    }
    mx::eval(batch_ids);

    int L = seq_len - 1;
    OrpoPairs layout{local_pairs, L, prompt_len, mode == PromptMode::shared};
    mx::array inp = layout.inputs(batch_ids);
    mx::array tgt_asst = mx::slice(batch_ids, {0, prompt_len + 1}, {B_train, L + 1});

    // Helper: run frozen prefix L00..L{lora_start-1} completely OUTSIDE autograd using custom .metal fused kernels!
    auto run_frozen_prefix = [&]() -> mx::array {
      mx::array x = mx::take(embed_w, inp, 0);
      if (lora_start <= 0) return x;
      mx::array h = mx::fast::rms_norm(x, layers[0].in_norm, RMS_EPS);
      for (int i = 0; i < lora_start; ++i) {
        const auto& LW = layers[i];
        auto o = orpo_attention(LW.w_qkv.forward(h), layout, opts.share_attention, opts.compact_tail);
        mx::array attn_out = LW.w_o.forward(o);
        auto [x1, h_mlp] = fused_res_rmsnorm(x, attn_out, LW.post_norm);
        x = x1;
        mx::array mlp_out = LW.w_down.forward(fused_swiglu(LW.w_gate_up.forward(h_mlp)));
        if (i + 1 < lora_start) {
          auto [x2, h_next] = fused_res_rmsnorm(x, mlp_out, layers[i + 1].in_norm);
          x = x2;
          h = h_next;
        } else {
          x = mx::add(x, mlp_out);
        }
      }
      return x;
    };

    // Differentiable ORPO tail: ONLY traces layers [lora_start .. N_LAYERS-1]!
    auto tail_orpo_fn = [&](const mx::array& x_prefix, const std::vector<mx::array>& p) -> std::vector<mx::array> {
      mx::array x = x_prefix;
      mx::array h = opts.bf16_blocks
          ? mx::astype(mx::fast::rms_norm(x, layers[lora_start].in_norm, RMS_EPS), mx::bfloat16)
          : mx::fast::rms_norm(x, layers[lora_start].in_norm, RMS_EPS);
      for (int i = lora_start; i < N_LAYERS; ++i) {
        const auto& LW = layers[i];
        int pi = i - lora_start;
        auto o = orpo_attention(LW.w_qkv.forward(h), layout, opts.share_attention, opts.compact_tail);
        mx::array lora_delta = mx::matmul(mx::matmul(o, p[2 * pi]), p[2 * pi + 1]) * LORA_SCALE;
        mx::array attn_delta = mx::add(LW.w_o.forward(o), lora_delta);

        // After the last attention no answer depends on another row. Keep
        // the LoRA reduction shape intact, then run the MLP on scored rows.
        if (opts.compact_tail && i + 1 == N_LAYERS) {
          x = layout.answers(x);
          attn_delta = layout.answers(attn_delta);
        }
        mx::array h2{0};
        if (opts.bf16_blocks) {
          auto [x1, hn] = train_res_rmsnorm_bf16(x, attn_delta, LW.post_norm);
          x = x1;
          h2 = hn;
        } else {
          x = mx::add(x, attn_delta);
          h2 = mx::fast::rms_norm(x, LW.post_norm, RMS_EPS);
        }

        mx::array gu = LW.w_gate_up.forward(h2);
        mx::array mlp_delta = LW.w_down.forward(train_swiglu(gu));
        if (i + 1 < N_LAYERS) {
          if (opts.bf16_blocks) {
            auto [x2, h_next] = train_res_rmsnorm_bf16(x, mlp_delta, layers[i + 1].in_norm);
            x = x2;
            h = h_next;
          } else {
            x = mx::add(x, mlp_delta);
            h = mx::fast::rms_norm(x, layers[i + 1].in_norm, RMS_EPS);
          }
        } else {
          x = mx::add(x, mlp_delta);
        }
      }
      mx::array x_asst = opts.compact_tail ? x : layout.answers(x);
      auto normalized = mx::fast::rms_norm(x_asst, final_norm, RMS_EPS);
      mx::array logits{0};
      if (opts.bf16_head) {
        auto h_bf16 = mx::astype(normalized, mx::bfloat16);
        logits = lm_head.forward(h_bf16);
      } else if (train_head_fp32 && normalized.dtype() == mx::float32) {
        logits = mx::matmul(normalized, mx::transpose(*train_head_fp32));
      } else {
        logits = lm_head.forward(normalized);
      }
      mx::array ce = mx::fast::cross_entropy(logits, tgt_asst);
      mx::array mean_lp = mx::negative(mx::mean(ce, 1));

      if (opts.use_rloo) {
        // Stage 2 Online RLOO (Leave-One-Out REINFORCE / GRPO group-advantage objective):
        // Given verifiable rollout rewards r (B_train,), compute exact LOO advantage A_i = R_i - mean_{j!=i}(R_j).
        std::vector<float> r_host(B_train);
        for (int b = 0; b < B_train; ++b) r_host[b] = (b < local_pairs) ? 1.0f : -0.3f;
        mx::array rewards = mx::array(r_host.data(), {B_train}, mx::float32);
        mx::array r_sum = mx::sum(rewards);
        mx::array loo_mean = (r_sum - rewards) / static_cast<float>(std::max(1, B_train - 1));
        mx::array adv = mx::stop_gradient(rewards - loo_mean);
        return {mx::sum(mx::negative(mx::multiply(adv, mean_lp)))};
      }

      mx::array lpc = mx::slice(mean_lp, {0}, {local_pairs});
      mx::array lpr = mx::slice(mean_lp, {local_pairs}, {B_train});
      mx::array oc = mx::minimum(lpc, mx::array(-1e-4f));
      mx::array or_ = mx::minimum(lpr, mx::array(-1e-4f));
      mx::array lod_c = oc - mx::log(mx::negative(mx::expm1(oc)));
      mx::array lod_r = or_ - mx::log(mx::negative(mx::expm1(or_)));
      mx::array or_loss = mx::logaddexp(mx::array(0.0f), lod_r - lod_c);
      return {mx::sum(mx::negative(lpc) + 0.15f * or_loss)};
    };

    float inv_tot = 1.0f / static_cast<float>(total_pairs_per_step);

    // Warmup (includes full frozen prefix + autograd tail + coalesced all_sum!)
    {
      mx::array xp = run_frozen_prefix();
      mx::eval(xp);
      auto vg = mx::value_and_grad([&](const std::vector<mx::array>& p) { return tail_orpo_fn(xp, p); }, argnums);
      auto [v0, g0] = vg(params);
      cluster.all_reduce_coalesced(g0, inv_tot);
      for (size_t i = 0; i < params.size(); ++i) params[i] = params[i] - LR * g0[i];
      mx::eval(params);
      mx::eval(v0);
    }

    // Timed end-to-end steps (EVERY step runs full L00..L41 forward + L{lora_start}..L41 backward + coalesced all_sum!)
    auto t0 = Clock::now();
    for (int s = 0; s < n_steps; ++s) {
      mx::array xp = run_frozen_prefix();
      mx::eval(xp);  // Flushes prefix command buffer -> zero watchdog risk + frees prefix activations!
      auto vg = mx::value_and_grad([&](const std::vector<mx::array>& p) { return tail_orpo_fn(xp, p); }, argnums);
      auto [vals, grads] = vg(params);
      // The next frozen prefix is independent of this update. Its trainable
      // tail consumes the updated parameters and waits on the collective.
      // Always finish the last update before stopping the benchmark clock.
      bool overlap = opts.overlap_reduce && cluster.world_size > 1 &&
                     lora_start > 0 && s + 1 < n_steps;
      cluster.all_reduce_coalesced(grads, inv_tot, overlap);
      for (size_t i = 0; i < params.size(); ++i) params[i] = params[i] - LR * grads[i];
      if (!overlap) mx::eval(params);
      mx::eval(vals);
      if (audit) audit->push_back({vals[0], grads, params});
    }
    double dt = elapsed_s(t0) / n_steps;
    return (static_cast<double>(total_pairs_per_step) * 2.0 * seq_len) / dt;
  }
};

}  // namespace mrl
