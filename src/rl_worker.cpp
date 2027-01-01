// Pure C++20 + libmlx + Custom .metal Persistent RL Worker (`metal_rl_worker`)
// Exposes high-throughput batched GPU generation + in-memory C++20 ORPO & RLOO LoRA updates
// over lightweight stdin/stdout token-ID RPC (zero weight reload, zero Python on GPU hot path!).
//
// Commands (line-based protocol):
//   GEN <B> <max_new> <t0> ... <t_{B-1}>    + B lines of space-separated prompt token IDs
//   ORPO <lr> <beta> <c_prompt> <r_prompt>  + 2 lines (chosen_ids, rejected_ids)
//   RLOO <lr> <adv> <prompt_len>            + 1 line (seq_ids)
//   MERGE                                   (hot-merges current LoRA into BF16 w_o cache for 0-overhead decode!)
//   QUIT

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"

namespace mx = mlx::core;

static std::vector<int> read_int_line() {
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty()) break;
  }
  std::istringstream iss(line);
  std::vector<int> out;
  int v;
  while (iss >> v) out.push_back(v);
  return out;
}

struct RLWorker {
  static constexpr int LORA_START = 16;
  static constexpr int LORA_RANK = 16;
  static constexpr float LORA_SCALE = 2.0f / static_cast<float>(LORA_RANK);
  static constexpr int EOS1 = 1;
  static constexpr int EOS2 = 130073;
  static constexpr int PAD_ID = 1;

  mrl::MiniCPM5Engine eng;
  int active_layers = mrl::MiniCPM5Engine::N_LAYERS - LORA_START;

  // Trainable FP32 LoRA parameters on W_o for reasoning-hub layers L16..41
  std::vector<mx::array> params;
  std::vector<mx::array> adam_m;
  std::vector<mx::array> adam_v;
  std::vector<int> argnums;
  int opt_step = 0;

  // Cached clean BF16 base W_o for L16..41 so we can hot-merge LoRA in <2 ms before batched rollouts!
  std::vector<mx::array> base_wo_bf16;

  explicit RLWorker(const std::string& model_path)
      : eng(model_path, /*quantize_q4=*/true, /*rank=*/0, /*group_size=*/128, /*bits=*/4) {
    // Cache BF16 weights for fast batched decode + fast ORPO/RLOO training!
    eng.cache_batch_weights(/*full=*/true, /*include_head=*/true);

    mx::random::seed(20270171);
    params.reserve(active_layers * 2);
    adam_m.reserve(active_layers * 2);
    adam_v.reserve(active_layers * 2);
    base_wo_bf16.reserve(active_layers);

    for (int i = 0; i < active_layers; ++i) {
      mx::array A = mx::astype(mx::random::normal({mrl::MiniCPM5Engine::D_MODEL, LORA_RANK}, mx::bfloat16) * 0.01f, mx::float32);
      mx::array B = mx::zeros({LORA_RANK, mrl::MiniCPM5Engine::D_MODEL}, mx::float32);
      params.push_back(A);
      params.push_back(B);
      adam_m.push_back(mx::zeros_like(A));
      adam_m.push_back(mx::zeros_like(B));
      adam_v.push_back(mx::zeros_like(A));
      adam_v.push_back(mx::zeros_like(B));
      argnums.push_back(2 * i);
      argnums.push_back(2 * i + 1);
      base_wo_bf16.push_back(*eng.layers[LORA_START + i].w_o.dense_batch);
    }
    mx::eval(params);
    mx::eval(adam_m);
    mx::eval(adam_v);
    mx::eval(base_wo_bf16);
  }

  // Hot-merge current LoRA deltas into BOTH Q4 (B=1) and BF16 dense_batch (B>=64) W_o weights (~10 ms)!
  void sync_lora_to_inference() {
    std::vector<mx::array> to_eval;
    to_eval.reserve(active_layers * 4);
    for (int i = 0; i < active_layers; ++i) {
      int li = LORA_START + i;
      // delta: (D_MODEL, D_MODEL) = (A @ B)^T * scale (since W_o is stored transposed as (out, in))
      mx::array delta = mx::astype(mx::transpose(mx::matmul(params[2 * i], params[2 * i + 1]) * LORA_SCALE), mx::bfloat16);
      mx::array w_eff = mx::add(base_wo_bf16[i], delta);
      eng.layers[li].w_o.dense_batch = w_eff;
      auto q = mx::quantize(w_eff, eng.q4_group, eng.q_bits);
      eng.layers[li].w_o.w = q[0];
      eng.layers[li].w_o.scales = q[1];
      eng.layers[li].w_o.biases = q[2];
      to_eval.insert(to_eval.end(), {w_eff, q[0], q[1], q[2]});
    }
    mx::eval(to_eval);
  }

  // High-throughput left-padded batched prefill + custom .metal decode with per-slot temperature sampling!
  std::vector<std::vector<int>> generate_batch(
      const std::vector<std::vector<int>>& prompts, int max_new, const std::vector<float>& temps) {
    const int B = static_cast<int>(prompts.size());
    int max_p = 0;
    for (const auto& p : prompts) max_p = std::max(max_p, static_cast<int>(p.size()));
    int max_len = max_p + max_new + 4;

    // Left-pad prompts and build validity mask (B, 1, 1, max_len)
    std::vector<int> flat_ids(B * max_p, PAD_ID);
    std::vector<int> pad_lens(B, 0);
    for (int b = 0; b < B; ++b) {
      int plen = static_cast<int>(prompts[b].size());
      int pad = max_p - plen;
      pad_lens[b] = pad;
      std::copy(prompts[b].begin(), prompts[b].end(), flat_ids.begin() + b * max_p + pad);
    }

    mx::array inp = mx::array(flat_ids.data(), {B, max_p}, mx::int32);
    mx::array pad_1d = mx::array(pad_lens.data(), {B}, mx::int32);
    mx::array pref_rope_off = mx::negative(pad_1d);             // Per-slot RoPE offset so token 0 is ALWAYS pos 0!
    mx::array pad_arr = mx::reshape(pad_1d, {B, 1, 1, 1});
    mx::array k_full = mx::reshape(mx::arange(0, max_len, mx::int32), {1, 1, 1, max_len});
    mx::array valid_mask = mx::greater_equal(k_full, pad_arr);  // (B, 1, 1, max_len) bool

    // Prefill attention mask (B, 1, max_p, max_p)
    mx::array q_idx = mx::reshape(mx::arange(0, max_p, mx::int32), {1, 1, max_p, 1});
    mx::array k_idx = mx::reshape(mx::arange(0, max_p, mx::int32), {1, 1, 1, max_p});
    mx::array pref_ok = mx::logical_and(mx::less_equal(k_idx, q_idx), mx::greater_equal(k_idx, pad_arr));
    mx::array pref_mask = mx::where(pref_ok, mx::array(0.0f, mx::bfloat16), mx::array(-1e9f, mx::bfloat16));

    // Pre-allocate static KV caches
    std::vector<mx::array> k_cache, v_cache;
    k_cache.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    v_cache.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      k_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
      v_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
    }

    // Batched prefill forward pass
    mx::array x = mx::take(eng.embed_w, inp, 0);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      const auto& L = eng.layers[i];
      mx::array h = mx::fast::rms_norm(x, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
      mx::array qkv = L.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {B, max_p, mrl::MiniCPM5Engine::Q_DIM}), {B, max_p, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {B, max_p, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {B, max_p, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {B, max_p, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {B, max_p, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, pref_rope_off);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, pref_rope_off);
      k_cache[i] = mx::slice_update(k_cache[i], k, {0, 0, 0, 0}, {B, mrl::MiniCPM5Engine::N_KV, max_p, mrl::MiniCPM5Engine::HEAD_DIM});
      v_cache[i] = mx::slice_update(v_cache[i], v, {0, 0, 0, 0}, {B, mrl::MiniCPM5Engine::N_KV, max_p, mrl::MiniCPM5Engine::HEAD_DIM});
      mx::array o = eng.sdpa_compat(q, k, v, eng.ATTN_SCALE, "", true, pref_mask);
      o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {B, max_p, mrl::MiniCPM5Engine::Q_DIM});
      x = mx::add(x, L.w_o.forward(o));
      mx::array h2 = mx::fast::rms_norm(x, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
      x = mx::add(x, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
    }
    mx::array h_last = mx::fast::rms_norm(mx::slice(x, {0, max_p - 1, 0}, {B, max_p, mrl::MiniCPM5Engine::D_MODEL}), eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
    mx::array logits0 = mx::squeeze(eng.lm_head.forward(h_last), 1);

    std::vector<float> inv_t(B);
    for (int b = 0; b < B; ++b) inv_t[b] = (temps[b] <= 1e-5f) ? 0.0f : (1.0f / temps[b]);
    const bool all_greedy = std::all_of(inv_t.begin(), inv_t.end(), [](float t) { return t == 0; });
    mx::array inv_temps = mx::array(inv_t.data(), {B}, mx::float32);

    auto sample_tok = [&](const mx::array& lg, int cur_b) -> mx::array {
      mx::array greedy = mx::astype(mx::argmax(lg, -1), mx::int32);
      mx::array scaled = mx::multiply(mx::astype(lg, mx::float32), mx::reshape(inv_temps, {cur_b, 1}));
      mx::array samp = mx::astype(mx::random::categorical(scaled), mx::int32);
      if (all_greedy) return greedy;
      return mx::where(mx::greater(inv_temps, mx::array(0.0f)), samp, greedy);
    };

    mx::array cur_tok = sample_tok(logits0, B);
    mx::eval(cur_tok);
    mx::eval(k_cache);
    mx::eval(v_cache);

    std::vector<std::vector<int>> outs(B);
    std::vector<int> active_orig(B);
    for (int b = 0; b < B; ++b) active_orig[b] = b;
    std::vector<bool> done(B, false);
    {
      const int* ptr = cur_tok.data<int>();
      for (int b = 0; b < B; ++b) {
        if (ptr[b] == EOS1 || ptr[b] == EOS2) done[b] = true;
        else outs[b].push_back(ptr[b]);
      }
    }

    // Batched decode loop with 8-step async GPU pipelining + Active-Slot Compaction (zero EOS tail waste!)
    constexpr int SYNC_EVERY = 8;
    std::vector<mx::array> pending;
    pending.reserve(SYNC_EVERY);
    bool has_padding = (*std::max_element(pad_lens.begin(), pad_lens.end()) > 0);
    int cur_B = B;

    for (int step = 1; step < max_new; ++step) {
      if (std::all_of(done.begin(), done.end(), [](bool d) { return d; })) break;
      int pos = max_p + step - 1;
      int next_pos = pos + 1;
      mx::array dec_rope_off = mx::subtract(mx::full({cur_B}, pos, mx::int32), pad_1d);
      mx::array xd = mx::reshape(mx::take(eng.embed_w, cur_tok, 0), {cur_B, 1, mrl::MiniCPM5Engine::D_MODEL});
      mx::array hd = mx::fast::rms_norm(xd, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);

      std::optional<mx::array> dec_mask = std::nullopt;
      if (has_padding) {
        mx::array kv = mx::slice(valid_mask, {0, 0, 0, 0}, {cur_B, 1, 1, next_pos});
        dec_mask = mx::where(kv, mx::array(0.0f, mx::bfloat16), mx::array(-1e9f, mx::bfloat16));
      }

      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        const auto& L = eng.layers[i];
        mx::array qkv = L.w_qkv.forward(hd);
        mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM}), {cur_B, 1, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {cur_B, 1, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {cur_B, 1, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, dec_rope_off);
        k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, dec_rope_off);
        k_cache[i] = mx::slice_update(k_cache[i], k, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        v_cache[i] = mx::slice_update(v_cache[i], v, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});

        mx::array o = eng.sdpa_compat(
            q,
            mx::slice(k_cache[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
            mx::slice(v_cache[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
            eng.ATTN_SCALE, "", true, dec_mask);
        mx::array attn_out = L.w_o.forward(mx::reshape(o, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM}));
        auto [x1, h_mlp] = eng.fused_res_rmsnorm(xd, attn_out, L.post_norm);
        xd = x1;
        mx::array mlp_out = L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h_mlp)));
        const mx::array& nw = (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) ? eng.layers[i + 1].in_norm : eng.final_norm;
        auto [x2, h_next] = eng.fused_res_rmsnorm(xd, mlp_out, nw);
        xd = x2;
        hd = h_next;
      }
      cur_tok = sample_tok(mx::squeeze(eng.lm_head.forward(hd), 1), cur_B);
      pending.push_back(cur_tok);

      if (static_cast<int>(pending.size()) >= SYNC_EVERY || step == max_new - 1) {
        mx::eval(pending);
        for (const auto& pt : pending) {
          const int* ptr = pt.data<int>();
          for (int b = 0; b < cur_B; ++b) {
            int orig = active_orig[b];
            if (!done[orig]) {
              if (ptr[b] == EOS1 || ptr[b] == EOS2) done[orig] = true;
              else outs[orig].push_back(ptr[b]);
            }
          }
        }
        pending.clear();

        // Active-Slot Compaction: evict finished EOS rows whenever >= 25% of current batch is done!
        std::vector<int> keep_local, next_orig;
        keep_local.reserve(cur_B);
        next_orig.reserve(cur_B);
        for (int b = 0; b < cur_B; ++b) {
          if (!done[active_orig[b]]) {
            keep_local.push_back(b);
            next_orig.push_back(active_orig[b]);
          }
        }
        int n_alive = static_cast<int>(keep_local.size());
        if (n_alive == 0) break;
        if (n_alive < cur_B && (cur_B - n_alive >= std::max(2, cur_B / 4))) {
          mx::array keep_idx = mx::array(keep_local.data(), {n_alive}, mx::int32);
          cur_tok = mx::take(cur_tok, keep_idx, 0);
          pad_1d = mx::take(pad_1d, keep_idx, 0);
          valid_mask = mx::take(valid_mask, keep_idx, 0);
          inv_temps = mx::take(inv_temps, keep_idx, 0);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            k_cache[i] = mx::take(k_cache[i], keep_idx, 0);
            v_cache[i] = mx::take(v_cache[i], keep_idx, 0);
          }
          mx::eval({cur_tok, pad_1d, valid_mask, inv_temps});
          mx::eval(k_cache);
          mx::eval(v_cache);
          cur_B = n_alive;
          active_orig = std::move(next_orig);
        }
      }
    }
    return outs;
  }

  // Exact frozen prefix L00..15 + differentiable tail L16..41 mean assistant logp!
  mx::array run_prefix(const mx::array& inp_1d) {
    int L = inp_1d.shape(0);
    mx::array x = mx::reshape(mx::take(eng.embed_w, inp_1d, 0), {1, L, mrl::MiniCPM5Engine::D_MODEL});
    mx::array h = mx::fast::rms_norm(x, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
    for (int i = 0; i < LORA_START; ++i) {
      const auto& LW = eng.layers[i];
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, L, mrl::MiniCPM5Engine::Q_DIM}), {1, L, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {1, L, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {1, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {1, L, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {1, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      mx::array o = mrl::MiniCPM5Engine::sdpa_compat(q, k, v, mrl::MiniCPM5Engine::ATTN_SCALE, std::string("causal"));
      mx::array attn_out = LW.w_o.forward(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, L, mrl::MiniCPM5Engine::Q_DIM}));
      auto [x1, h_mlp] = eng.fused_res_rmsnorm(x, attn_out, LW.post_norm);
      x = x1;
      mx::array mlp_out = LW.w_down.forward(eng.fused_swiglu(LW.w_gate_up.forward(h_mlp)));
      if (i + 1 < LORA_START) {
        auto [x2, h_next] = eng.fused_res_rmsnorm(x, mlp_out, eng.layers[i + 1].in_norm);
        x = x2;
        h = h_next;
      } else {
        x = mx::add(x, mlp_out);
      }
    }
    return x;
  }

  mx::array tail_mean_logp(const mx::array& xp, const mx::array& tgt_asst, int prompt_len, const std::vector<mx::array>& p) {
    int L = xp.shape(1);
    mx::array x = xp;
    mx::array h = mx::astype(mx::fast::rms_norm(x, eng.layers[LORA_START].in_norm, mrl::MiniCPM5Engine::RMS_EPS), mx::bfloat16);
    for (int i = LORA_START; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      const auto& LW = eng.layers[i];
      int pi = i - LORA_START;
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, L, mrl::MiniCPM5Engine::Q_DIM}), {1, L, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {1, L, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {1, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {1, L, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {1, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      mx::array o = mrl::MiniCPM5Engine::sdpa_compat(q, k, v, mrl::MiniCPM5Engine::ATTN_SCALE, std::string("causal"));
      o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, L, mrl::MiniCPM5Engine::Q_DIM});
      mx::array base_o = mx::matmul(o, mx::transpose(base_wo_bf16[pi]));
      mx::array lora_d = mx::matmul(mx::matmul(o, p[2 * pi]), p[2 * pi + 1]) * LORA_SCALE;
      auto [x1, h2] = mrl::train_res_rmsnorm_bf16(x, mx::add(base_o, lora_d), LW.post_norm);
      x = x1;
      mx::array mlp_d = LW.w_down.forward(mrl::train_swiglu(LW.w_gate_up.forward(h2)));
      if (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) {
        auto [x2, hn] = mrl::train_res_rmsnorm_bf16(x, mlp_d, eng.layers[i + 1].in_norm);
        x = x2;
        h = hn;
      } else {
        x = mx::add(x, mlp_d);
      }
    }
    mx::array x_asst = mx::slice(x, {0, prompt_len, 0}, {1, L, mrl::MiniCPM5Engine::D_MODEL});
    mx::array h_asst = mx::astype(mx::fast::rms_norm(x_asst, eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS), mx::bfloat16);
    mx::array logits = mx::squeeze(eng.lm_head.forward(h_asst), 0);
    return mx::negative(mx::mean(mx::fast::cross_entropy(logits, tgt_asst)));
  }

  void adamw_step(const std::vector<mx::array>& grads, float lr) {
    opt_step++;
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.01f;
    float bc1 = 1.0f - std::pow(b1, opt_step);
    float bc2 = 1.0f - std::pow(b2, opt_step);
    for (size_t i = 0; i < params.size(); ++i) {
      adam_m[i] = b1 * adam_m[i] + (1.0f - b1) * grads[i];
      adam_v[i] = b2 * adam_v[i] + (1.0f - b2) * mx::multiply(grads[i], grads[i]);
      mx::array mh = adam_m[i] / bc1;
      mx::array vh = adam_v[i] / bc2;
      params[i] = params[i] * (1.0f - lr * wd) - lr * mh / (mx::sqrt(vh) + eps);
    }
    mx::eval(params);
    mx::eval(adam_m);
    mx::eval(adam_v);
  }

  float step_orpo(const std::vector<int>& c_vec, int c_prompt, const std::vector<int>& r_vec, int r_prompt, float lr, float beta) {
    int cl = static_cast<int>(c_vec.size()) - 1;
    int rl = static_cast<int>(r_vec.size()) - 1;
    c_prompt = std::min(c_prompt, cl - 1);
    r_prompt = std::min(r_prompt, rl - 1);
    mx::array c_inp = mx::array(c_vec.data(), {cl}, mx::int32);
    mx::array c_tgt = mx::array(c_vec.data() + c_prompt + 1, {cl - c_prompt}, mx::int32);
    mx::array r_inp = mx::array(r_vec.data(), {rl}, mx::int32);
    mx::array r_tgt = mx::array(r_vec.data() + r_prompt + 1, {rl - r_prompt}, mx::int32);
    mx::array xpc = run_prefix(c_inp);
    mx::array xpr = run_prefix(r_inp);
    mx::eval({xpc, xpr});

    auto vg = mx::value_and_grad([&](const std::vector<mx::array>& p) -> std::vector<mx::array> {
      mx::array lpc = tail_mean_logp(xpc, c_tgt, c_prompt, p);
      mx::array lpr = tail_mean_logp(xpr, r_tgt, r_prompt, p);
      mx::array oc = mx::minimum(lpc, mx::array(-1e-4f));
      mx::array or_ = mx::minimum(lpr, mx::array(-1e-4f));
      mx::array lod_c = oc - mx::log(mx::negative(mx::expm1(oc)));
      mx::array lod_r = or_ - mx::log(mx::negative(mx::expm1(or_)));
      mx::array or_loss = mx::logaddexp(mx::array(0.0f), lod_r - lod_c);
      return {mx::negative(lpc) + beta * or_loss};
    }, argnums);

    auto [vals, grads] = vg(params);
    adamw_step(grads, lr);
    mx::eval(vals);
    return vals[0].item<float>();
  }

  // Anti-overfitting Online RLOO step with built-in zero-extra-memory KL anchor to frozen base!
  float step_rloo(const std::vector<int>& s_vec, int prompt_len, float adv, float lr, float kl_beta = 0.02f) {
    int sl = static_cast<int>(s_vec.size()) - 1;
    prompt_len = std::min(prompt_len, sl - 1);
    mx::array s_inp = mx::array(s_vec.data(), {sl}, mx::int32);
    mx::array s_tgt = mx::array(s_vec.data() + prompt_len + 1, {sl - prompt_len}, mx::int32);
    mx::array xp = run_prefix(s_inp);
    mx::eval(xp);

    // Reference logp under frozen base (LoRA = 0) for exact KL anchor against overfitting!
    std::vector<mx::array> zero_p;
    zero_p.reserve(params.size());
    for (const auto& pp : params) zero_p.push_back(mx::zeros_like(pp));
    mx::array ref_lp = mx::stop_gradient(tail_mean_logp(xp, s_tgt, prompt_len, zero_p));
    mx::eval(ref_lp);

    auto vg = mx::value_and_grad([&](const std::vector<mx::array>& p) -> std::vector<mx::array> {
      mx::array lp = tail_mean_logp(xp, s_tgt, prompt_len, p);
      mx::array diff = lp - ref_lp;
      mx::array kl_pen = kl_beta * mx::multiply(diff, diff);  // quadratic logp KL anchor!
      return {mx::negative(mx::array(adv) * lp) + kl_pen};
    }, argnums);

    auto [vals, grads] = vg(params);
    adamw_step(grads, lr);
    mx::eval(vals);
    return vals[0].item<float>();
  }
};

int main(int argc, char** argv) {
  mx::set_default_device(mx::Device::gpu);
  std::string model_path = "/Users/shiqi/models/MiniCPM5-2B/model-00000-of-00001.safetensors";
  if (argc > 1) model_path = argv[1];

  RLWorker worker(model_path);
  std::cout << "READY\n" << std::flush;

  std::string cmd;
  while (std::cin >> cmd) {
    if (cmd == "GEN") {
      int B, max_new;
      std::cin >> B >> max_new;
      std::vector<float> temps(B);
      for (int b = 0; b < B; ++b) std::cin >> temps[b];
      std::string dummy;
      std::getline(std::cin, dummy);
      std::vector<std::vector<int>> prompts(B);
      for (int b = 0; b < B; ++b) prompts[b] = read_int_line();
      auto outs = worker.generate_batch(prompts, max_new, temps);
      std::cout << "OUT " << B << "\n";
      for (int b = 0; b < B; ++b) {
        for (size_t j = 0; j < outs[b].size(); ++j) {
          if (j) std::cout << ' ';
          std::cout << outs[b][j];
        }
        std::cout << "\n";
      }
      std::cout << std::flush;
    } else if (cmd == "ORPO") {
      float lr, beta;
      int cp, rp;
      std::cin >> lr >> beta >> cp >> rp;
      std::string dummy;
      std::getline(std::cin, dummy);
      auto c_ids = read_int_line();
      auto r_ids = read_int_line();
      float loss = worker.step_orpo(c_ids, cp, r_ids, rp, lr, beta);
      std::cout << "OK " << std::fixed << std::setprecision(4) << loss << "\n" << std::flush;
    } else if (cmd == "RLOO") {
      float lr, adv;
      int plen;
      std::cin >> lr >> adv >> plen;
      std::string dummy;
      std::getline(std::cin, dummy);
      auto s_ids = read_int_line();
      float loss = worker.step_rloo(s_ids, plen, adv, lr, 0.02f);
      std::cout << "OK " << std::fixed << std::setprecision(4) << loss << "\n" << std::flush;
    } else if (cmd == "MERGE") {
      worker.sync_lora_to_inference();
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "QUIT") {
      break;
    }
  }
  return 0;
}
