// Pure C++20 + libmlx + Custom .metal Persistent RL Worker (`metal_rl_worker`)
// Exposes high-throughput batched GPU generation + in-memory C++20 ORPO & RLOO LoRA updates
// over lightweight stdin/stdout token-ID RPC (zero weight reload, zero Python on GPU hot path!).
//
// Commands (line-based protocol):
//   GEN <B> <max_new> <t0> ... <t_{B-1}>    + B lines of space-separated prompt token IDs
//   SESS_INIT <B> <max_len>                 (allocate persistent multi-turn KV cache for B slots)
//   SESS_STEP <n_act> <max_new> <s0> <t0>.. + n_act lines of ONLY new delta token IDs!
//   SESS_END                                (free persistent KV cache)
//   ORPO <lr> <beta> <c_prompt> <r_prompt>  + 2 lines (chosen_ids, rejected_ids)
//   RLOO <lr> <adv> <prompt_len>            + 1 line (seq_ids)
//   MERGE                                   (hot-merges current LoRA into inference w_o weights)
//   QUIT
//
// CLI: metal_rl_worker [model_path] [--bf16]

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

  // Cached clean BF16 base W_o for L16..41 so we can hot-merge LoRA in <1-10 ms before batched rollouts!
  std::vector<mx::array> base_wo_bf16;

  // Persistent Multi-Turn Delta-KV Cache Session (eliminates 7x multi-turn re-prefill!)
  struct Session {
    bool active = false;
    int B = 0;
    int max_len = 0;
    int write_ptr = 0;
    std::vector<int> orig_slots;  // maps local row 0..B-1 -> caller's original slot ID
    std::vector<int> rope_pos;    // exact count of real (non-pad) tokens cached per local row
    mx::array valid_mask{0};      // (B, 1, 1, max_len) bool
    std::vector<mx::array> k_cache;
    std::vector<mx::array> v_cache;
  } sess;

  explicit RLWorker(const std::string& model_path, bool quantize_q4 = true)
      : eng(model_path, /*quantize_q4=*/quantize_q4, /*rank=*/0, /*group_size=*/128, /*bits=*/4) {
    if (quantize_q4) {
      // Cache BF16 weights for fast batched decode + fast ORPO/RLOO training!
      eng.cache_batch_weights(/*full=*/true, /*include_head=*/true);
    }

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
      if (quantize_q4) {
        base_wo_bf16.push_back(*eng.layers[LORA_START + i].w_o.dense_batch);
      } else {
        base_wo_bf16.push_back(eng.layers[LORA_START + i].w_o.w);
      }
    }
    mx::eval(params);
    mx::eval(adam_m);
    mx::eval(adam_v);
    mx::eval(base_wo_bf16);
  }

  // Hot-merge current LoRA deltas into inference W_o weights (<1 ms in BF16, ~10 ms in Q4)!
  void sync_lora_to_inference() {
    std::vector<mx::array> to_eval;
    to_eval.reserve(active_layers * (eng.is_q4 ? 4 : 1));
    for (int i = 0; i < active_layers; ++i) {
      int li = LORA_START + i;
      // delta: (D_MODEL, D_MODEL) = (A @ B)^T * scale (since W_o is stored transposed as (out, in))
      mx::array delta = mx::astype(mx::transpose(mx::matmul(params[2 * i], params[2 * i + 1]) * LORA_SCALE), mx::bfloat16);
      mx::array w_eff = mx::add(base_wo_bf16[i], delta);
      if (eng.is_q4) {
        eng.layers[li].w_o.dense_batch = w_eff;
        auto q = mx::quantize(w_eff, eng.q4_group, eng.q_bits);
        eng.layers[li].w_o.w = q[0];
        eng.layers[li].w_o.scales = q[1];
        eng.layers[li].w_o.biases = q[2];
        to_eval.insert(to_eval.end(), {w_eff, q[0], q[1], q[2]});
      } else {
        eng.layers[li].w_o.w = w_eff;
        to_eval.push_back(w_eff);
      }
    }
    mx::eval(to_eval);
  }

  void sess_init(int B, int max_len) {
    sess_end();
    sess.active = true;
    sess.B = B;
    sess.max_len = max_len;
    sess.write_ptr = 0;
    sess.orig_slots.resize(B);
    for (int b = 0; b < B; ++b) sess.orig_slots[b] = b;
    sess.rope_pos.assign(B, 0);
    sess.valid_mask = mx::zeros({B, 1, 1, max_len}, mx::bool_);
    sess.k_cache.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    sess.v_cache.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      sess.k_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
      sess.v_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
    }
    mx::eval(sess.valid_mask);
    mx::eval(sess.k_cache);
    mx::eval(sess.v_cache);
  }

  void sess_end() {
    sess.active = false;
    sess.B = 0;
    sess.max_len = 0;
    sess.write_ptr = 0;
    sess.orig_slots.clear();
    sess.rope_pos.clear();
    sess.k_cache.clear();
    sess.v_cache.clear();
    sess.valid_mask = mx::array(0);
    mx::clear_cache();
  }

  struct SessStepResult {
    std::vector<std::vector<int>> outs;
    std::vector<int> fed_counts;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
  };

  // Persistent Delta-KV multi-turn step: prefills ONLY new delta tokens, decodes with Active-Slot Compaction,
  // and preserves exact per-slot KV + RoPE positions for subsequent turns!
  SessStepResult sess_step(
      const std::vector<int>& req_slots,
      const std::vector<std::vector<int>>& deltas,
      int max_new,
      const std::vector<float>& temps) {
    auto t0 = mrl::Clock::now();
    const int n_act = static_cast<int>(req_slots.size());
    SessStepResult res;
    res.outs.resize(n_act);
    res.fed_counts.assign(n_act, 0);
    if (n_act == 0 || !sess.active) return res;

    // 1. Permanently evict dead episodes (slots not in req_slots) and align row order to req_slots
    std::vector<int> gather_idx;
    gather_idx.reserve(n_act);
    bool identity_order = (n_act == sess.B);
    for (int r = 0; r < n_act; ++r) {
      int local = -1;
      for (int c = 0; c < sess.B; ++c) {
        if (sess.orig_slots[c] == req_slots[r]) {
          local = c;
          break;
        }
      }
      if (local < 0) throw std::runtime_error("SESS_STEP: unknown or already-evicted slot id");
      if (local != r) identity_order = false;
      gather_idx.push_back(local);
    }
    if (!identity_order) {
      mx::array g_idx = mx::array(gather_idx.data(), {n_act}, mx::int32);
      sess.valid_mask = mx::take(sess.valid_mask, g_idx, 0);
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        sess.k_cache[i] = mx::take(sess.k_cache[i], g_idx, 0);
        sess.v_cache[i] = mx::take(sess.v_cache[i], g_idx, 0);
      }
      std::vector<int> new_orig(n_act), new_rope(n_act);
      for (int r = 0; r < n_act; ++r) {
        new_orig[r] = sess.orig_slots[gather_idx[r]];
        new_rope[r] = sess.rope_pos[gather_idx[r]];
      }
      sess.orig_slots = std::move(new_orig);
      sess.rope_pos = std::move(new_rope);
      sess.B = n_act;
      mx::eval(sess.valid_mask);
      mx::eval(sess.k_cache);
      mx::eval(sess.v_cache);
    }

    int max_d = 0;
    for (const auto& d : deltas) max_d = std::max(max_d, static_cast<int>(d.size()));
    if (max_d == 0) return res;

    // Grow KV capacity on demand if a long trajectory exceeds initial max_len
    int needed = sess.write_ptr + max_d + max_new + 4;
    if (needed > sess.max_len) {
      int extra = (needed + 512) - sess.max_len;
      sess.valid_mask = mx::concatenate({sess.valid_mask, mx::zeros({n_act, 1, 1, extra}, mx::bool_)}, 3);
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        sess.k_cache[i] = mx::concatenate(
            {sess.k_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
        sess.v_cache[i] = mx::concatenate(
            {sess.v_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
      }
      sess.max_len += extra;
      mx::eval(sess.valid_mask);
      mx::eval(sess.k_cache);
      mx::eval(sess.v_cache);
    }

    // 2. Left-pad ONLY the delta tokens to max_d and update valid_mask at [turn_start, prefill_end)
    const int turn_start = sess.write_ptr;
    const int prefill_end = turn_start + max_d;
    std::vector<int> flat_ids(n_act * max_d, PAD_ID);
    std::vector<int> pad_d(n_act, 0);
    std::vector<int> pref_rope_vec(n_act, 0);
    for (int b = 0; b < n_act; ++b) {
      int dlen = static_cast<int>(deltas[b].size());
      int pad = max_d - dlen;
      pad_d[b] = pad;
      pref_rope_vec[b] = sess.rope_pos[b] - pad;
      std::copy(deltas[b].begin(), deltas[b].end(), flat_ids.begin() + b * max_d + pad);
    }

    mx::array inp = mx::array(flat_ids.data(), {n_act, max_d}, mx::int32);
    mx::array pad_arr = mx::reshape(mx::array(pad_d.data(), {n_act}, mx::int32), {n_act, 1, 1, 1});
    mx::array pref_rope_off = mx::array(pref_rope_vec.data(), {n_act}, mx::int32);

    mx::array q_idx = mx::reshape(mx::arange(0, max_d, mx::int32), {1, 1, max_d, 1});
    mx::array k_idx = mx::reshape(mx::arange(0, max_d, mx::int32), {1, 1, 1, max_d});
    mx::array delta_valid = mx::greater_equal(k_idx, pad_arr);  // (n_act, 1, 1, max_d)
    sess.valid_mask = mx::slice_update(sess.valid_mask, delta_valid, {0, 0, 0, turn_start}, {n_act, 1, 1, prefill_end});

    // Delta prefill mask: attend to valid history [0..turn_start) + causal valid delta [turn_start..prefill_end)
    mx::array delta_ok = mx::logical_or(
        mx::logical_and(mx::less_equal(k_idx, q_idx), mx::greater_equal(k_idx, pad_arr)),
        mx::logical_and(mx::less(q_idx, pad_arr), mx::equal(k_idx, q_idx)));  // NaN-safe on pad rows
    mx::array pref_ok = delta_ok;
    if (turn_start > 0) {
      mx::array hist_v = mx::broadcast_to(
          mx::slice(sess.valid_mask, {0, 0, 0, 0}, {n_act, 1, 1, turn_start}),
          {n_act, 1, max_d, turn_start});
      pref_ok = mx::concatenate({hist_v, delta_ok}, 3);
    }
    mx::array pref_mask = mx::where(pref_ok, mx::array(0.0f, mx::bfloat16), mx::array(-1e9f, mx::bfloat16));

    // Batched delta prefill forward pass (ONLY max_d tokens!)
    mx::array x = mx::take(eng.embed_w, inp, 0);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      const auto& L = eng.layers[i];
      mx::array h = mx::fast::rms_norm(x, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
      mx::array qkv = L.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {n_act, max_d, mrl::MiniCPM5Engine::Q_DIM}), {n_act, max_d, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {n_act, max_d, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {n_act, max_d, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {n_act, max_d, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {n_act, max_d, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, pref_rope_off);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, pref_rope_off);
      sess.k_cache[i] = mx::slice_update(sess.k_cache[i], k, {0, 0, turn_start, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, prefill_end, mrl::MiniCPM5Engine::HEAD_DIM});
      sess.v_cache[i] = mx::slice_update(sess.v_cache[i], v, {0, 0, turn_start, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, prefill_end, mrl::MiniCPM5Engine::HEAD_DIM});
      mx::array o = eng.sdpa_compat(
          q,
          mx::slice(sess.k_cache[i], {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, prefill_end, mrl::MiniCPM5Engine::HEAD_DIM}),
          mx::slice(sess.v_cache[i], {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, prefill_end, mrl::MiniCPM5Engine::HEAD_DIM}),
          eng.ATTN_SCALE, "", true, pref_mask);
      o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {n_act, max_d, mrl::MiniCPM5Engine::Q_DIM});
      x = mx::add(x, L.w_o.forward(o));
      mx::array h2 = mx::fast::rms_norm(x, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
      x = mx::add(x, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
    }
    mx::array h_last = mx::fast::rms_norm(mx::slice(x, {0, max_d - 1, 0}, {n_act, max_d, mrl::MiniCPM5Engine::D_MODEL}), eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
    mx::array logits0 = mx::squeeze(eng.lm_head.forward(h_last), 1);

    for (int b = 0; b < n_act; ++b) sess.rope_pos[b] += static_cast<int>(deltas[b].size());

    std::vector<float> inv_t(n_act);
    for (int b = 0; b < n_act; ++b) inv_t[b] = (temps[b] <= 1e-5f) ? 0.0f : (1.0f / temps[b]);
    const bool all_greedy = std::all_of(inv_t.begin(), inv_t.end(), [](float t) { return t == 0; });
    mx::array inv_temps = mx::array(inv_t.data(), {n_act}, mx::float32);

    auto sample_tok = [&](const mx::array& lg, int cur_b) -> mx::array {
      mx::array greedy = mx::astype(mx::argmax(lg, -1), mx::int32);
      if (all_greedy) return greedy;
      mx::array scaled = mx::multiply(mx::astype(lg, mx::float32), mx::reshape(inv_temps, {cur_b, 1}));
      mx::array samp = mx::astype(mx::random::categorical(scaled), mx::int32);
      return mx::where(mx::greater(inv_temps, mx::array(0.0f)), samp, greedy);
    };

    mx::array cur_tok = sample_tok(logits0, n_act);
    mx::eval(cur_tok);
    mx::eval(sess.k_cache);
    mx::eval(sess.v_cache);
    res.prefill_ms = mrl::elapsed_s(t0) * 1000.0;

    // 3. Batched Decode with 8-step async pipelining + Active-Slot Compaction + exact KV preservation!
    auto t1 = mrl::Clock::now();
    std::vector<bool> done(n_act, false);
    {
      const int* ptr = cur_tok.data<int>();
      for (int b = 0; b < n_act; ++b) {
        if (ptr[b] == EOS1 || ptr[b] == EOS2) done[b] = true;
        else res.outs[b].push_back(ptr[b]);
      }
    }

    // Pre-mark decode positions [prefill_end, prefill_end + max_new) as valid during decode;
    // post-EOS positions are cleared back to false at the end of SESS_STEP.
    sess.valid_mask = mx::slice_update(
        sess.valid_mask, mx::ones({n_act, 1, 1, max_new}, mx::bool_),
        {0, 0, 0, prefill_end}, {n_act, 1, 1, prefill_end + max_new});
    mx::eval(sess.valid_mask);

    // Working handles (O(1) shallow copy in MLX) so mid-turn compaction never destroys finished slots' history!
    std::vector<mx::array> work_k = sess.k_cache;
    std::vector<mx::array> work_v = sess.v_cache;
    mx::array work_vm = sess.valid_mask;
    mx::array dec_base_rope = mx::array(sess.rope_pos.data(), {n_act}, mx::int32);

    std::vector<int> active_orig(n_act);
    for (int b = 0; b < n_act; ++b) active_orig[b] = b;
    int cur_B = n_act;

    // Saved decode-only KV chunks [prefill_end .. evict_pos) for slots evicted mid-turn
    struct EvictedChunk {
      std::vector<int> orig_rows;
      int len = 0;
      std::vector<mx::array> k;
      std::vector<mx::array> v;
    };
    std::vector<EvictedChunk> evicted_chunks;

    constexpr int SYNC_EVERY = 8;
    std::vector<mx::array> pending;
    pending.reserve(SYNC_EVERY);
    int last_pos = prefill_end;

    for (int step = 1; step < max_new; ++step) {
      if (std::all_of(done.begin(), done.end(), [](bool d) { return d; })) break;
      int pos = prefill_end + step - 1;
      int next_pos = pos + 1;
      last_pos = next_pos;

      mx::array dec_rope_off = mx::add(dec_base_rope, mx::full({cur_B}, step - 1, mx::int32));
      mx::array xd = mx::reshape(mx::take(eng.embed_w, cur_tok, 0), {cur_B, 1, mrl::MiniCPM5Engine::D_MODEL});
      mx::array hd = mx::fast::rms_norm(xd, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);

      mx::array kv = mx::slice(work_vm, {0, 0, 0, 0}, {cur_B, 1, 1, next_pos});
      std::optional<mx::array> dec_mask = mx::where(kv, mx::array(0.0f, mx::bfloat16), mx::array(-1e9f, mx::bfloat16));

      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        const auto& L = eng.layers[i];
        mx::array qkv = L.w_qkv.forward(hd);
        mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM}), {cur_B, 1, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {cur_B, 1, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {cur_B, 1, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, dec_rope_off);
        k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, dec_rope_off);
        work_k[i] = mx::slice_update(work_k[i], k, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        work_v[i] = mx::slice_update(work_v[i], v, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});

        mx::array o = eng.sdpa_compat(
            q,
            mx::slice(work_k[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
            mx::slice(work_v[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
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
              res.fed_counts[orig]++;  // token fed at this decode step was valid!
              if (ptr[b] == EOS1 || ptr[b] == EOS2) done[orig] = true;
              else res.outs[orig].push_back(ptr[b]);
            }
          }
        }
        pending.clear();

        // Active-Slot Compaction: save newly decoded KV slice for finished slots and shrink work_k/work_v!
        std::vector<int> keep_local, next_orig, evict_local, evict_orig;
        keep_local.reserve(cur_B);
        next_orig.reserve(cur_B);
        for (int b = 0; b < cur_B; ++b) {
          if (!done[active_orig[b]]) {
            keep_local.push_back(b);
            next_orig.push_back(active_orig[b]);
          } else {
            evict_local.push_back(b);
            evict_orig.push_back(active_orig[b]);
          }
        }
        int n_alive = static_cast<int>(keep_local.size());
        if (n_alive == 0) break;
        if (n_alive < cur_B && (cur_B - n_alive >= std::max(2, cur_B / 4))) {
          int dec_len_so_far = next_pos - prefill_end;
          mx::array ev_idx = mx::array(evict_local.data(), {static_cast<int>(evict_local.size())}, mx::int32);
          EvictedChunk chk;
          chk.orig_rows = std::move(evict_orig);
          chk.len = dec_len_so_far;
          chk.k.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          chk.v.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            chk.k.push_back(mx::take(mx::slice(work_k[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}), ev_idx, 0));
            chk.v.push_back(mx::take(mx::slice(work_v[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}), ev_idx, 0));
          }
          mx::eval(chk.k);
          mx::eval(chk.v);
          evicted_chunks.push_back(std::move(chk));

          mx::array keep_idx = mx::array(keep_local.data(), {n_alive}, mx::int32);
          cur_tok = mx::take(cur_tok, keep_idx, 0);
          dec_base_rope = mx::take(dec_base_rope, keep_idx, 0);
          work_vm = mx::take(work_vm, keep_idx, 0);
          inv_temps = mx::take(inv_temps, keep_idx, 0);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            work_k[i] = mx::take(work_k[i], keep_idx, 0);
            work_v[i] = mx::take(work_v[i], keep_idx, 0);
          }
          mx::eval({cur_tok, dec_base_rope, work_vm, inv_temps});
          mx::eval(work_k);
          mx::eval(work_v);
          cur_B = n_alive;
          active_orig = std::move(next_orig);
        }
      }
    }

    // 4. Commit decoded KV [prefill_end .. last_pos) back into sess.k_cache / sess.v_cache & exact valid_mask!
    const int dec_span = last_pos - prefill_end;
    if (dec_span > 0) {
      if (evicted_chunks.empty()) {
        // No mid-turn compaction occurred: work_k/work_v already hold all n_act rows in exact order!
        sess.k_cache = std::move(work_k);
        sess.v_cache = std::move(work_v);
      } else {
        // Reassemble evicted chunks + remaining active rows in original 0..n_act-1 order (only dec_span cols!)
        std::vector<int> perm_inv(n_act, 0);
        int cursor = 0;
        for (const auto& chk : evicted_chunks) {
          for (int r : chk.orig_rows) perm_inv[r] = cursor++;
        }
        for (int r : active_orig) perm_inv[r] = cursor++;
        mx::array inv_idx = mx::array(perm_inv.data(), {n_act}, mx::int32);

        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          std::vector<mx::array> ks, vs;
          ks.reserve(evicted_chunks.size() + 1);
          vs.reserve(evicted_chunks.size() + 1);
          for (const auto& chk : evicted_chunks) {
            if (chk.len < dec_span) {
              int nr = static_cast<int>(chk.orig_rows.size());
              mx::array padz = mx::zeros({nr, mrl::MiniCPM5Engine::N_KV, dec_span - chk.len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16);
              ks.push_back(mx::concatenate({chk.k[i], padz}, 2));
              vs.push_back(mx::concatenate({chk.v[i], padz}, 2));
            } else {
              ks.push_back(chk.k[i]);
              vs.push_back(chk.v[i]);
            }
          }
          ks.push_back(mx::slice(work_k[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM}));
          vs.push_back(mx::slice(work_v[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM}));
          mx::array k_all = mx::take(mx::concatenate(ks, 0), inv_idx, 0);
          mx::array v_all = mx::take(mx::concatenate(vs, 0), inv_idx, 0);
          sess.k_cache[i] = mx::slice_update(sess.k_cache[i], k_all, {0, 0, prefill_end, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.v_cache[i] = mx::slice_update(sess.v_cache[i], v_all, {0, 0, prefill_end, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        }
      }

      // Exact valid_mask on [prefill_end .. prefill_end + max_new): true ONLY for j < fed_counts[b]
      mx::array fed_arr = mx::reshape(mx::array(res.fed_counts.data(), {n_act}, mx::int32), {n_act, 1, 1, 1});
      mx::array dec_j = mx::reshape(mx::arange(0, max_new, mx::int32), {1, 1, 1, max_new});
      mx::array exact_dec_vm = mx::less(dec_j, fed_arr);
      sess.valid_mask = mx::slice_update(
          sess.valid_mask, exact_dec_vm, {0, 0, 0, prefill_end}, {n_act, 1, 1, prefill_end + max_new});
    } else {
      sess.valid_mask = mx::slice_update(
          sess.valid_mask, mx::zeros({n_act, 1, 1, max_new}, mx::bool_),
          {0, 0, 0, prefill_end}, {n_act, 1, 1, prefill_end + max_new});
    }

    for (int b = 0; b < n_act; ++b) sess.rope_pos[b] += res.fed_counts[b];
    sess.write_ptr = last_pos;
    mx::eval(sess.valid_mask);
    mx::eval(sess.k_cache);
    mx::eval(sess.v_cache);

    res.decode_ms = mrl::elapsed_s(t1) * 1000.0;
    return res;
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
  bool quantize_q4 = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bf16") quantize_q4 = false;
    else if (a == "--q4") quantize_q4 = true;
    else model_path = a;
  }

  RLWorker worker(model_path, quantize_q4);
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
    } else if (cmd == "SESS_INIT") {
      int B, max_len;
      std::cin >> B >> max_len;
      worker.sess_init(B, max_len);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "SESS_STEP") {
      int n_act, max_new;
      std::cin >> n_act >> max_new;
      std::vector<int> slots(n_act);
      std::vector<float> temps(n_act);
      for (int b = 0; b < n_act; ++b) std::cin >> slots[b] >> temps[b];
      std::string dummy;
      std::getline(std::cin, dummy);
      std::vector<std::vector<int>> deltas(n_act);
      for (int b = 0; b < n_act; ++b) deltas[b] = read_int_line();
      auto sr = worker.sess_step(slots, deltas, max_new, temps);
      std::cout << "OUT " << n_act << " " << std::fixed << std::setprecision(2)
                << sr.prefill_ms << " " << sr.decode_ms << "\n";
      for (int b = 0; b < n_act; ++b) {
        std::cout << sr.fed_counts[b];
        for (int tok_id : sr.outs[b]) std::cout << ' ' << tok_id;
        std::cout << "\n";
      }
      std::cout << std::flush;
    } else if (cmd == "SESS_END") {
      worker.sess_end();
      std::cout << "OK\n" << std::flush;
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
