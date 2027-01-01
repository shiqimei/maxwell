// Pure C++20 + libmlx + Custom .metal Persistent RL Worker (`metal_rl_worker`)
// Exposes high-throughput batched GPU generation + in-memory C++20 ORPO & RLOO LoRA updates
// over lightweight stdin/stdout token-ID RPC (zero weight reload, zero Python on GPU hot path!).
//
// Commands (line-based protocol):
//   GEN <B> <max_new> <t0> ... <t_{B-1}>    + B lines of space-separated prompt token IDs
//   SESS_INIT <B> <max_len>                 (allocate persistent multi-turn KV cache for B slots)
//   SESS_STEP <n_act> <max_new> <s0> <t0>.. + n_act lines of ONLY new delta token IDs!
//   SESS_END                                (free persistent KV cache)
//   STOP_FENCE <k> <id_0> ... <id_{k-1}>    (optional: stop slot on 2nd fence token, e.g. closing ```)
//   SAVE_LORA <path>                        (save L16..41 LoRA A/B weights in BF16 safetensors for LAN sync)
//   LOAD_LORA <path>                        (load L16..41 LoRA A/B weights + hot-merge into inference W_o)
//   ORPO <lr> <beta> <c_prompt> <r_prompt>  + 2 lines (chosen_ids, rejected_ids)
//   RLOO <lr> <adv> <prompt_len>            + 1 line (seq_ids)
//   RLOO_BATCH <K> <lr> <a0> <p0> ...       + K lines (micro-batched RLOO with 1 fused grad + AdamW step!)
//   MERGE                                   (hot-merges current LoRA into inference w_o weights)
//   QUIT
//
// CLI: metal_rl_worker [model_path] [--bf16 | --q8 | --q4 | --true-hybrid-q4 | --dense-min N | --medusa path]

#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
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

static std::vector<float> read_float_line() {
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty()) break;
  }
  std::istringstream iss(line);
  std::vector<float> out;
  float v;
  while (iss >> v) out.push_back(v);
  return out;
}

struct RLWorker {
  static constexpr int LORA_START = 26;  // Top-16 reasoning layers L26..41, Attention W_o + MLP W_down LoRA (6.0MB BF16!)
  static constexpr int LORA_RANK = 16;
  static constexpr float LORA_SCALE = 2.0f / static_cast<float>(LORA_RANK);
  static constexpr int EOS1 = 1;
  static constexpr int EOS2 = 130073;
  static constexpr int PAD_ID = 1;

  mrl::MiniCPM5Engine eng;
  int active_layers = mrl::MiniCPM5Engine::N_LAYERS - LORA_START;

  // Trainable FP32 LoRA parameters on BOTH Attention W_o AND MLP W_down for L26..41 (4 tensors/layer: Ao, Bo, Ad, Bd)
  std::vector<mx::array> params;
  std::vector<mx::array> adam_m;
  std::vector<mx::array> adam_v;
  std::vector<int> argnums;
  int opt_step = 0;

  // Cached clean BF16 base W_o & W_down for L26..41 so we can hot-merge LoRA before batched rollouts!
  std::vector<mx::array> base_wo_bf16;
  std::vector<mx::array> base_wdown_bf16;

  // Optional trained Medusa-3 residual draft heads (6.3 MB BF16, 0 extra transformer layers, ~0.4 ms draft!)
  bool has_medusa = false;
  std::vector<mx::array> med_u, med_v;  // 3 heads: u[k] (2048, 256), v[k] (256, 2048) BF16

  void load_medusa(const std::string& path) {
    auto [m, meta] = mx::load_safetensors(path);
    med_u.clear();
    med_v.clear();
    for (int k = 0; k < 3; ++k) {
      med_u.push_back(mx::astype(m.at("u" + std::to_string(k)), mx::bfloat16));
      med_v.push_back(mx::astype(m.at("v" + std::to_string(k)), mx::bfloat16));
    }
    mx::eval(med_u);
    mx::eval(med_v);
    has_medusa = true;
    std::cerr << "[Medusa-3] Loaded 3 speculative draft heads from " << path << "\n";
  }

  // Batched Medusa-3 draft: given h_final (cur_B, 2048) BF16, returns (3, cur_B) int32 draft token IDs in ~0.4 ms!
  mx::array medusa_draft_3(const mx::array& h_fin) const {
    int cb = h_fin.shape(0);
    std::vector<mx::array> hs;
    hs.reserve(3);
    for (int k = 0; k < 3; ++k) {
      mx::array g = mx::matmul(h_fin, med_u[k]);
      mx::array s = mx::multiply(g, mx::sigmoid(g));  // silu
      hs.push_back(mx::add(h_fin, mx::matmul(s, med_v[k])));
    }
    mx::array h_cat = mx::concatenate(hs, 0);  // (3 * cur_B, 2048)
    mx::array lg = eng.lm_head.forward(h_cat); // (3 * cur_B, V)
    return mx::reshape(mx::astype(mx::argmax(lg, -1), mx::int32), {3, cb});
  }

  // Cross-slot + self 2-gram / 3-gram speculative draft table (0.00 ms GPU draft cost!)
  // Populated live from all prompts and generated bash/python code across the session.
  std::unordered_map<uint64_t, std::array<int, 3>> ngram3_table;
  std::unordered_map<uint64_t, std::array<int, 3>> ngram2_table;

  static uint64_t key2(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
  }
  static uint64_t key3(int a, int b, int c) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 1000003ULL + static_cast<uint32_t>(b)) * 1000003ULL + static_cast<uint32_t>(c);
  }

  void index_ngrams(const std::vector<int>& seq) {
    const int n = static_cast<int>(seq.size());
    for (int i = 0; i + 5 <= n; ++i) {
      ngram2_table[key2(seq[i], seq[i + 1])] = {seq[i + 2], seq[i + 3], seq[i + 4]};
      if (i + 6 <= n) {
        ngram3_table[key3(seq[i], seq[i + 1], seq[i + 2])] = {seq[i + 3], seq[i + 4], seq[i + 5]};
      }
    }
    // Keep memory bounded (<2 MB)
    if (ngram2_table.size() > 65536) ngram2_table.clear();
    if (ngram3_table.size() > 65536) ngram3_table.clear();
  }

  std::pair<bool, std::array<int, 3>> draft_3(const std::vector<int>& hist, int cur_t) const {
    const int n = static_cast<int>(hist.size());
    if (n >= 4) {
      int p1 = hist[n - 2], p2 = cur_t;
      for (int i = n - 4; i >= std::max(0, n - 512); --i) {
        if (hist[i] == p1 && hist[i + 1] == p2 && i + 4 < n) {
          return {true, {hist[i + 2], hist[i + 3], hist[i + 4]}};
        }
      }
    }
    if (n >= 3) {
      auto it3 = ngram3_table.find(key3(hist[n - 3], hist[n - 2], cur_t));
      if (it3 != ngram3_table.end()) return {true, it3->second};
    }
    if (n >= 2) {
      auto it2 = ngram2_table.find(key2(hist[n - 2], cur_t));
      if (it2 != ngram2_table.end()) return {true, it2->second};
    }
    return {false, {cur_t, cur_t, cur_t}};
  }

  // Optional tool-fence stop token IDs (stop slot on 2nd occurrence, i.e. closing ``` of bash block)
  std::vector<int> stop_fence_ids;

  bool is_fence_tok(int tid) const {
    for (int f : stop_fence_ids) if (f == tid) return true;
    return false;
  }

  // Exact degenerate repetition-loop detector (<2 us on CPU):
  // Stops runaway looping slots immediately (period 1..16 repeated 4x, or period 17..32 repeated 3x).
  static bool is_repeat_loop(const std::vector<int>& seq) {
    const int n = static_cast<int>(seq.size());
    if (n < 16) return false;
    for (int p = 1; p <= 16; ++p) {
      if (n < p * 4) continue;
      bool match = true;
      for (int k = 1; k < 4 && match; ++k) {
        for (int j = 0; j < p; ++j) {
          if (seq[n - 1 - j] != seq[n - 1 - k * p - j]) { match = false; break; }
        }
      }
      if (match) return true;
    }
    for (int p = 17; p <= 32; ++p) {
      if (n < p * 3) continue;
      bool match = true;
      for (int k = 1; k < 3 && match; ++k) {
        for (int j = 0; j < p; ++j) {
          if (seq[n - 1 - j] != seq[n - 1 - k * p - j]) { match = false; break; }
        }
      }
      if (match) return true;
    }
    return false;
  }

  void save_lora(const std::string& path) {
    std::unordered_map<std::string, mx::array> m;
    for (size_t i = 0; i < params.size(); ++i) {
      m.emplace("p" + std::to_string(i), mx::astype(params[i], mx::bfloat16));
    }
    mx::save_safetensors(path, m, {});
  }

  void load_lora(const std::string& path) {
    auto [m, meta] = mx::load_safetensors(path);
    for (size_t i = 0; i < params.size(); ++i) {
      params[i] = mx::astype(m.at("p" + std::to_string(i)), mx::float32);
    }
    mx::eval(params);
    sync_lora_to_inference();
  }

  void avg_lora(const std::string& other_path, float w_self, float w_other) {
    auto [m, meta] = mx::load_safetensors(other_path);
    for (size_t i = 0; i < params.size(); ++i) {
      mx::array op = mx::astype(m.at("p" + std::to_string(i)), mx::float32);
      params[i] = params[i] * w_self + op * w_other;
    }
    mx::eval(params);
    sync_lora_to_inference();
  }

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

  explicit RLWorker(const std::string& model_path, bool quantize_q = true, int q_bits = 4, int q_group = 128, int dense_min = 64, bool true_hybrid = false)
      : eng(model_path, /*quantize_q4=*/(quantize_q && !true_hybrid), /*rank=*/0, /*group_size=*/q_group, /*bits=*/q_bits) {
    if (true_hybrid) {
      // Keep 100% original lossless BF16 for rows >= dense_min, and quantized fast-path ONLY for rows < dense_min!
      eng.is_q4 = true;
      eng.q_bits = q_bits;
      eng.q4_group = q_group;
      std::vector<mx::array> q_eval;
      eng.lm_head.attach_q_tail(q_group, q_bits, dense_min);
      q_eval.insert(q_eval.end(), {eng.lm_head.w, eng.lm_head.scales, eng.lm_head.biases});
      for (auto& L : eng.layers) {
        L.w_qkv.attach_q_tail(q_group, q_bits, dense_min);
        L.w_o.attach_q_tail(q_group, q_bits, dense_min);
        L.w_gate_up.attach_q_tail(q_group, q_bits, dense_min);
        L.w_down.attach_q_tail(q_group, q_bits, dense_min);
        q_eval.insert(q_eval.end(), {
            L.w_qkv.w, L.w_qkv.scales, L.w_qkv.biases,
            L.w_o.w, L.w_o.scales, L.w_o.biases,
            L.w_gate_up.w, L.w_gate_up.scales, L.w_gate_up.biases,
            L.w_down.w, L.w_down.scales, L.w_down.biases});
      }
      mx::eval(q_eval);
    } else if (quantize_q) {
      // Cache BF16 weights for fast batched prefill + fast ORPO/RLOO training!
      eng.cache_batch_weights(/*full=*/true, /*include_head=*/true);
      eng.lm_head.dense_min_rows = dense_min;
      for (auto& L : eng.layers) {
        L.w_qkv.dense_min_rows = dense_min;
        L.w_o.dense_min_rows = dense_min;
        L.w_gate_up.dense_min_rows = dense_min;
        L.w_down.dense_min_rows = dense_min;
      }
    }

    mx::random::seed(20270171);
    params.reserve(active_layers * 4);
    adam_m.reserve(active_layers * 4);
    adam_v.reserve(active_layers * 4);
    base_wo_bf16.reserve(active_layers);
    base_wdown_bf16.reserve(active_layers);

    for (int i = 0; i < active_layers; ++i) {
      // Attention W_o LoRA: (D_MODEL, R) @ (R, D_MODEL)
      mx::array Ao = mx::astype(mx::random::normal({mrl::MiniCPM5Engine::D_MODEL, LORA_RANK}, mx::bfloat16) * 0.01f, mx::float32);
      mx::array Bo = mx::zeros({LORA_RANK, mrl::MiniCPM5Engine::D_MODEL}, mx::float32);
      // MLP W_down LoRA: (D_FF, R) @ (R, D_MODEL)
      mx::array Ad = mx::astype(mx::random::normal({mrl::MiniCPM5Engine::D_FF, LORA_RANK}, mx::bfloat16) * 0.01f, mx::float32);
      mx::array Bd = mx::zeros({LORA_RANK, mrl::MiniCPM5Engine::D_MODEL}, mx::float32);
      params.insert(params.end(), {Ao, Bo, Ad, Bd});
      adam_m.insert(adam_m.end(), {mx::zeros_like(Ao), mx::zeros_like(Bo), mx::zeros_like(Ad), mx::zeros_like(Bd)});
      adam_v.insert(adam_v.end(), {mx::zeros_like(Ao), mx::zeros_like(Bo), mx::zeros_like(Ad), mx::zeros_like(Bd)});
      for (int k = 0; k < 4; ++k) argnums.push_back(4 * i + k);
      if (eng.is_q4) {
        base_wo_bf16.push_back(*eng.layers[LORA_START + i].w_o.dense_batch);
        base_wdown_bf16.push_back(*eng.layers[LORA_START + i].w_down.dense_batch);
      } else {
        base_wo_bf16.push_back(eng.layers[LORA_START + i].w_o.w);
        base_wdown_bf16.push_back(eng.layers[LORA_START + i].w_down.w);
      }
    }
    mx::eval(params);
    mx::eval(adam_m);
    mx::eval(adam_v);
    mx::eval(base_wo_bf16);
    mx::eval(base_wdown_bf16);
  }

  // Persistent System-Prompt Prefix KV Cache (e.g. Pi agent system prompt + tools ~600 toks).
  // L00..LORA_START-1 stay pinned forever across LoRA updates; L34..41 refresh in ~30ms on hot-swap!
  struct WarmPrefixKV {
    std::vector<int> ids;
    int len = 0;
    int lora_ver = -1;
    mx::array x_frozen{0};          // (1, len, D_MODEL) after layer LORA_START-1
    std::vector<mx::array> k_pref;  // [42] (1, N_KV, len, HEAD_DIM)
    std::vector<mx::array> v_pref;  // [42]
  } warm_prefix;
  int lora_ver_counter = 0;

  double prefix_warm(const std::vector<int>& ids) {
    auto t0 = mrl::Clock::now();
    int L = static_cast<int>(ids.size());
    if (L <= 0) return 0.0;
    bool same_ids = (warm_prefix.len == L && warm_prefix.ids == ids);
    if (same_ids && warm_prefix.lora_ver == lora_ver_counter) return 0.0;

    int start_layer = (same_ids && !warm_prefix.k_pref.empty()) ? LORA_START : 0;
    mx::array x{0};
    if (start_layer == 0) {
      warm_prefix.ids = ids;
      warm_prefix.len = L;
      warm_prefix.k_pref.clear();
      warm_prefix.v_pref.clear();
      warm_prefix.k_pref.resize(mrl::MiniCPM5Engine::N_LAYERS, mx::array(0));
      warm_prefix.v_pref.resize(mrl::MiniCPM5Engine::N_LAYERS, mx::array(0));
      mx::array inp = mx::array(ids.data(), {1, L}, mx::int32);
      x = mx::take(eng.embed_w, inp, 0);
    } else {
      x = warm_prefix.x_frozen;
    }

    for (int i = start_layer; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      if (start_layer == 0 && i == LORA_START) {
        warm_prefix.x_frozen = x;
      }
      const auto& LW = eng.layers[i];
      mx::array h = mx::fast::rms_norm(x, LW.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, L, mrl::MiniCPM5Engine::Q_DIM}), {1, L, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {1, L, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {1, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {1, L, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {1, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      warm_prefix.k_pref[i] = k;
      warm_prefix.v_pref[i] = v;
      mx::array o = eng.sdpa_compat(q, k, v, eng.ATTN_SCALE, std::string("causal"));
      o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, L, mrl::MiniCPM5Engine::Q_DIM});
      x = mx::add(x, LW.w_o.forward(o));
      mx::array h2 = mx::fast::rms_norm(x, LW.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
      x = mx::add(x, LW.w_down.forward(eng.fused_swiglu(LW.w_gate_up.forward(h2))));
    }
    warm_prefix.lora_ver = lora_ver_counter;
    mx::eval(warm_prefix.x_frozen);
    mx::eval(warm_prefix.k_pref);
    mx::eval(warm_prefix.v_pref);
    return mrl::elapsed_s(t0) * 1000.0;
  }

  // Single-request generation reusing WarmPrefixKV when prompt starts with warm_prefix.ids (5-10x faster Pi TTFT!)
  std::vector<int> generate_with_prefix(const std::vector<int>& prompt, int max_new, float temp) {
    int P = static_cast<int>(prompt.size());
    bool hit = (warm_prefix.len > 0 && P > warm_prefix.len &&
                std::equal(warm_prefix.ids.begin(), warm_prefix.ids.end(), prompt.begin()));
    if (!hit) {
      return generate_batch({prompt}, max_new, {temp})[0];
    }
    if (warm_prefix.lora_ver != lora_ver_counter) prefix_warm(warm_prefix.ids);

    int plen = warm_prefix.len;
    int dlen = P - plen;
    int max_len = P + max_new + 4;
    mx::array inp = mx::array(prompt.data() + plen, {1, dlen}, mx::int32);
    mx::array q_idx = mx::reshape(mx::arange(0, dlen, mx::int32), {1, 1, dlen, 1});
    mx::array k_idx = mx::reshape(mx::arange(0, dlen, mx::int32), {1, 1, 1, dlen});
    mx::array d_mask = mx::less_equal(k_idx, q_idx);
    mx::array p_mask = mx::concatenate({mx::ones({1, 1, dlen, plen}, mx::bool_), d_mask}, 3);

    std::vector<mx::array> kc, vc;
    kc.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    vc.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      mx::array kz = mx::zeros({1, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16);
      mx::array vz = mx::zeros({1, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16);
      kz = mx::slice_update(kz, warm_prefix.k_pref[i], {0, 0, 0, 0}, {1, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
      vz = mx::slice_update(vz, warm_prefix.v_pref[i], {0, 0, 0, 0}, {1, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
      kc.push_back(kz);
      vc.push_back(vz);
    }

    mx::array x = mx::take(eng.embed_w, inp, 0);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      const auto& LW = eng.layers[i];
      mx::array h = mx::fast::rms_norm(x, LW.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, dlen, mrl::MiniCPM5Engine::Q_DIM}), {1, dlen, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {1, dlen, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {1, dlen, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {1, dlen, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {1, dlen, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, plen);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, plen);
      kc[i] = mx::slice_update(kc[i], k, {0, 0, plen, 0}, {1, mrl::MiniCPM5Engine::N_KV, P, mrl::MiniCPM5Engine::HEAD_DIM});
      vc[i] = mx::slice_update(vc[i], v, {0, 0, plen, 0}, {1, mrl::MiniCPM5Engine::N_KV, P, mrl::MiniCPM5Engine::HEAD_DIM});
      mx::array k_att = mx::slice(kc[i], {0, 0, 0, 0}, {1, mrl::MiniCPM5Engine::N_KV, P, mrl::MiniCPM5Engine::HEAD_DIM});
      mx::array v_att = mx::slice(vc[i], {0, 0, 0, 0}, {1, mrl::MiniCPM5Engine::N_KV, P, mrl::MiniCPM5Engine::HEAD_DIM});
      mx::array o = eng.sdpa_compat(q, k_att, v_att, eng.ATTN_SCALE, "", true, p_mask);
      o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, dlen, mrl::MiniCPM5Engine::Q_DIM});
      x = mx::add(x, LW.w_o.forward(o));
      mx::array h2 = mx::fast::rms_norm(x, LW.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
      x = mx::add(x, LW.w_down.forward(eng.fused_swiglu(LW.w_gate_up.forward(h2))));
    }
    mx::array hl = mx::fast::rms_norm(mx::slice(x, {0, dlen - 1, 0}, {1, dlen, mrl::MiniCPM5Engine::D_MODEL}), eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
    mx::array lg0 = mx::squeeze(eng.lm_head.forward(hl), 1);
    auto sample1 = [&](const mx::array& lg) -> mx::array {
      if (temp <= 1e-5f) return mx::astype(mx::argmax(lg, -1), mx::int32);
      return mx::astype(mx::random::categorical(mx::multiply(mx::astype(lg, mx::float32), mx::array(1.0f / temp))), mx::int32);
    };
    mx::array cur_tok = sample1(lg0);
    mx::eval(cur_tok);
    mx::eval(kc);
    mx::eval(vc);

    std::vector<int> out;
    int t0_id = cur_tok.item<int>();
    if (t0_id == EOS1 || t0_id == EOS2) return out;
    out.push_back(t0_id);

    constexpr int SYNC_EVERY = 16;
    std::vector<mx::array> pending;
    pending.reserve(SYNC_EVERY);
    for (int step = 1; step < max_new; ++step) {
      int pos = P + step - 1;
      int next_pos = pos + 1;
      mx::array dec_rope = mx::array({pos}, mx::int32);
      mx::array xd = mx::reshape(mx::take(eng.embed_w, cur_tok, 0), {1, 1, mrl::MiniCPM5Engine::D_MODEL});
      mx::array hd = mx::fast::rms_norm(xd, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        const auto& LW = eng.layers[i];
        mx::array qkv = LW.w_qkv.forward(hd);
        auto qkv_outs = eng.qkv_rope_kernel(
            {qkv, dec_rope},
            {{1, mrl::MiniCPM5Engine::N_HEADS, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {1, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {1, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM}},
            {qkv.dtype(), qkv.dtype(), qkv.dtype()},
            {20 * 64, 1, 1}, {256, 1, 1}, {{"T", qkv.dtype()}}, std::nullopt, false, {});
        kc[i] = mx::slice_update(kc[i], qkv_outs[1], {0, 0, pos, 0}, {1, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        vc[i] = mx::slice_update(vc[i], qkv_outs[2], {0, 0, pos, 0}, {1, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        mx::array o = eng.sdpa_compat(
            qkv_outs[0],
            mx::slice(kc[i], {0, 0, 0, 0}, {1, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
            mx::slice(vc[i], {0, 0, 0, 0}, {1, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
            eng.ATTN_SCALE, "", true, std::nullopt);
        mx::array attn_out = LW.w_o.forward(mx::reshape(o, {1, 1, mrl::MiniCPM5Engine::Q_DIM}));
        auto [x1, h_mlp] = eng.fused_res_rmsnorm(xd, attn_out, LW.post_norm);
        xd = x1;
        mx::array mlp_out = LW.w_down.forward(eng.fused_swiglu(LW.w_gate_up.forward(h_mlp)));
        const mx::array& nw = (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) ? eng.layers[i + 1].in_norm : eng.final_norm;
        auto [x2, h_next] = eng.fused_res_rmsnorm(xd, mlp_out, nw);
        xd = x2;
        hd = h_next;
      }
      cur_tok = sample1(mx::squeeze(eng.lm_head.forward(hd), 1));
      pending.push_back(cur_tok);
      if ((pending.size() & 3u) == 0u && static_cast<int>(pending.size()) < SYNC_EVERY) mx::async_eval(cur_tok);
      if (static_cast<int>(pending.size()) >= SYNC_EVERY || step == max_new - 1) {
        mx::eval(pending);
        bool stopped = false;
        for (const auto& pt : pending) {
          int tid = pt.item<int>();
          if (tid == EOS1 || tid == EOS2) { stopped = true; break; }
          out.push_back(tid);
        }
        pending.clear();
        if (stopped) break;
      }
    }
    return out;
  }

  // Hot-merge current Attention W_o + MLP W_down LoRA deltas into inference weights!
  void sync_lora_to_inference() {
    lora_ver_counter++;
    std::vector<mx::array> to_eval;
    to_eval.reserve(active_layers * (eng.is_q4 ? 8 : 2));
    for (int i = 0; i < active_layers; ++i) {
      int li = LORA_START + i;
      mx::array delta_o = mx::astype(mx::transpose(mx::matmul(params[4 * i], params[4 * i + 1]) * LORA_SCALE), mx::bfloat16);
      mx::array wo_eff = mx::add(base_wo_bf16[i], delta_o);
      mx::array delta_d = mx::astype(mx::transpose(mx::matmul(params[4 * i + 2], params[4 * i + 3]) * LORA_SCALE), mx::bfloat16);
      mx::array wd_eff = mx::add(base_wdown_bf16[i], delta_d);
      if (eng.is_q4) {
        eng.layers[li].w_o.dense_batch = wo_eff;
        auto qo = mx::quantize(wo_eff, eng.q4_group, eng.q_bits);
        eng.layers[li].w_o.w = qo[0];
        eng.layers[li].w_o.scales = qo[1];
        eng.layers[li].w_o.biases = qo[2];
        eng.layers[li].w_down.dense_batch = wd_eff;
        auto qd = mx::quantize(wd_eff, eng.q4_group, eng.q_bits);
        eng.layers[li].w_down.w = qd[0];
        eng.layers[li].w_down.scales = qd[1];
        eng.layers[li].w_down.biases = qd[2];
        to_eval.insert(to_eval.end(), {wo_eff, qo[0], qo[1], qo[2], wd_eff, qd[0], qd[1], qd[2]});
      } else {
        eng.layers[li].w_o.w = wo_eff;
        eng.layers[li].w_down.w = wd_eff;
        to_eval.insert(to_eval.end(), {wo_eff, wd_eff});
      }
    }
    mx::eval(to_eval);
  }

  // Exact per-token behavior policy logprobs under actual sampling distribution log softmax(logits * inv_t)[tok]!
  static mx::array gather_logp_2d(const mx::array& logits, const mx::array& tok_ids, const mx::array& inv_t) {
    mx::array lg32 = mx::astype(logits, mx::float32);
    mx::array scale = mx::where(mx::greater(inv_t, mx::array(0.0f)), inv_t, mx::array(1.0f));
    lg32 = mx::multiply(lg32, mx::reshape(scale, {logits.shape(0), 1}));
    mx::array lse = mx::logsumexp(lg32, -1);
    mx::array idx = mx::reshape(tok_ids, {tok_ids.shape(0), 1});
    mx::array chosen = mx::squeeze(mx::take_along_axis(lg32, idx, -1), -1);
    return mx::subtract(chosen, lse);
  }

  static mx::array gather_logp_3d(const mx::array& logits, const mx::array& tok_ids, const mx::array& inv_t) {
    mx::array lg32 = mx::astype(logits, mx::float32);
    mx::array scale = mx::where(mx::greater(inv_t, mx::array(0.0f)), inv_t, mx::array(1.0f));
    lg32 = mx::multiply(lg32, mx::reshape(scale, {logits.shape(0), 1, 1}));
    mx::array lse = mx::logsumexp(lg32, -1);
    mx::array idx = mx::reshape(tok_ids, {tok_ids.shape(0), tok_ids.shape(1), 1});
    mx::array chosen = mx::squeeze(mx::take_along_axis(lg32, idx, -1), -1);
    return mx::subtract(chosen, lse);
  }

  // ---- Continuous Multi-Turn Slot Pool (Rollout-as-a-Service / RaaS) ----
  // Allows brand-new tasks and bash-completed Turn t+1 slots to be admitted mid-flight
  // without waiting for slow stragglers to hit max_new (breaks the 6-turn lockstep barrier!).
  struct PoolState {
    bool active = false;
    int max_slots = 0;
    int max_len = 0;
    std::vector<mx::array> k;   // [N_LAYERS] (max_slots, N_KV, max_len, HEAD_DIM)
    std::vector<mx::array> v;   // [N_LAYERS]
    mx::array vm{0};            // (max_slots, 1, 1, max_len) bool
    std::vector<int> wptr;
    std::vector<int> rope;
    std::vector<int> cur_tok;
    std::vector<float> temp;
    std::vector<int> max_new;
    std::vector<int> fence;
    std::vector<int> fed;
    std::vector<bool> decoding;
    std::vector<std::vector<int>> outs;
    std::vector<std::vector<float>> out_logps;
    int pf_calls = 0;
    int pf_compacts = 0;
    int pf_cont_groups = 0;
    long long pf_cont_pad_toks = 0;
    long long pf_cont_real_toks = 0;
    long long pf_cont_hist_sum = 0;
    double pf_new_s = 0.0;
    double pf_cont_s = 0.0;
    double pf_eval_s = 0.0;
    double pf_compact_s = 0.0;
  } pool;

  void pool_init(int max_slots, int max_len) {
    pool.active = true;
    pool.max_slots = max_slots;
    pool.max_len = max_len;
    pool.k.clear();
    pool.v.clear();
    pool.k.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    pool.v.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      pool.k.push_back(mx::zeros({max_slots, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
      pool.v.push_back(mx::zeros({max_slots, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
    }
    pool.vm = mx::zeros({max_slots, 1, 1, max_len}, mx::bool_);
    pool.wptr.assign(max_slots, 0);
    pool.rope.assign(max_slots, 0);
    pool.cur_tok.assign(max_slots, PAD_ID);
    pool.temp.assign(max_slots, 0.0f);
    pool.max_new.assign(max_slots, 160);
    pool.fence.assign(max_slots, 0);
    pool.fed.assign(max_slots, 0);
    pool.decoding.assign(max_slots, false);
    pool.outs.assign(max_slots, {});
    pool.out_logps.assign(max_slots, {});
    mx::eval(pool.vm);
    mx::eval(pool.k);
    mx::eval(pool.v);
  }

  void pool_end() {
    if (pool.pf_calls > 0) {
      int avg_h = pool.pf_cont_groups > 0 ? static_cast<int>(pool.pf_cont_hist_sum / pool.pf_cont_groups) : 0;
      std::cerr << "  [PrefillProf] calls=" << pool.pf_calls
                << " new=" << std::fixed << std::setprecision(2) << pool.pf_new_s
                << "s cont=" << pool.pf_cont_s << "s (grp=" << pool.pf_cont_groups
                << " pad_tok=" << pool.pf_cont_pad_toks << " real_tok=" << pool.pf_cont_real_toks
                << " avg_hist=" << avg_h << ") eval=" << pool.pf_eval_s
                << "s compacts=" << pool.pf_compacts << "(" << pool.pf_compact_s
                << "s) max_len=" << pool.max_len << "\n" << std::flush;
    }
    pool.active = false;
    pool.k.clear();
    pool.v.clear();
    pool.outs.clear();
  }

  // Pack every active slot's valid KV columns left to [0 .. valid_len_s) -> constant GPU memory for 7x24 infinite RaaS!
  void compact_pool_left() {
    auto tc0 = mrl::Clock::now();
    if (!pool.active) return;
    mx::array vm_u8 = mx::astype(mx::reshape(pool.vm, {pool.max_slots, pool.max_len}), mx::uint8);
    mx::eval(vm_u8);
    const uint8_t* ptr = vm_u8.data<uint8_t>();

    std::vector<std::vector<int>> vcols(pool.max_slots);
    int max_v = 0;
    for (int s = 0; s < pool.max_slots; ++s) {
      if (pool.wptr[s] == 0) continue;
      for (int c = 0; c < pool.max_len; ++c) {
        if (ptr[s * pool.max_len + c]) vcols[s].push_back(c);
      }
      max_v = std::max(max_v, static_cast<int>(vcols[s].size()));
    }
    if (max_v == 0) {
      pool.vm = mx::zeros({pool.max_slots, 1, 1, pool.max_len}, mx::bool_);
      std::fill(pool.wptr.begin(), pool.wptr.end(), 0);
      mx::eval(pool.vm);
      return;
    }

    std::vector<uint8_t> new_vm(pool.max_slots * pool.max_len, 0);
    std::vector<mx::array> new_k, new_v;
    new_k.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    new_v.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      new_k.push_back(mx::zeros({pool.max_slots, mrl::MiniCPM5Engine::N_KV, pool.max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
      new_v.push_back(mx::zeros({pool.max_slots, mrl::MiniCPM5Engine::N_KV, pool.max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
    }

    for (int s = 0; s < pool.max_slots; ++s) {
      int nv = static_cast<int>(vcols[s].size());
      pool.wptr[s] = nv;
      if (nv == 0) continue;
      for (int c = 0; c < nv; ++c) new_vm[s * pool.max_len + c] = 1;
      mx::array c_idx = mx::array(vcols[s].data(), {nv}, mx::int32);
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        mx::array ks = mx::take(mx::slice(pool.k[i], {s, 0, 0, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, pool.max_len, mrl::MiniCPM5Engine::HEAD_DIM}), c_idx, 2);
        mx::array vs = mx::take(mx::slice(pool.v[i], {s, 0, 0, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, pool.max_len, mrl::MiniCPM5Engine::HEAD_DIM}), c_idx, 2);
        new_k[i] = mx::slice_update(new_k[i], ks, {s, 0, 0, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, nv, mrl::MiniCPM5Engine::HEAD_DIM});
        new_v[i] = mx::slice_update(new_v[i], vs, {s, 0, 0, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, nv, mrl::MiniCPM5Engine::HEAD_DIM});
      }
    }
    pool.k = std::move(new_k);
    pool.v = std::move(new_v);
    pool.vm = mx::astype(mx::reshape(mx::array(new_vm.data(), {pool.max_slots, pool.max_len}, mx::uint8), {pool.max_slots, 1, 1, pool.max_len}), mx::bool_);
    mx::eval(pool.vm);
    mx::eval(pool.k);
    mx::eval(pool.v);
    pool.pf_compacts++;
    pool.pf_compact_s += mrl::elapsed_s(tc0);
  }

  int compact_cooldown_ = 0;

  void pool_ensure_cap(int needed) {
    if (needed <= pool.max_len) return;
    // Only compact left when we have meaningful slack (>= 256 cols) to reclaim — avoids thrashing!
    if (pool.max_len >= 1280 && compact_cooldown_ == 0) {
      int old_max = 0;
      for (int s = 0; s < pool.max_slots; ++s) old_max = std::max(old_max, pool.wptr[s]);
      compact_pool_left();
      int new_max = 0;
      for (int s = 0; s < pool.max_slots; ++s) new_max = std::max(new_max, pool.wptr[s]);
      if (new_max + 256 <= pool.max_len) return;
      if (old_max - new_max < 256) compact_cooldown_ = 16;  // grow instead of thrashing!
    } else if (compact_cooldown_ > 0) {
      compact_cooldown_--;
    }
    int extra = (needed + 512) - pool.max_len;
    pool.vm = mx::concatenate({pool.vm, mx::zeros({pool.max_slots, 1, 1, extra}, mx::bool_)}, 3);
    for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      pool.k[i] = mx::concatenate({pool.k[i], mx::zeros({pool.max_slots, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
      pool.v[i] = mx::concatenate({pool.v[i], mx::zeros({pool.max_slots, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
    }
    pool.max_len += extra;
    mx::eval(pool.vm);
    mx::eval(pool.k);
    mx::eval(pool.v);
  }

  void pool_free(const std::vector<int>& slots) {
    if (!pool.active || slots.empty()) return;
    mx::array zrow = mx::zeros({1, 1, 1, pool.max_len}, mx::bool_);
    for (int s : slots) {
      if (s < 0 || s >= pool.max_slots) continue;
      pool.wptr[s] = 0;
      pool.rope[s] = 0;
      pool.cur_tok[s] = PAD_ID;
      pool.fence[s] = 0;
      pool.fed[s] = 0;
      pool.decoding[s] = false;
      pool.outs[s].clear();
      pool.out_logps[s].clear();
      pool.vm = mx::slice_update(pool.vm, zrow, {s, 0, 0, 0}, {s + 1, 1, 1, pool.max_len});
    }
    mx::eval(pool.vm);
  }

  // Prefill a mixed batch of brand-new Turn-1 slots (wptr==0) and continuing Turn t+1 slots (wptr>0)!
  // Returns prefill_ms and emits SLOT_DONE immediately for any slot whose first token already ends the turn.
  double pool_prefill(
      const std::vector<int>& slots, const std::vector<float>& temps,
      const std::vector<int>& max_news, const std::vector<std::vector<int>>& deltas) {
    auto t0 = mrl::Clock::now();
    const int n = static_cast<int>(slots.size());
    if (n == 0) return 0.0;

    std::vector<int> new_idx, cont_idx;
    for (int j = 0; j < n; ++j) {
      int s = slots[j];
      pool.temp[s] = temps[j];
      pool.max_new[s] = max_news[j];
      pool.fence[s] = 0;
      pool.fed[s] = 0;
      pool.outs[s].clear();
      pool.out_logps[s].clear();
      if (pool.wptr[s] == 0) new_idx.push_back(j);
      else cont_idx.push_back(j);
    }

    auto emit_slot_done = [&](int s) {
      std::cout << "SLOT_DONE " << s << ' ' << pool.fed[s];
      for (int tid : pool.outs[s]) std::cout << ' ' << tid;
      std::cout << "\nSLOT_LOGP " << s;
      std::cout << std::fixed << std::setprecision(4);
      for (float lp : pool.out_logps[s]) std::cout << ' ' << lp;
      std::cout << "\n" << std::flush;
    };

    auto finish_first_tok = [&](int s, int tok_id, float tok_lp) {
      pool.cur_tok[s] = tok_id;
      if (tok_id == EOS1 || tok_id == EOS2) {
        pool.decoding[s] = false;
        emit_slot_done(s);
      } else {
        pool.outs[s].push_back(tok_id);
        pool.out_logps[s].push_back(tok_lp);
        if (is_fence_tok(tok_id) && ++pool.fence[s] >= 2) {
          pool.decoding[s] = false;
          emit_slot_done(s);
        } else {
          pool.decoding[s] = true;
        }
      }
    };

    auto run_group = [&](const std::vector<int>& gidx, bool is_new) {
      int ng = static_cast<int>(gidx.size());
      if (ng == 0) return;
      int hist = 0, max_d = 0;
      std::vector<int> gslots(ng);
      for (int k = 0; k < ng; ++k) {
        int j = gidx[k];
        int s = slots[j];
        gslots[k] = s;
        if (!is_new) hist = std::max(hist, pool.wptr[s]);
        max_d = std::max(max_d, static_cast<int>(deltas[j].size()));
      }
      if (max_d == 0) return;
      pool_ensure_cap(hist + max_d + 64);
      if (!is_new) {
        hist = 0;
        for (int k = 0; k < ng; ++k) hist = std::max(hist, pool.wptr[gslots[k]]);
      }

      bool did_tree = false;
      mx::array logits0{0};
      // Fast SYS_PROMPT Prefix-KV Reuse for brand-new Turn-1 slots (skips ~90-tok SYS_PROMPT on ALL 240 rollouts!)
      bool did_prefix_reuse = false;
      if (is_new && warm_prefix.len >= 32) {
        int plen = warm_prefix.len;
        bool all_match = true;
        for (int k = 0; k < ng; ++k) {
          const auto& d = deltas[gidx[k]];
          if (static_cast<int>(d.size()) <= plen ||
              !std::equal(warm_prefix.ids.begin(), warm_prefix.ids.end(), d.begin())) {
            all_match = false;
            break;
          }
        }
        if (all_match) {
          did_prefix_reuse = true;
          if (warm_prefix.lora_ver != lora_ver_counter) prefix_warm(warm_prefix.ids);
          int max_suf = 0;
          for (int k = 0; k < ng; ++k) max_suf = std::max(max_suf, static_cast<int>(deltas[gidx[k]].size()) - plen);
          pool_ensure_cap(plen + max_suf + 64);

          // Broadcast warm_prefix KV into [0 .. plen) for gslots via O(1) mx::where
          std::vector<uint8_t> um(pool.max_slots, 0);
          for (int k = 0; k < ng; ++k) um[gslots[k]] = 1;
          mx::array um_a = mx::reshape(mx::astype(mx::array(um.data(), {pool.max_slots}, mx::uint8), mx::bool_), {pool.max_slots, 1, 1, 1});
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            mx::array kp_b = mx::broadcast_to(warm_prefix.k_pref[i], {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
            mx::array vp_b = mx::broadcast_to(warm_prefix.v_pref[i], {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
            mx::array ok_p = mx::slice(pool.k[i], {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
            mx::array ov_p = mx::slice(pool.v[i], {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
            pool.k[i] = mx::slice_update(pool.k[i], mx::where(um_a, kp_b, ok_p), {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
            pool.v[i] = mx::slice_update(pool.v[i], mx::where(um_a, vp_b, ov_p), {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
          }
          mx::array ovm_p = mx::slice(pool.vm, {0, 0, 0, 0}, {pool.max_slots, 1, 1, plen});
          pool.vm = mx::slice_update(pool.vm, mx::where(um_a, mx::ones({pool.max_slots, 1, 1, plen}, mx::bool_), ovm_p), {0, 0, 0, 0}, {pool.max_slots, 1, 1, plen});

          // Deduplicate task suffixes (K=4 Tree-Prefix Fork on the suffix!)
          std::vector<int> u_first, g_of(ng, 0);
          for (int k = 0; k < ng; ++k) {
            int j = gidx[k];
            int found = -1;
            for (int u = 0; u < static_cast<int>(u_first.size()); ++u) {
              if (deltas[j] == deltas[gidx[u_first[u]]]) { found = u; break; }
            }
            if (found < 0) { found = static_cast<int>(u_first.size()); u_first.push_back(k); }
            g_of[k] = found;
          }
          int U = static_cast<int>(u_first.size());
          std::vector<int> u_flat(U * max_suf, PAD_ID), u_pad(U, 0), u_rope(U, 0);
          for (int u = 0; u < U; ++u) {
            const auto& d = deltas[gidx[u_first[u]]];
            int slen = static_cast<int>(d.size()) - plen;
            int pad = max_suf - slen;
            u_pad[u] = pad;
            u_rope[u] = plen - pad;
            std::copy(d.begin() + plen, d.end(), u_flat.begin() + u * max_suf + pad);
          }
          mx::array u_inp = mx::array(u_flat.data(), {U, max_suf}, mx::int32);
          mx::array u_pad_arr = mx::reshape(mx::array(u_pad.data(), {U}, mx::int32), {U, 1, 1, 1});
          mx::array u_rope_off = mx::array(u_rope.data(), {U}, mx::int32);
          mx::array q_i = mx::reshape(mx::arange(0, max_suf, mx::int32), {1, 1, max_suf, 1});
          mx::array k_i = mx::reshape(mx::arange(0, max_suf, mx::int32), {1, 1, 1, max_suf});
          mx::array u_dvalid = mx::greater_equal(k_i, u_pad_arr);
          mx::array u_dok = mx::logical_or(
              mx::logical_and(mx::less_equal(k_i, q_i), mx::greater_equal(k_i, u_pad_arr)),
              mx::logical_and(mx::less(q_i, u_pad_arr), mx::equal(k_i, q_i)));
          mx::array u_pmask = mx::concatenate({mx::ones({U, 1, max_suf, plen}, mx::bool_), u_dok}, 3);

          mx::array xu = mx::take(eng.embed_w, u_inp, 0);
          std::vector<mx::array> uk_list, uv_list;
          uk_list.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          uv_list.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            const auto& L = eng.layers[i];
            mx::array h = mx::fast::rms_norm(xu, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
            mx::array qkv = L.w_qkv.forward(h);
            mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {U, max_suf, mrl::MiniCPM5Engine::Q_DIM}), {U, max_suf, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {U, max_suf, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {U, max_suf, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {U, max_suf, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {U, max_suf, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, u_rope_off);
            k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, u_rope_off);
            uk_list.push_back(k);
            uv_list.push_back(v);
            mx::array kp_u = mx::broadcast_to(warm_prefix.k_pref[i], {U, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
            mx::array vp_u = mx::broadcast_to(warm_prefix.v_pref[i], {U, mrl::MiniCPM5Engine::N_KV, plen, mrl::MiniCPM5Engine::HEAD_DIM});
            mx::array o = eng.sdpa_compat(q, mx::concatenate({kp_u, k}, 2), mx::concatenate({vp_u, v}, 2), eng.ATTN_SCALE, "", true, u_pmask);
            o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {U, max_suf, mrl::MiniCPM5Engine::Q_DIM});
            xu = mx::add(xu, L.w_o.forward(o));
            mx::array h2 = mx::fast::rms_norm(xu, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
            xu = mx::add(xu, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
          }
          mx::array hl = mx::fast::rms_norm(mx::slice(xu, {0, max_suf - 1, 0}, {U, max_suf, mrl::MiniCPM5Engine::D_MODEL}), eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
          mx::array u_lg = mx::squeeze(eng.lm_head.forward(hl), 1);
          mx::array g_arr = mx::array(g_of.data(), {ng}, mx::int32);
          logits0 = mx::take(u_lg, g_arr, 0);

          std::vector<int> rmap(pool.max_slots, 0);
          for (int k = 0; k < ng; ++k) rmap[gslots[k]] = g_of[k];
          mx::array rmap_a = mx::array(rmap.data(), {pool.max_slots}, mx::int32);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            mx::array ok_s = mx::slice(pool.k[i], {0, 0, plen, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen + max_suf, mrl::MiniCPM5Engine::HEAD_DIM});
            mx::array ov_s = mx::slice(pool.v[i], {0, 0, plen, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen + max_suf, mrl::MiniCPM5Engine::HEAD_DIM});
            pool.k[i] = mx::slice_update(pool.k[i], mx::where(um_a, mx::take(uk_list[i], rmap_a, 0), ok_s), {0, 0, plen, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen + max_suf, mrl::MiniCPM5Engine::HEAD_DIM});
            pool.v[i] = mx::slice_update(pool.v[i], mx::where(um_a, mx::take(uv_list[i], rmap_a, 0), ov_s), {0, 0, plen, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, plen + max_suf, mrl::MiniCPM5Engine::HEAD_DIM});
          }
          mx::array ovm_s = mx::slice(pool.vm, {0, 0, 0, plen}, {pool.max_slots, 1, 1, plen + max_suf});
          pool.vm = mx::slice_update(pool.vm, mx::where(um_a, mx::take(u_dvalid, rmap_a, 0), ovm_s), {0, 0, 0, plen}, {pool.max_slots, 1, 1, plen + max_suf});
          for (int k = 0; k < ng; ++k) {
            int s = gslots[k];
            pool.wptr[s] = plen + max_suf;
            pool.rope[s] = static_cast<int>(deltas[gidx[k]].size());
          }
          did_tree = true;
        }
      }

      // Fast Tree-Prefix Fork for brand-new Turn-1 batches with shared prompts (e.g. K=4)!
      if (!did_prefix_reuse && is_new && ng >= 4) {
        std::vector<int> u_first, g_of(ng, 0);
        for (int k = 0; k < ng; ++k) {
          int j = gidx[k];
          int found = -1;
          for (int u = 0; u < static_cast<int>(u_first.size()); ++u) {
            if (deltas[j] == deltas[gidx[u_first[u]]]) { found = u; break; }
          }
          if (found < 0) { found = static_cast<int>(u_first.size()); u_first.push_back(k); }
          g_of[k] = found;
        }
        int U = static_cast<int>(u_first.size());
        if (U <= ng / 2) {
          did_tree = true;
          std::vector<int> u_flat(U * max_d, PAD_ID), u_pad(U, 0), u_rope(U, 0);
          for (int u = 0; u < U; ++u) {
            const auto& d = deltas[gidx[u_first[u]]];
            int pad = max_d - static_cast<int>(d.size());
            u_pad[u] = pad;
            u_rope[u] = -pad;
            std::copy(d.begin(), d.end(), u_flat.begin() + u * max_d + pad);
          }
          mx::array u_inp = mx::array(u_flat.data(), {U, max_d}, mx::int32);
          mx::array u_pad_arr = mx::reshape(mx::array(u_pad.data(), {U}, mx::int32), {U, 1, 1, 1});
          mx::array u_rope_off = mx::array(u_rope.data(), {U}, mx::int32);
          mx::array q_i = mx::reshape(mx::arange(0, max_d, mx::int32), {1, 1, max_d, 1});
          mx::array k_i = mx::reshape(mx::arange(0, max_d, mx::int32), {1, 1, 1, max_d});
          mx::array u_dvalid = mx::greater_equal(k_i, u_pad_arr);
          mx::array u_dok = mx::logical_or(
              mx::logical_and(mx::less_equal(k_i, q_i), mx::greater_equal(k_i, u_pad_arr)),
              mx::logical_and(mx::less(q_i, u_pad_arr), mx::equal(k_i, q_i)));

          mx::array xu = mx::take(eng.embed_w, u_inp, 0);
          std::vector<mx::array> uk_list, uv_list;
          uk_list.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          uv_list.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            const auto& L = eng.layers[i];
            mx::array h = mx::fast::rms_norm(xu, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
            mx::array qkv = L.w_qkv.forward(h);
            mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {U, max_d, mrl::MiniCPM5Engine::Q_DIM}), {U, max_d, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {U, max_d, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {U, max_d, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {U, max_d, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {U, max_d, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, u_rope_off);
            k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, u_rope_off);
            uk_list.push_back(k);
            uv_list.push_back(v);
            mx::array o = eng.sdpa_compat(q, k, v, eng.ATTN_SCALE, "", true, u_dok);
            o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {U, max_d, mrl::MiniCPM5Engine::Q_DIM});
            xu = mx::add(xu, L.w_o.forward(o));
            mx::array h2 = mx::fast::rms_norm(xu, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
            xu = mx::add(xu, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
          }
          mx::array hl = mx::fast::rms_norm(mx::slice(xu, {0, max_d - 1, 0}, {U, max_d, mrl::MiniCPM5Engine::D_MODEL}), eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
          mx::array u_lg = mx::squeeze(eng.lm_head.forward(hl), 1);
          mx::array g_arr = mx::array(g_of.data(), {ng}, mx::int32);
          logits0 = mx::take(u_lg, g_arr, 0);

          // Vectorized O(1)-depth scatter of forked KV into pool rows (replaces ng*84 sequential slice_updates!)
          bool full_contig = (ng == pool.max_slots);
          if (full_contig) {
            for (int k = 0; k < ng; ++k) if (gslots[k] != k) { full_contig = false; break; }
          }
          if (full_contig) {
            for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
              pool.k[i] = mx::slice_update(pool.k[i], mx::take(uk_list[i], g_arr, 0), {0, 0, 0, 0}, {ng, mrl::MiniCPM5Engine::N_KV, max_d, mrl::MiniCPM5Engine::HEAD_DIM});
              pool.v[i] = mx::slice_update(pool.v[i], mx::take(uv_list[i], g_arr, 0), {0, 0, 0, 0}, {ng, mrl::MiniCPM5Engine::N_KV, max_d, mrl::MiniCPM5Engine::HEAD_DIM});
            }
            pool.vm = mx::slice_update(pool.vm, mx::take(u_dvalid, g_arr, 0), {0, 0, 0, 0}, {ng, 1, 1, max_d});
          } else {
            std::vector<int> rmap(pool.max_slots, 0);
            std::vector<uint8_t> um(pool.max_slots, 0);
            for (int k = 0; k < ng; ++k) { rmap[gslots[k]] = g_of[k]; um[gslots[k]] = 1; }
            mx::array rmap_a = mx::array(rmap.data(), {pool.max_slots}, mx::int32);
            mx::array um_a = mx::reshape(mx::astype(mx::array(um.data(), {pool.max_slots}, mx::uint8), mx::bool_), {pool.max_slots, 1, 1, 1});
            for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
              mx::array ok_sl = mx::slice(pool.k[i], {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, max_d, mrl::MiniCPM5Engine::HEAD_DIM});
              mx::array ov_sl = mx::slice(pool.v[i], {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, max_d, mrl::MiniCPM5Engine::HEAD_DIM});
              pool.k[i] = mx::slice_update(pool.k[i], mx::where(um_a, mx::take(uk_list[i], rmap_a, 0), ok_sl), {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, max_d, mrl::MiniCPM5Engine::HEAD_DIM});
              pool.v[i] = mx::slice_update(pool.v[i], mx::where(um_a, mx::take(uv_list[i], rmap_a, 0), ov_sl), {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, max_d, mrl::MiniCPM5Engine::HEAD_DIM});
            }
            mx::array ovm = mx::slice(pool.vm, {0, 0, 0, 0}, {pool.max_slots, 1, 1, max_d});
            pool.vm = mx::slice_update(pool.vm, mx::where(um_a, mx::take(u_dvalid, rmap_a, 0), ovm), {0, 0, 0, 0}, {pool.max_slots, 1, 1, max_d});
          }
          for (int k = 0; k < ng; ++k) {
            int s = gslots[k];
            pool.wptr[s] = max_d;
            pool.rope[s] = static_cast<int>(deltas[gidx[k]].size());
          }
        }
      }

      if (!did_tree) {
        // Varlen Zero-Padding Packed Prefill: packs all ng slots' real tokens into [1, total_toks] so
        // ALL 42-layer BF16 GEMMs (w_qkv, w_o, w_gate_up, w_down) run with 0.00% padding waste, AND each
        // slot only attends to its OWN pool.wptr[s] history (no max_hist blowup, no 2-bucket double reads)!
        std::vector<int> flat_ids, offs(ng), lens(ng), ws_v(ng), last_pos(ng);
        int total_toks = 0;
        for (int k = 0; k < ng; ++k) {
          const auto& d = deltas[gidx[k]];
          offs[k] = total_toks;
          lens[k] = static_cast<int>(d.size());
          ws_v[k] = is_new ? 0 : pool.wptr[gslots[k]];
          total_toks += lens[k];
          last_pos[k] = total_toks - 1;
          flat_ids.insert(flat_ids.end(), d.begin(), d.end());
        }
        if (!is_new) {
          pool.pf_cont_groups++;
          pool.pf_cont_pad_toks += total_toks;
          pool.pf_cont_real_toks += total_toks;
          int avg_w = 0;
          for (int k = 0; k < ng; ++k) avg_w += ws_v[k];
          pool.pf_cont_hist_sum += (avg_w / std::max(1, ng));
        }
        std::vector<mx::array> slot_masks;
        slot_masks.reserve(ng);
        for (int k = 0; k < ng; ++k) {
          int lk = lens[k], ws = ws_v[k], s = gslots[k];
          mx::array qi = mx::reshape(mx::arange(0, lk, mx::int32), {1, 1, lk, 1});
          mx::array ki = mx::reshape(mx::arange(0, lk, mx::int32), {1, 1, 1, lk});
          mx::array causal = mx::less_equal(ki, qi);
          if (ws > 0) {
            mx::array hv = mx::slice(pool.vm, {s, 0, 0, 0}, {s + 1, 1, 1, ws});
            slot_masks.push_back(mx::concatenate({mx::broadcast_to(hv, {1, 1, lk, ws}), causal}, 3));
          } else {
            slot_masks.push_back(causal);
          }
        }

        std::vector<std::vector<mx::array>> sk_l(ng), sv_l(ng);
        for (int k = 0; k < ng; ++k) {
          sk_l[k].reserve(mrl::MiniCPM5Engine::N_LAYERS);
          sv_l[k].reserve(mrl::MiniCPM5Engine::N_LAYERS);
        }
        mx::array inp = mx::array(flat_ids.data(), {1, total_toks}, mx::int32);
        mx::array xb = mx::take(eng.embed_w, inp, 0);
        mx::array hb = mx::fast::rms_norm(xb, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          const auto& L = eng.layers[i];
          mx::array qkv = L.w_qkv.forward(hb);
          std::vector<mx::array> o_parts;
          o_parts.reserve(ng);
          for (int k = 0; k < ng; ++k) {
            int off = offs[k], lk = lens[k], ws = ws_v[k], s = gslots[k];
            mx::array qk = mx::transpose(mx::reshape(mx::slice(qkv, {0, off, 0}, {1, off + lk, mrl::MiniCPM5Engine::Q_DIM}), {1, lk, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array kk = mx::transpose(mx::reshape(mx::slice(qkv, {0, off, mrl::MiniCPM5Engine::Q_DIM}, {1, off + lk, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {1, lk, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array vk = mx::transpose(mx::reshape(mx::slice(qkv, {0, off, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {1, off + lk, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {1, lk, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            qk = mx::fast::rope(qk, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, pool.rope[s]);
            kk = mx::fast::rope(kk, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, pool.rope[s]);
            sk_l[k].push_back(kk);
            sv_l[k].push_back(vk);
            mx::array k_att = kk, v_att = vk;
            if (ws > 0) {
              mx::array kh = mx::slice(pool.k[i], {s, 0, 0, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, ws, mrl::MiniCPM5Engine::HEAD_DIM});
              mx::array vh = mx::slice(pool.v[i], {s, 0, 0, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, ws, mrl::MiniCPM5Engine::HEAD_DIM});
              k_att = mx::concatenate({kh, kk}, 2);
              v_att = mx::concatenate({vh, vk}, 2);
            }
            mx::array ok = eng.sdpa_compat(qk, k_att, v_att, eng.ATTN_SCALE, "", true, slot_masks[k]);
            o_parts.push_back(mx::reshape(mx::transpose(ok, {0, 2, 1, 3}), {1, lk, mrl::MiniCPM5Engine::Q_DIM}));
          }
          mx::array o_flat = (ng == 1) ? o_parts[0] : mx::concatenate(o_parts, 1);
          auto [x1, h2] = eng.fused_res_rmsnorm(xb, L.w_o.forward(o_flat), L.post_norm);
          xb = x1;
          const mx::array& nw = (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) ? eng.layers[i + 1].in_norm : eng.final_norm;
          auto [x2, h_next] = eng.fused_res_rmsnorm(xb, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))), nw);
          xb = x2;
          hb = h_next;
        }
        mx::array hl = mx::take(mx::squeeze(hb, 0), mx::array(last_pos.data(), {ng}, mx::int32), 0);
        logits0 = eng.lm_head.forward(hl);

        // Zero-alias per-slot in-place KV scatter at each slot's OWN ws (creates ZERO gaps in pool.k/v!)
        for (int k = 0; k < ng; ++k) {
          int s = gslots[k], ws = ws_v[k], lk = lens[k];
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            pool.k[i] = mx::slice_update(pool.k[i], sk_l[k][i], {s, 0, ws, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, ws + lk, mrl::MiniCPM5Engine::HEAD_DIM});
            pool.v[i] = mx::slice_update(pool.v[i], sv_l[k][i], {s, 0, ws, 0}, {s + 1, mrl::MiniCPM5Engine::N_KV, ws + lk, mrl::MiniCPM5Engine::HEAD_DIM});
          }
          pool.vm = mx::slice_update(pool.vm, mx::ones({1, 1, 1, lk}, mx::bool_), {s, 0, 0, ws}, {s + 1, 1, 1, ws + lk});
          pool.wptr[s] = ws + lk;
          pool.rope[s] += lk;
        }
      }

      std::vector<float> inv_t(ng);
      for (int k = 0; k < ng; ++k) inv_t[k] = (pool.temp[gslots[k]] <= 1e-5f) ? 0.0f : (1.0f / pool.temp[gslots[k]]);
      bool all_greedy = std::all_of(inv_t.begin(), inv_t.end(), [](float t) { return t == 0.0f; });
      mx::array inv_arr = mx::array(inv_t.data(), {ng}, mx::float32);
      mx::array greedy = mx::astype(mx::argmax(logits0, -1), mx::int32);
      mx::array tok0 = all_greedy
          ? greedy
          : mx::where(mx::greater(inv_arr, mx::array(0.0f)),
                      mx::astype(mx::random::categorical(mx::multiply(mx::astype(logits0, mx::float32), mx::reshape(inv_arr, {ng, 1}))), mx::int32),
                      greedy);
      mx::array lp0 = gather_logp_2d(logits0, tok0, inv_arr);
      mx::eval({tok0, lp0});
      const int* ptr = tok0.data<int>();
      const float* lptr = lp0.data<float>();
      for (int k = 0; k < ng; ++k) finish_first_tok(gslots[k], ptr[k], lptr[k]);
    };

    pool.pf_calls++;
    auto tn0 = mrl::Clock::now();
    run_group(new_idx, true);
    pool.pf_new_s += mrl::elapsed_s(tn0);
    auto tc_start = mrl::Clock::now();
    // Varlen Zero-Padding Packed Prefill handles ALL cont_idx slots in ONE single 42-layer pass with 0% padding!
    run_group(cont_idx, false);
    pool.pf_cont_s += mrl::elapsed_s(tc_start);
    auto te0 = mrl::Clock::now();
    // Single fused eval of pool KV once per POOL_PREFILL (eliminates 2-3x redundant 2.2GB KV barriers!)
    mx::eval(pool.vm);
    mx::eval(pool.k);
    mx::eval(pool.v);
    pool.pf_eval_s += mrl::elapsed_s(te0);
    return mrl::elapsed_s(t0) * 1000.0;
  }

  // Run up to n_steps continuous-batching decode steps on ALL active pool slots!
  // Streams SLOT_DONE immediately on EOS/STOP_FENCE so Sandbox runs on CPU while GPU keeps decoding!
  std::pair<double, int> pool_decode_tick(int n_steps) {
    auto t0 = mrl::Clock::now();
    std::vector<int> act;
    act.reserve(pool.max_slots);
    int col_base = 0;
    for (int s = 0; s < pool.max_slots; ++s) {
      if (pool.decoding[s]) {
        act.push_back(s);
        col_base = std::max(col_base, pool.wptr[s]);
      }
    }
    const int n_act = static_cast<int>(act.size());
    if (n_act == 0) return {0.0, 0};

    pool_ensure_cap(col_base + n_steps + 16);
    // Recompute col_base in case compact_pool_left() shifted valid columns back to 0!
    col_base = 0;
    for (int s : act) col_base = std::max(col_base, pool.wptr[s]);
    if (col_base + n_steps + 4 > pool.max_len) {
      int extra = (col_base + n_steps + 256) - pool.max_len;
      pool.vm = mx::concatenate({pool.vm, mx::zeros({pool.max_slots, 1, 1, extra}, mx::bool_)}, 3);
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        pool.k[i] = mx::concatenate({pool.k[i], mx::zeros({pool.max_slots, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
        pool.v[i] = mx::concatenate({pool.v[i], mx::zeros({pool.max_slots, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
      }
      pool.max_len += extra;
      mx::eval(pool.vm);
      mx::eval(pool.k);
      mx::eval(pool.v);
    }
    // Zero-Copy Full-Pool Fast Path: when > 50% of slots are decoding (e.g. 17..32 on Jarvis = same 2x16-row
    // Metal Q4 tile cost as 32!), run all max_slots in-place with ZERO gather/scatter KV copies!
    std::vector<bool> was_active(pool.max_slots, false);
    for (int s : act) was_active[s] = true;
    const bool full_pool = (n_act > pool.max_slots / 2);
    if (full_pool && n_act < pool.max_slots) {
      act.resize(pool.max_slots);
      for (int s = 0; s < pool.max_slots; ++s) act[s] = s;
    }
    const int run_B = static_cast<int>(act.size());
    mx::array act_idx = mx::array(act.data(), {run_B}, mx::int32);

    std::vector<mx::array> wk, wv;
    wk.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    wv.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    int cap_end = col_base + n_steps + 4;
    if (full_pool) {
      // std::move keeps refcount==1 -> MLX donates pool.k/v buffers IN-PLACE with ZERO 1.37GB copy!
      wk = std::move(pool.k);
      wv = std::move(pool.v);
    } else {
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        wk.push_back(mx::take(mx::slice(pool.k[i], {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, cap_end, mrl::MiniCPM5Engine::HEAD_DIM}), act_idx, 0));
        wv.push_back(mx::take(mx::slice(pool.v[i], {0, 0, 0, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, cap_end, mrl::MiniCPM5Engine::HEAD_DIM}), act_idx, 0));
      }
    }
    mx::array wvm = full_pool
        ? mx::slice(pool.vm, {0, 0, 0, 0}, {pool.max_slots, 1, 1, cap_end})
        : mx::take(mx::slice(pool.vm, {0, 0, 0, 0}, {pool.max_slots, 1, 1, cap_end}), act_idx, 0);
    // Pre-mark [col_base .. col_base + n_steps) valid during tick; exact per-slot dec_valid committed at tick end!
    wvm = mx::slice_update(wvm, mx::ones({run_B, 1, 1, n_steps}, mx::bool_), {0, 0, 0, col_base}, {run_B, 1, 1, col_base + n_steps});

    std::vector<int> ctok_v(run_B, PAD_ID);
    std::vector<float> inv_t(run_B, 0.0f);
    std::vector<bool> done_local(run_B, false);
    for (int b = 0; b < run_B; ++b) {
      int s = act[b];
      if (!was_active[s]) {
        done_local[b] = true;
      } else {
        ctok_v[b] = pool.cur_tok[s];
        inv_t[b] = (pool.temp[s] <= 1e-5f) ? 0.0f : (1.0f / pool.temp[s]);
      }
    }
    bool all_greedy = std::all_of(inv_t.begin(), inv_t.end(), [](float t) { return t == 0.0f; });
    mx::array cur_tok = mx::array(ctok_v.data(), {run_B}, mx::int32);
    mx::array inv_arr = mx::array(inv_t.data(), {run_B}, mx::float32);

    std::vector<uint8_t> dec_valid(run_B * n_steps, 0);
    const int sync_chunk = std::min(16, n_steps);
    std::vector<mx::array> pending;
    pending.reserve(sync_chunk);
    std::vector<mx::array> pending_lp;
    pending_lp.reserve(sync_chunk);
    std::vector<int> pending_step;
    pending_step.reserve(sync_chunk);

    int steps_run = 0;
    int rope_off_step = 0;
    constexpr int SPEC_K = 4;
    mx::array spec_q_i = mx::reshape(mx::arange(0, SPEC_K, mx::int32), {1, 1, SPEC_K, 1});
    mx::array spec_k_i = mx::reshape(mx::arange(0, SPEC_K, mx::int32), {1, 1, 1, SPEC_K});
    mx::array spec_causal = mx::less_equal(spec_k_i, spec_q_i);

    for (int st = 0; st < n_steps; ) {
      if (std::all_of(done_local.begin(), done_local.end(), [](bool d) { return d; })) break;

      // Majority-Hit K=4 N-Gram Speculative Decoding inside continuous SlotPool when run_B <= 8!
      bool use_spec = false;
      std::vector<int> block_ids, sp_rope;
      if (run_B <= 8 && pending.empty() && (st + SPEC_K) <= n_steps) {
        block_ids.assign(run_B * SPEC_K, PAD_ID);
        sp_rope.assign(run_B, 0);
        int hit_cnt = 0;
        for (int b = 0; b < run_B; ++b) {
          int s = act[b];
          int ct = pool.cur_tok[s];
          auto [hit, d3] = draft_3(pool.outs[s], ct);
          if (hit) hit_cnt++;
          block_ids[b * SPEC_K + 0] = ct;
          block_ids[b * SPEC_K + 1] = d3[0];
          block_ids[b * SPEC_K + 2] = d3[1];
          block_ids[b * SPEC_K + 3] = d3[2];
          sp_rope[b] = pool.rope[s];
        }
        if (hit_cnt * 2 >= run_B) use_spec = true;
      }

      if (use_spec) {
        int pos = col_base + st;
        int next_pos = pos + SPEC_K;
        steps_run = st + SPEC_K;
        mx::array inp_blk = mx::array(block_ids.data(), {run_B, SPEC_K}, mx::int32);
        mx::array spec_rope_off = mx::array(sp_rope.data(), {run_B}, mx::int32);
        mx::array hist_vm = mx::broadcast_to(mx::slice(wvm, {0, 0, 0, 0}, {run_B, 1, 1, pos}), {run_B, 1, SPEC_K, pos});
        mx::array blk_vm = mx::broadcast_to(spec_causal, {run_B, 1, SPEC_K, SPEC_K});
        std::optional<mx::array> sp_mask = mx::concatenate({hist_vm, blk_vm}, 3);
        mx::array xd = mx::take(eng.embed_w, inp_blk, 0);
        mx::array hd = mx::fast::rms_norm(xd, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          const auto& L = eng.layers[i];
          mx::array qkv = L.w_qkv.forward(hd);
          mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {run_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM}), {run_B, SPEC_K, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {run_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {run_B, SPEC_K, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {run_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {run_B, SPEC_K, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, spec_rope_off);
          k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, spec_rope_off);
          wk[i] = mx::slice_update(wk[i], k, {0, 0, pos, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
          wv[i] = mx::slice_update(wv[i], v, {0, 0, pos, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array o = eng.sdpa_compat(
              q,
              mx::slice(wk[i], {0, 0, 0, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
              mx::slice(wv[i], {0, 0, 0, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
              eng.ATTN_SCALE, "", true, sp_mask);
          mx::array attn_out = L.w_o.forward(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {run_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM}));
          auto [x1, h_mlp] = eng.fused_res_rmsnorm(xd, attn_out, L.post_norm);
          xd = x1;
          mx::array mlp_out = L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h_mlp)));
          const mx::array& nw = (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) ? eng.layers[i + 1].in_norm : eng.final_norm;
          auto [x2, h_next] = eng.fused_res_rmsnorm(xd, mlp_out, nw);
          xd = x2;
          hd = h_next;
        }
        mx::array lg_blk = eng.lm_head.forward(hd);
        mx::array pred_blk = all_greedy
            ? mx::astype(mx::argmax(lg_blk, -1), mx::int32)
            : mx::where(
                mx::reshape(mx::greater(inv_arr, mx::array(0.0f)), {run_B, 1}),
                mx::astype(mx::random::categorical(mx::multiply(mx::astype(lg_blk, mx::float32), mx::reshape(inv_arr, {run_B, 1, 1}))), mx::int32),
                mx::astype(mx::argmax(lg_blk, -1), mx::int32));
        mx::array lp_blk = gather_logp_3d(lg_blk, pred_blk, inv_arr);
        mx::eval({pred_blk, lp_blk});
        const int* pptr = pred_blk.data<int>();
        const float* lptr = lp_blk.data<float>();
        std::vector<uint8_t> bvu(run_B * SPEC_K, 0);
        std::vector<int> next_tv(run_B, PAD_ID);
        for (int b = 0; b < run_B; ++b) {
          int s = act[b];
          if (done_local[b]) { next_tv[b] = pool.cur_tok[s]; continue; }
          for (int j = 0; j < SPEC_K; ++j) {
            bvu[b * SPEC_K + j] = 1;
            dec_valid[b * n_steps + st + j] = 1;
            pool.fed[s]++;
            pool.rope[s]++;
            int pt = pptr[b * SPEC_K + j];
            float plp = lptr[b * SPEC_K + j];
            if (pt == EOS1 || pt == EOS2) {
              done_local[b] = true;
              pool.decoding[s] = false;
              break;
            }
            pool.outs[s].push_back(pt);
            pool.out_logps[s].push_back(plp);
            pool.cur_tok[s] = pt;
            bool no_fence = !stop_fence_ids.empty() && pool.fence[s] == 0 && pool.outs[s].size() >= 64;
            if ((is_fence_tok(pt) && ++pool.fence[s] >= 2) || no_fence || is_repeat_loop(pool.outs[s]) || static_cast<int>(pool.outs[s].size()) >= pool.max_new[s]) {
              done_local[b] = true;
              pool.decoding[s] = false;
              break;
            }
            if (j + 1 < SPEC_K && pt != block_ids[b * SPEC_K + j + 1]) break;
          }
          next_tv[b] = pool.cur_tok[s];
          if (done_local[b]) {
            index_ngrams(pool.outs[s]);
            std::cout << "SLOT_DONE " << s << ' ' << pool.fed[s];
            for (int tid : pool.outs[s]) std::cout << ' ' << tid;
            std::cout << "\nSLOT_LOGP " << s << std::fixed << std::setprecision(4);
            for (float lp : pool.out_logps[s]) std::cout << ' ' << lp;
            std::cout << "\n" << std::flush;
          }
        }
        mx::array bv_arr = mx::astype(mx::reshape(mx::array(bvu.data(), {run_B, SPEC_K}, mx::uint8), {run_B, 1, 1, SPEC_K}), mx::bool_);
        wvm = mx::slice_update(wvm, bv_arr, {0, 0, 0, pos}, {run_B, 1, 1, next_pos});
        cur_tok = mx::array(next_tv.data(), {run_B}, mx::int32);
        st += SPEC_K;
        continue;
      }

      int pos = col_base + st;
      int next_pos = pos + 1;
      steps_run = st + 1;

      std::vector<int> r_cur(run_B);
      for (int b = 0; b < run_B; ++b) r_cur[b] = pool.rope[act[b]] + rope_off_step;
      mx::array dec_rope_off = mx::array(r_cur.data(), {run_B}, mx::int32);
      mx::array xd = mx::reshape(mx::take(eng.embed_w, cur_tok, 0), {run_B, 1, mrl::MiniCPM5Engine::D_MODEL});
      mx::array hd = mx::fast::rms_norm(xd, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
      std::optional<mx::array> dec_mask = mx::slice(wvm, {0, 0, 0, 0}, {run_B, 1, 1, next_pos});

      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        const auto& L = eng.layers[i];
        mx::array qkv = L.w_qkv.forward(hd);
        auto qkv_outs = eng.qkv_rope_kernel(
            {qkv, dec_rope_off},
            {{run_B, mrl::MiniCPM5Engine::N_HEADS, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {run_B, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {run_B, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM}},
            {qkv.dtype(), qkv.dtype(), qkv.dtype()},
            {run_B * 20 * 64, 1, 1}, {256, 1, 1},
            {{"T", qkv.dtype()}}, std::nullopt, false, {});
        mx::array q = qkv_outs[0], k = qkv_outs[1], v = qkv_outs[2];
        wk[i] = mx::slice_update(wk[i], k, {0, 0, pos, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        wv[i] = mx::slice_update(wv[i], v, {0, 0, pos, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        mx::array k_sl = mx::slice(wk[i], {0, 0, 0, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        mx::array v_sl = mx::slice(wv[i], {0, 0, 0, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        mx::array o = eng.sdpa_compat(q, k_sl, v_sl, eng.ATTN_SCALE, "", true, dec_mask);
        mx::array attn_out = L.w_o.forward(mx::reshape(o, {run_B, 1, mrl::MiniCPM5Engine::Q_DIM}));
        auto [x1, h_mlp] = eng.fused_res_rmsnorm(xd, attn_out, L.post_norm);
        xd = x1;
        mx::array mlp_out = L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h_mlp)));
        const mx::array& nw = (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) ? eng.layers[i + 1].in_norm : eng.final_norm;
        auto [x2, h_next] = eng.fused_res_rmsnorm(xd, mlp_out, nw);
        xd = x2;
        hd = h_next;
      }
      mx::array lg = mx::squeeze(eng.lm_head.forward(hd), 1);
      mx::array greedy = mx::astype(mx::argmax(lg, -1), mx::int32);
      cur_tok = all_greedy
          ? greedy
          : mx::where(mx::greater(inv_arr, mx::array(0.0f)),
                      mx::astype(mx::random::categorical(mx::multiply(mx::astype(lg, mx::float32), mx::reshape(inv_arr, {run_B, 1}))), mx::int32),
                      greedy);
      mx::array cur_lp = gather_logp_2d(lg, cur_tok, inv_arr);
      pending.push_back(cur_tok);
      pending_lp.push_back(cur_lp);
      pending_step.push_back(st);
      rope_off_step++;

      if ((pending.size() & 3u) == 0u && static_cast<int>(pending.size()) < sync_chunk) {
        mx::async_eval({cur_tok, cur_lp});
      }

      if (static_cast<int>(pending.size()) >= sync_chunk || st == n_steps - 1) {
        std::vector<mx::array> eval_both;
        eval_both.reserve(pending.size() * 2);
        eval_both.insert(eval_both.end(), pending.begin(), pending.end());
        eval_both.insert(eval_both.end(), pending_lp.begin(), pending_lp.end());
        mx::eval(eval_both);
        for (size_t pi = 0; pi < pending.size(); ++pi) {
          const int* ptr = pending[pi].data<int>();
          const float* lptr = pending_lp[pi].data<float>();
          int sc = pending_step[pi];
          for (int b = 0; b < run_B; ++b) {
            if (done_local[b]) continue;
            int s = act[b];
            dec_valid[b * n_steps + sc] = 1;
            pool.fed[s]++;
            pool.rope[s]++;
            pool.cur_tok[s] = ptr[b];
            if (ptr[b] == EOS1 || ptr[b] == EOS2) {
              done_local[b] = true;
              pool.decoding[s] = false;
            } else {
              pool.outs[s].push_back(ptr[b]);
              pool.out_logps[s].push_back(lptr[b]);
              bool no_fence = !stop_fence_ids.empty() && pool.fence[s] == 0 && pool.outs[s].size() >= 64;
              if ((is_fence_tok(ptr[b]) && ++pool.fence[s] >= 2) || no_fence || is_repeat_loop(pool.outs[s]) || static_cast<int>(pool.outs[s].size()) >= pool.max_new[s]) {
                done_local[b] = true;
                pool.decoding[s] = false;
              }
            }
            if (done_local[b]) {
              index_ngrams(pool.outs[s]);
              std::cout << "SLOT_DONE " << s << ' ' << pool.fed[s];
              for (int tid : pool.outs[s]) std::cout << ' ' << tid;
              std::cout << "\nSLOT_LOGP " << s << std::fixed << std::setprecision(4);
              for (float lp : pool.out_logps[s]) std::cout << ' ' << lp;
              std::cout << "\n" << std::flush;
            }
          }
        }
        pending.clear();
        pending_lp.clear();
        pending_step.clear();
        rope_off_step = 0;
      }
      st++;
    }

    // Commit [col_base .. col_base + steps_run) back into pool.k, pool.v, pool.vm
    if (full_pool) {
      pool.k = std::move(wk);
      pool.v = std::move(wv);
    }
    if (steps_run > 0) {
      int end_col = col_base + steps_run;
      mx::array dv_all = mx::astype(
          mx::reshape(mx::array(dec_valid.data(), {run_B, n_steps}, mx::uint8), {run_B, 1, 1, n_steps}),
          mx::bool_);
      mx::array dv_used = mx::slice(dv_all, {0, 0, 0, 0}, {run_B, 1, 1, steps_run});
      if (full_pool) {
        pool.vm = mx::slice_update(pool.vm, dv_used, {0, 0, 0, col_base}, {pool.max_slots, 1, 1, end_col});
      } else {
        std::vector<int> rmap(pool.max_slots, 0);
        std::vector<uint8_t> um(pool.max_slots, 0);
        for (int b = 0; b < run_B; ++b) { rmap[act[b]] = b; um[act[b]] = 1; }
        mx::array rmap_a = mx::array(rmap.data(), {pool.max_slots}, mx::int32);
        mx::array um_a = mx::reshape(mx::astype(mx::array(um.data(), {pool.max_slots}, mx::uint8), mx::bool_), {pool.max_slots, 1, 1, 1});
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          mx::array new_k = mx::slice(wk[i], {0, 0, col_base, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, end_col, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array new_v = mx::slice(wv[i], {0, 0, col_base, 0}, {run_B, mrl::MiniCPM5Engine::N_KV, end_col, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array old_k = mx::slice(pool.k[i], {0, 0, col_base, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, end_col, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array old_v = mx::slice(pool.v[i], {0, 0, col_base, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, end_col, mrl::MiniCPM5Engine::HEAD_DIM});
          pool.k[i] = mx::slice_update(pool.k[i], mx::where(um_a, mx::take(new_k, rmap_a, 0), old_k), {0, 0, col_base, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, end_col, mrl::MiniCPM5Engine::HEAD_DIM});
          pool.v[i] = mx::slice_update(pool.v[i], mx::where(um_a, mx::take(new_v, rmap_a, 0), old_v), {0, 0, col_base, 0}, {pool.max_slots, mrl::MiniCPM5Engine::N_KV, end_col, mrl::MiniCPM5Engine::HEAD_DIM});
        }
        mx::array old_vm = mx::slice(pool.vm, {0, 0, 0, col_base}, {pool.max_slots, 1, 1, end_col});
        pool.vm = mx::slice_update(pool.vm, mx::where(um_a, mx::take(dv_used, rmap_a, 0), old_vm), {0, 0, 0, col_base}, {pool.max_slots, 1, 1, end_col});
      }
      for (int b = 0; b < run_B; ++b) {
        if (was_active[act[b]]) pool.wptr[act[b]] = end_col;
      }
      mx::eval(pool.vm);
      mx::eval(pool.k);
      mx::eval(pool.v);
    }

    int still_dec = 0;
    for (int s = 0; s < pool.max_slots; ++s) if (pool.decoding[s]) still_dec++;
    return {mrl::elapsed_s(t0) * 1000.0, still_dec};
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

    // Index incoming deltas into cross-slot n-gram table for zero-cost speculative drafting!
    for (const auto& d : deltas) index_ngrams(d);

    // 1.4 Left-Dense KV Column Compaction: whenever dead pad/post-EOS columns exceed 256,
    // pack every row's valid KV strictly to [0 .. max_rp) -> cuts SDPA KV traffic by ~2x on T4-T6!
    if (sess.write_ptr > 512) {
      int max_rp = 0;
      for (int b = 0; b < n_act; ++b) max_rp = std::max(max_rp, sess.rope_pos[b]);
      if (max_rp > 0 && sess.write_ptr > max_rp + 256) {
        mx::array vm_cur = mx::slice(sess.valid_mask, {0, 0, 0, 0}, {n_act, 1, 1, sess.write_ptr});
        mx::eval(vm_cur);
        const bool* vptr = vm_cur.data<bool>();
        std::vector<int> pack_idx(n_act * max_rp, 0);
        for (int b = 0; b < n_act; ++b) {
          int dst = 0;
          const bool* row = vptr + b * sess.write_ptr;
          for (int c = 0; c < sess.write_ptr && dst < max_rp; ++c) {
            if (row[c]) pack_idx[b * max_rp + dst++] = c;
          }
        }
        mx::array p_idx = mx::reshape(mx::array(pack_idx.data(), {n_act, max_rp}, mx::int32), {n_act, 1, max_rp, 1});
        mx::array rp_arr = mx::reshape(mx::array(sess.rope_pos.data(), {n_act}, mx::int32), {n_act, 1, 1, 1});
        mx::array c_idx = mx::reshape(mx::arange(0, max_rp, mx::int32), {1, 1, 1, max_rp});
        mx::array new_vm = mx::less(c_idx, rp_arr);
        sess.valid_mask = mx::slice_update(
            mx::zeros({n_act, 1, 1, sess.max_len}, mx::bool_), new_vm, {0, 0, 0, 0}, {n_act, 1, 1, max_rp});
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          mx::array ks = mx::slice(sess.k_cache[i], {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, sess.write_ptr, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array vs = mx::slice(sess.v_cache[i], {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, sess.write_ptr, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array kp = mx::take_along_axis(ks, p_idx, 2);
          mx::array vp = mx::take_along_axis(vs, p_idx, 2);
          sess.k_cache[i] = mx::slice_update(sess.k_cache[i], kp, {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, max_rp, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.v_cache[i] = mx::slice_update(sess.v_cache[i], vp, {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, max_rp, mrl::MiniCPM5Engine::HEAD_DIM});
        }
        sess.write_ptr = max_rp;
        mx::eval(sess.valid_mask);
        mx::eval(sess.k_cache);
        mx::eval(sess.v_cache);
      }
    }

    // 1.45 Automatic Group-Aware Tree-Prefix KV Fork on Turn 1 (write_ptr == 0):
    // In K-sample RL (GRPO/RLOO/ORPO), K rollouts share the EXACT same Turn-1 prompt!
    // Prefill ONLY the U unique prompts (e.g. U=8 instead of B=32 -> 4x faster Turn-1 prefill!)
    // then gather-broadcast their KV cache + logits0 to all n_act slots in O(1)!
    if (sess.write_ptr == 0 && n_act >= 4) {
      std::vector<int> uniq_rep;
      std::vector<int> group_of(n_act, -1);
      for (int b = 0; b < n_act; ++b) {
        for (int u = 0; u < static_cast<int>(uniq_rep.size()); ++u) {
          if (deltas[b] == deltas[uniq_rep[u]]) { group_of[b] = u; break; }
        }
        if (group_of[b] < 0) {
          group_of[b] = static_cast<int>(uniq_rep.size());
          uniq_rep.push_back(b);
        }
      }
      const int U = static_cast<int>(uniq_rep.size());
      if (U < n_act && U * 2 <= n_act) {
        // Compute LCP across the U unique prompts (shared system prompt ~95 tokens -> B=1!)
        std::vector<std::vector<int>> u_deltas(U);
        for (int u = 0; u < U; ++u) u_deltas[u] = deltas[uniq_rep[u]];
        int lcp = static_cast<int>(u_deltas[0].size());
        int min_u = lcp;
        for (int u = 1; u < U; ++u) {
          int lim = std::min(lcp, static_cast<int>(u_deltas[u].size()));
          int k = 0;
          while (k < lim && u_deltas[0][k] == u_deltas[u][k]) ++k;
          lcp = k;
          min_u = std::min(min_u, static_cast<int>(u_deltas[u].size()));
        }
        lcp = std::min(lcp, min_u - 1);

        int max_u_full = 0;
        for (const auto& ud : u_deltas) max_u_full = std::max(max_u_full, static_cast<int>(ud.size()));
        int needed = max_u_full + max_new + 4;
        if (needed > sess.max_len) {
          int extra = (needed + 384) - sess.max_len;
          sess.valid_mask = mx::concatenate({sess.valid_mask, mx::zeros({n_act, 1, 1, extra}, mx::bool_)}, 3);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            sess.k_cache[i] = mx::concatenate({sess.k_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
            sess.v_cache[i] = mx::concatenate({sess.v_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
          }
          sess.max_len += extra;
        }

        // Prefill shared LCP once at B=1 (if lcp >= 32)
        std::vector<mx::array> uk_hist, uv_hist;
        int pref_start = 0;
        if (lcp >= 32) {
          uk_hist.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          uv_hist.reserve(mrl::MiniCPM5Engine::N_LAYERS);
          mx::array p_inp = mx::array(u_deltas[0].data(), {1, lcp}, mx::int32);
          mx::array xp = mx::take(eng.embed_w, p_inp, 0);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            const auto& L = eng.layers[i];
            mx::array h = mx::fast::rms_norm(xp, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
            mx::array qkv = L.w_qkv.forward(h);
            mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, lcp, mrl::MiniCPM5Engine::Q_DIM}), {1, lcp, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {1, lcp, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {1, lcp, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {1, lcp, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {1, lcp, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
            q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
            k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
            uk_hist.push_back(mx::broadcast_to(k, {U, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM}));
            uv_hist.push_back(mx::broadcast_to(v, {U, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM}));
            sess.k_cache[i] = mx::slice_update(sess.k_cache[i], mx::broadcast_to(k, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM});
            sess.v_cache[i] = mx::slice_update(sess.v_cache[i], mx::broadcast_to(v, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM});
            mx::array o = eng.sdpa_compat(q, k, v, eng.ATTN_SCALE, std::string("causal"));
            o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, lcp, mrl::MiniCPM5Engine::Q_DIM});
            xp = mx::add(xp, L.w_o.forward(o));
            mx::array h2 = mx::fast::rms_norm(xp, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
            xp = mx::add(xp, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
          }
          sess.valid_mask = mx::slice_update(sess.valid_mask, mx::ones({n_act, 1, 1, lcp}, mx::bool_), {0, 0, 0, 0}, {n_act, 1, 1, lcp});
          for (int u = 0; u < U; ++u) u_deltas[u].erase(u_deltas[u].begin(), u_deltas[u].begin() + lcp);
          pref_start = lcp;
        }

        // Prefill ONLY the U unique user suffixes (4x fewer tokens!)
        int max_ud = 0;
        for (const auto& ud : u_deltas) max_ud = std::max(max_ud, static_cast<int>(ud.size()));
        int pref_end = pref_start + max_ud;
        std::vector<int> u_flat(U * max_ud, PAD_ID), u_pad(U, 0), u_rope(U, 0);
        for (int u = 0; u < U; ++u) {
          int dl = static_cast<int>(u_deltas[u].size());
          u_pad[u] = max_ud - dl;
          u_rope[u] = pref_start - u_pad[u];
          std::copy(u_deltas[u].begin(), u_deltas[u].end(), u_flat.begin() + u * max_ud + u_pad[u]);
        }
        mx::array u_inp = mx::array(u_flat.data(), {U, max_ud}, mx::int32);
        mx::array u_pad_arr = mx::reshape(mx::array(u_pad.data(), {U}, mx::int32), {U, 1, 1, 1});
        mx::array u_rope_off = mx::array(u_rope.data(), {U}, mx::int32);
        mx::array q_i = mx::reshape(mx::arange(0, max_ud, mx::int32), {1, 1, max_ud, 1});
        mx::array k_i = mx::reshape(mx::arange(0, max_ud, mx::int32), {1, 1, 1, max_ud});
        mx::array u_dvalid = mx::greater_equal(k_i, u_pad_arr);
        mx::array u_dok = mx::logical_or(
            mx::logical_and(mx::less_equal(k_i, q_i), mx::greater_equal(k_i, u_pad_arr)),
            mx::logical_and(mx::less(q_i, u_pad_arr), mx::equal(k_i, q_i)));
        mx::array u_pmask = pref_start > 0 ? mx::concatenate({mx::ones({U, 1, max_ud, pref_start}, mx::bool_), u_dok}, 3) : u_dok;
        mx::array g_idx = mx::array(group_of.data(), {n_act}, mx::int32);

        mx::array xu = mx::take(eng.embed_w, u_inp, 0);
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          const auto& L = eng.layers[i];
          mx::array h = mx::fast::rms_norm(xu, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
          mx::array qkv = L.w_qkv.forward(h);
          mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {U, max_ud, mrl::MiniCPM5Engine::Q_DIM}), {U, max_ud, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {U, max_ud, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {U, max_ud, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {U, max_ud, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {U, max_ud, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, u_rope_off);
          k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, u_rope_off);
          // Fork U -> n_act via O(1) gather into sess.k_cache/v_cache!
          sess.k_cache[i] = mx::slice_update(sess.k_cache[i], mx::take(k, g_idx, 0), {0, 0, pref_start, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, pref_end, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.v_cache[i] = mx::slice_update(sess.v_cache[i], mx::take(v, g_idx, 0), {0, 0, pref_start, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, pref_end, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array k_att = pref_start > 0 ? mx::concatenate({uk_hist[i], k}, 2) : k;
          mx::array v_att = pref_start > 0 ? mx::concatenate({uv_hist[i], v}, 2) : v;
          mx::array o = eng.sdpa_compat(q, k_att, v_att, eng.ATTN_SCALE, "", true, u_pmask);
          o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {U, max_ud, mrl::MiniCPM5Engine::Q_DIM});
          xu = mx::add(xu, L.w_o.forward(o));
          mx::array h2 = mx::fast::rms_norm(xu, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
          xu = mx::add(xu, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
        }
        sess.valid_mask = mx::slice_update(sess.valid_mask, mx::take(u_dvalid, g_idx, 0), {0, 0, 0, pref_start}, {n_act, 1, 1, pref_end});
        mx::array hl = mx::fast::rms_norm(mx::slice(xu, {0, max_ud - 1, 0}, {U, max_ud, mrl::MiniCPM5Engine::D_MODEL}), eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
        mx::array u_logits0 = mx::squeeze(eng.lm_head.forward(hl), 1);
        mx::array logits0 = mx::take(u_logits0, g_idx, 0);
        mx::array h_fin0 = mx::take(mx::squeeze(hl, 1), g_idx, 0);

        for (int b = 0; b < n_act; ++b) sess.rope_pos[b] = static_cast<int>(deltas[b].size());
        sess.write_ptr = pref_end;

        // Jump directly to sampling + decode loop using forked logits0 & prefill_end = pref_end!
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
        return run_sess_decode(res, cur_tok, h_fin0, inv_temps, all_greedy, n_act, pref_end, max_new);
      }
    }

    // 1.5 Automatic Shared-Prefix KV Fork on Turn 1 (turn_start == 0, n_act >= 4):
    // Prefill the exact Longest Common Prefix (e.g. system prompt ~95 tokens) ONCE at B=1 and broadcast KV!
    std::vector<std::vector<int>> work_deltas = deltas;
    if (sess.write_ptr == 0 && n_act >= 4) {
      int lcp = static_cast<int>(work_deltas[0].size());
      for (int b = 1; b < n_act; ++b) {
        int lim = std::min(lcp, static_cast<int>(work_deltas[b].size()));
        int k = 0;
        while (k < lim && work_deltas[0][k] == work_deltas[b][k]) ++k;
        lcp = k;
      }
      // Leave at least 1 token in every slot so delta prefill always has max_d >= 1
      int min_len = static_cast<int>(work_deltas[0].size());
      for (int b = 1; b < n_act; ++b) min_len = std::min(min_len, static_cast<int>(work_deltas[b].size()));
      lcp = std::min(lcp, min_len - 1);

      if (lcp >= 32) {
        if (lcp + 4 > sess.max_len) {
          int extra = (lcp + 512) - sess.max_len;
          sess.valid_mask = mx::concatenate({sess.valid_mask, mx::zeros({n_act, 1, 1, extra}, mx::bool_)}, 3);
          for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
            sess.k_cache[i] = mx::concatenate({sess.k_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
            sess.v_cache[i] = mx::concatenate({sess.v_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
          }
          sess.max_len += extra;
        }
        mx::array p_inp = mx::array(work_deltas[0].data(), {1, lcp}, mx::int32);
        mx::array xp = mx::take(eng.embed_w, p_inp, 0);
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          const auto& L = eng.layers[i];
          mx::array h = mx::fast::rms_norm(xp, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
          mx::array qkv = L.w_qkv.forward(h);
          mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {1, lcp, mrl::MiniCPM5Engine::Q_DIM}), {1, lcp, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {1, lcp, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {1, lcp, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {1, lcp, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {1, lcp, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
          k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
          mx::array kb = mx::broadcast_to(k, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array vb = mx::broadcast_to(v, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.k_cache[i] = mx::slice_update(sess.k_cache[i], kb, {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.v_cache[i] = mx::slice_update(sess.v_cache[i], vb, {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, lcp, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array o = eng.sdpa_compat(q, k, v, eng.ATTN_SCALE, std::string("causal"));
          o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {1, lcp, mrl::MiniCPM5Engine::Q_DIM});
          xp = mx::add(xp, L.w_o.forward(o));
          mx::array h2 = mx::fast::rms_norm(xp, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
          xp = mx::add(xp, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
        }
        sess.valid_mask = mx::slice_update(sess.valid_mask, mx::ones({n_act, 1, 1, lcp}, mx::bool_), {0, 0, 0, 0}, {n_act, 1, 1, lcp});
        for (int b = 0; b < n_act; ++b) {
          sess.rope_pos[b] = lcp;
          work_deltas[b].erase(work_deltas[b].begin(), work_deltas[b].begin() + lcp);
        }
        sess.write_ptr = lcp;
      }
    }

    int max_d = 0;
    std::vector<int> d_lens;
    d_lens.reserve(n_act);
    for (const auto& d : work_deltas) {
      int dl = static_cast<int>(d.size());
      d_lens.push_back(dl);
      max_d = std::max(max_d, dl);
    }
    if (max_d == 0) return res;

    // Grow KV capacity dynamically in +384 chunks only when needed (avoids multi-GB unused tail!)
    int needed = sess.write_ptr + max_d + max_new + 4;
    if (needed > sess.max_len) {
      int extra = (needed + 384) - sess.max_len;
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

    // 2. Delta Prefill (with automatic 2-Bucket Micro-Bucketing when max_d >> median_d -> 2.5x less wasted prefill!)
    const int turn_start = sess.write_ptr;
    const int prefill_end = turn_start + max_d;

    auto run_delta_bucket = [&](const std::vector<int>& rows, int sub_max_d)
        -> std::tuple<mx::array, mx::array, std::vector<mx::array>, std::vector<mx::array>, mx::array> {
      int nb = static_cast<int>(rows.size());
      std::vector<int> flat(nb * sub_max_d, PAD_ID);
      std::vector<int> pad_b(nb, 0), rope_b(nb, 0);
      for (int j = 0; j < nb; ++j) {
        int r = rows[j];
        int dl = static_cast<int>(work_deltas[r].size());
        int pad = sub_max_d - dl;
        pad_b[j] = pad;
        rope_b[j] = sess.rope_pos[r] - pad;
        std::copy(work_deltas[r].begin(), work_deltas[r].end(), flat.begin() + j * sub_max_d + pad);
      }
      mx::array inp_b = mx::array(flat.data(), {nb, sub_max_d}, mx::int32);
      mx::array pad_arr_b = mx::reshape(mx::array(pad_b.data(), {nb}, mx::int32), {nb, 1, 1, 1});
      mx::array rope_off_b = mx::array(rope_b.data(), {nb}, mx::int32);
      mx::array q_idx = mx::reshape(mx::arange(0, sub_max_d, mx::int32), {1, 1, sub_max_d, 1});
      mx::array k_idx = mx::reshape(mx::arange(0, sub_max_d, mx::int32), {1, 1, 1, sub_max_d});
      mx::array d_valid = mx::greater_equal(k_idx, pad_arr_b);
      mx::array d_ok = mx::logical_or(
          mx::logical_and(mx::less_equal(k_idx, q_idx), mx::greater_equal(k_idx, pad_arr_b)),
          mx::logical_and(mx::less(q_idx, pad_arr_b), mx::equal(k_idx, q_idx)));
      mx::array row_idx = mx::array(rows.data(), {nb}, mx::int32);
      bool all_rows = (nb == n_act);
      mx::array pref_ok_b = d_ok;
      if (turn_start > 0) {
        mx::array hv = mx::slice(sess.valid_mask, {0, 0, 0, 0}, {n_act, 1, 1, turn_start});
        if (!all_rows) hv = mx::take(hv, row_idx, 0);
        pref_ok_b = mx::concatenate({mx::broadcast_to(hv, {nb, 1, sub_max_d, turn_start}), d_ok}, 3);
      }

      std::vector<mx::array> out_k, out_v;
      out_k.reserve(mrl::MiniCPM5Engine::N_LAYERS);
      out_v.reserve(mrl::MiniCPM5Engine::N_LAYERS);
      mx::array xb = mx::take(eng.embed_w, inp_b, 0);
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        const auto& L = eng.layers[i];
        mx::array h = mx::fast::rms_norm(xb, L.in_norm, mrl::MiniCPM5Engine::RMS_EPS);
        mx::array qkv = L.w_qkv.forward(h);
        mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {nb, sub_max_d, mrl::MiniCPM5Engine::Q_DIM}), {nb, sub_max_d, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {nb, sub_max_d, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {nb, sub_max_d, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {nb, sub_max_d, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {nb, sub_max_d, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
        q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, rope_off_b);
        k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, rope_off_b);
        out_k.push_back(k);
        out_v.push_back(v);

        mx::array k_att = k, v_att = v;
        if (all_rows) {
          // Zero-concat in-place path: update sess.k_cache/v_cache directly & slice [0..turn_start+sub_max_d)!
          sess.k_cache[i] = mx::slice_update(sess.k_cache[i], k, {0, 0, turn_start, 0}, {nb, mrl::MiniCPM5Engine::N_KV, turn_start + sub_max_d, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.v_cache[i] = mx::slice_update(sess.v_cache[i], v, {0, 0, turn_start, 0}, {nb, mrl::MiniCPM5Engine::N_KV, turn_start + sub_max_d, mrl::MiniCPM5Engine::HEAD_DIM});
          if (turn_start > 0) {
            k_att = mx::slice(sess.k_cache[i], {0, 0, 0, 0}, {nb, mrl::MiniCPM5Engine::N_KV, turn_start + sub_max_d, mrl::MiniCPM5Engine::HEAD_DIM});
            v_att = mx::slice(sess.v_cache[i], {0, 0, 0, 0}, {nb, mrl::MiniCPM5Engine::N_KV, turn_start + sub_max_d, mrl::MiniCPM5Engine::HEAD_DIM});
          }
        } else if (turn_start > 0) {
          mx::array kh = mx::take(mx::slice(sess.k_cache[i], {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, turn_start, mrl::MiniCPM5Engine::HEAD_DIM}), row_idx, 0);
          mx::array vh = mx::take(mx::slice(sess.v_cache[i], {0, 0, 0, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, turn_start, mrl::MiniCPM5Engine::HEAD_DIM}), row_idx, 0);
          k_att = mx::concatenate({kh, k}, 2);
          v_att = mx::concatenate({vh, v}, 2);
        }
        // Native bool mask (pref_ok_b) -> half the mask memory, zero mx::where overhead!
        mx::array o = eng.sdpa_compat(q, k_att, v_att, eng.ATTN_SCALE, "", true, pref_ok_b);
        o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {nb, sub_max_d, mrl::MiniCPM5Engine::Q_DIM});
        xb = mx::add(xb, L.w_o.forward(o));
        mx::array h2 = mx::fast::rms_norm(xb, L.post_norm, mrl::MiniCPM5Engine::RMS_EPS);
        xb = mx::add(xb, L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h2))));
      }
      mx::array hl = mx::fast::rms_norm(mx::slice(xb, {0, sub_max_d - 1, 0}, {nb, sub_max_d, mrl::MiniCPM5Engine::D_MODEL}), eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
      mx::array lg = mx::squeeze(eng.lm_head.forward(hl), 1);
      return {lg, mx::squeeze(hl, 1), std::move(out_k), std::move(out_v), d_valid};
    };

    std::vector<int> sorted_lens = d_lens;
    std::sort(sorted_lens.begin(), sorted_lens.end());
    int med_d = sorted_lens[n_act / 2];

    mx::array logits0{0}, h_fin0{0};
    if (n_act >= 6 && (max_d - med_d) >= 12) {
      int split_d = med_d + 4;
      std::vector<int> short_rows, long_rows;
      int max_short = 0;
      for (int b = 0; b < n_act; ++b) {
        if (d_lens[b] <= split_d) {
          short_rows.push_back(b);
          max_short = std::max(max_short, d_lens[b]);
        } else {
          long_rows.push_back(b);
        }
      }
      if (!short_rows.empty() && !long_rows.empty()) {
        auto [lg_s, hf_s, ks, vs, vms] = run_delta_bucket(short_rows, max_short);
        auto [lg_l, hf_l, kl, vl, vml] = run_delta_bucket(long_rows, max_d);
        std::vector<int> perm_inv(n_act, 0);
        int cur = 0;
        for (int r : short_rows) perm_inv[r] = cur++;
        for (int r : long_rows) perm_inv[r] = cur++;
        mx::array inv_idx = mx::array(perm_inv.data(), {n_act}, mx::int32);
        logits0 = mx::take(mx::concatenate({lg_s, lg_l}, 0), inv_idx, 0);
        h_fin0 = mx::take(mx::concatenate({hf_s, hf_l}, 0), inv_idx, 0);
        int pad_s = max_d - max_short;
        int ns = static_cast<int>(short_rows.size());
        mx::array vms_p = mx::concatenate({vms, mx::zeros({ns, 1, 1, pad_s}, mx::bool_)}, 3);
        mx::array vm_all = mx::take(mx::concatenate({vms_p, vml}, 0), inv_idx, 0);
        sess.valid_mask = mx::slice_update(sess.valid_mask, vm_all, {0, 0, 0, turn_start}, {n_act, 1, 1, prefill_end});
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          mx::array pz = mx::zeros({ns, mrl::MiniCPM5Engine::N_KV, pad_s, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16);
          mx::array ka = mx::take(mx::concatenate({mx::concatenate({ks[i], pz}, 2), kl[i]}, 0), inv_idx, 0);
          mx::array va = mx::take(mx::concatenate({mx::concatenate({vs[i], pz}, 2), vl[i]}, 0), inv_idx, 0);
          sess.k_cache[i] = mx::slice_update(sess.k_cache[i], ka, {0, 0, turn_start, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, prefill_end, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.v_cache[i] = mx::slice_update(sess.v_cache[i], va, {0, 0, turn_start, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, prefill_end, mrl::MiniCPM5Engine::HEAD_DIM});
        }
      } else {
        std::vector<int> all_r(n_act);
        for (int b = 0; b < n_act; ++b) all_r[b] = b;
        auto [lg, hf, ka, va, vma] = run_delta_bucket(all_r, max_d);
        logits0 = lg;
        h_fin0 = hf;
        sess.valid_mask = mx::slice_update(sess.valid_mask, vma, {0, 0, 0, turn_start}, {n_act, 1, 1, prefill_end});
      }
    } else {
      std::vector<int> all_r(n_act);
      for (int b = 0; b < n_act; ++b) all_r[b] = b;
      auto [lg, hf, ka, va, vma] = run_delta_bucket(all_r, max_d);
      logits0 = lg;
      h_fin0 = hf;
      sess.valid_mask = mx::slice_update(sess.valid_mask, vma, {0, 0, 0, turn_start}, {n_act, 1, 1, prefill_end});
    }

    for (int b = 0; b < n_act; ++b) sess.rope_pos[b] += static_cast<int>(work_deltas[b].size());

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
    return run_sess_decode(res, cur_tok, h_fin0, inv_temps, all_greedy, n_act, prefill_end, max_new);
  }

  // Streaming callback: emit finished slots immediately during decode so CPU bash overlaps GPU stragglers!
  bool stream_done = false;
  bool skip_kv_commit = false;
  std::vector<int> cur_req_slots;

  SessStepResult run_sess_decode(
      SessStepResult& res, mx::array cur_tok, mx::array last_h_fin, mx::array inv_temps, bool all_greedy,
      int n_act, int prefill_end, int max_new) {
    auto sample_tok = [&](const mx::array& lg, int cur_b) -> mx::array {
      mx::array greedy = mx::astype(mx::argmax(lg, -1), mx::int32);
      if (all_greedy) return greedy;
      mx::array scaled = mx::multiply(mx::astype(lg, mx::float32), mx::reshape(inv_temps, {cur_b, 1}));
      mx::array samp = mx::astype(mx::random::categorical(scaled), mx::int32);
      return mx::where(mx::greater(inv_temps, mx::array(0.0f)), samp, greedy);
    };
    // 3. Batched Decode with async_eval pipelining + Active-Slot Compaction + Streaming SLOT_DONE
    //    + Automatic K=4 Cross-Slot N-Gram Speculative Decoding when cur_B <= 6 (compute-for-bandwidth!)
    auto t1 = mrl::Clock::now();
    std::vector<bool> done(n_act, false);
    std::vector<bool> streamed(n_act, false);
    std::vector<int> fence_cnt(n_act, 0);
    std::vector<int> cur_tok_cpu(n_act, PAD_ID);
    std::vector<int> slot_rope_cpu = sess.rope_pos;
    // Exact per-slot valid KV flags for decoded columns [prefill_end .. last_pos)
    const int max_dec_cols = max_new + 64;  // headroom for K=4 speculative verify columns without bloating compaction!
    if (prefill_end + max_dec_cols > sess.max_len) {
      int extra = (prefill_end + max_dec_cols + 128) - sess.max_len;
      sess.valid_mask = mx::concatenate({sess.valid_mask, mx::zeros({n_act, 1, 1, extra}, mx::bool_)}, 3);
      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        sess.k_cache[i] = mx::concatenate({sess.k_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
        sess.v_cache[i] = mx::concatenate({sess.v_cache[i], mx::zeros({n_act, mrl::MiniCPM5Engine::N_KV, extra, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16)}, 2);
      }
      sess.max_len += extra;
    }
    std::vector<uint8_t> dec_valid_cpu(n_act * max_dec_cols, 0);

    auto emit_slot_if_stream = [&](int orig) {
      if (stream_done && !streamed[orig]) {
        streamed[orig] = true;
        index_ngrams(res.outs[orig]);
        std::cout << "SLOT_DONE " << orig << ' ' << res.fed_counts[orig];
        for (int tid : res.outs[orig]) std::cout << ' ' << tid;
        std::cout << "\n" << std::flush;
      }
    };
    {
      const int* ptr = cur_tok.data<int>();
      for (int b = 0; b < n_act; ++b) {
        cur_tok_cpu[b] = ptr[b];
        if (ptr[b] == EOS1 || ptr[b] == EOS2) {
          done[b] = true;
          emit_slot_if_stream(b);
        } else {
          res.outs[b].push_back(ptr[b]);
          if (is_fence_tok(ptr[b]) && ++fence_cnt[b] >= 2) {
            done[b] = true;
            emit_slot_if_stream(b);
          }
        }
      }
    }

    // Pre-mark decode positions [prefill_end, prefill_end + max_dec_cols) as valid during K=1 decode;
    // exact per-slot dec_valid_cpu is committed back to sess.valid_mask at end of run_sess_decode.
    sess.valid_mask = mx::slice_update(
        sess.valid_mask, mx::ones({n_act, 1, 1, max_dec_cols}, mx::bool_),
        {0, 0, 0, prefill_end}, {n_act, 1, 1, prefill_end + max_dec_cols});
    mx::eval(sess.valid_mask);

    // Working handles (O(1) shallow copy in MLX) so mid-turn compaction never destroys finished slots' history!
    std::vector<mx::array> work_k = sess.k_cache;
    std::vector<mx::array> work_v = sess.v_cache;
    mx::array work_vm = sess.valid_mask;
    mx::array dec_base_rope = mx::array(sess.rope_pos.data(), {n_act}, mx::int32);

    std::vector<int> active_orig(n_act);
    for (int b = 0; b < n_act; ++b) active_orig[b] = b;
    int cur_B = n_act;

    struct EvictedChunk {
      std::vector<int> orig_rows;
      int len = 0;
      std::vector<mx::array> k;
      std::vector<mx::array> v;
    };
    std::vector<EvictedChunk> evicted_chunks;

    constexpr int SYNC_EVERY = 16;
    constexpr int SPEC_K = 4;
    std::vector<mx::array> pending;
    pending.reserve(SYNC_EVERY);
    std::vector<int> pending_cols;
    pending_cols.reserve(SYNC_EVERY);
    int pos = prefill_end;
    int last_pos = prefill_end;
    int logical_step = 1;
    int rope_step_off = 0;

    auto compact_active = [&](int next_pos_cur) {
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
      if (n_alive == 0) { cur_B = 0; return; }
      const int dm = eng.layers[0].w_qkv.dense_min_rows;
      const bool crosses_hybrid = eng.is_q4 && (cur_B >= dm) && (n_alive < dm);
      const bool crosses_tile32 = eng.is_q4 && (cur_B > 32) && (n_alive <= 32);
      const bool crosses_spec = (cur_B > 8) && (n_alive <= 8);
      const int min_drop = (cur_B <= 4) ? 1 : std::max(2, cur_B / 4);
      if (n_alive < cur_B && (crosses_hybrid || crosses_tile32 || crosses_spec || (cur_B - n_alive >= min_drop))) {
        int dec_len_so_far = next_pos_cur - prefill_end;
        mx::array ev_idx = mx::array(evict_local.data(), {static_cast<int>(evict_local.size())}, mx::int32);
        EvictedChunk chk;
        chk.orig_rows = std::move(evict_orig);
        chk.len = dec_len_so_far;
        chk.k.reserve(mrl::MiniCPM5Engine::N_LAYERS);
        chk.v.reserve(mrl::MiniCPM5Engine::N_LAYERS);
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          chk.k.push_back(mx::take(mx::slice(work_k[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos_cur, mrl::MiniCPM5Engine::HEAD_DIM}), ev_idx, 0));
          chk.v.push_back(mx::take(mx::slice(work_v[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos_cur, mrl::MiniCPM5Engine::HEAD_DIM}), ev_idx, 0));
        }
        mx::eval(chk.k);
        mx::eval(chk.v);
        evicted_chunks.push_back(std::move(chk));

        mx::array keep_idx = mx::array(keep_local.data(), {n_alive}, mx::int32);
        cur_tok = mx::take(cur_tok, keep_idx, 0);
        last_h_fin = mx::take(last_h_fin, keep_idx, 0);
        dec_base_rope = mx::take(dec_base_rope, keep_idx, 0);
        work_vm = mx::take(work_vm, keep_idx, 0);
        inv_temps = mx::take(inv_temps, keep_idx, 0);
        int turn_cap = prefill_end + max_dec_cols;
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          mx::array k_sub = mx::slice(work_k[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, turn_cap, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array v_sub = mx::slice(work_v[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, turn_cap, mrl::MiniCPM5Engine::HEAD_DIM});
          work_k[i] = mx::take(k_sub, keep_idx, 0);
          work_v[i] = mx::take(v_sub, keep_idx, 0);
        }
        mx::eval({cur_tok, dec_base_rope, work_vm, inv_temps});
        mx::eval(work_k);
        mx::eval(work_v);
        cur_B = n_alive;
        active_orig = std::move(next_orig);
      }
    };

    // Pre-build static KxK lower-triangular bool mask for K=4 speculative verification
    mx::array spec_q_i = mx::reshape(mx::arange(0, SPEC_K, mx::int32), {1, 1, SPEC_K, 1});
    mx::array spec_k_i = mx::reshape(mx::arange(0, SPEC_K, mx::int32), {1, 1, 1, SPEC_K});
    mx::array spec_causal = mx::less_equal(spec_k_i, spec_q_i);  // (1, 1, K, K) bool

    while (logical_step < max_new && cur_B > 0 && pos < (prefill_end + max_dec_cols)) {
      if (std::all_of(done.begin(), done.end(), [](bool d) { return d; })) break;

      // ---- FAST PATH A: Hybrid N-Gram + Trained Medusa-3 K=4 Speculative Verify for cur_B <= 8 ----
      bool any_hit = false;
      std::vector<int> block_ids;
      std::vector<int> rope_vec;
      if (cur_B <= 8 && pending.empty() && (pos + SPEC_K) <= (prefill_end + max_dec_cols) && (logical_step + SPEC_K) <= max_new) {
        block_ids.assign(cur_B * SPEC_K, PAD_ID);
        rope_vec.assign(cur_B, 0);
        std::vector<bool> slot_hit(cur_B, false);
        int hit_cnt = 0;
        bool need_medusa = false;
        for (int b = 0; b < cur_B; ++b) {
          int orig = active_orig[b];
          int ct = cur_tok_cpu[orig];
          auto [hit, d3] = draft_3(res.outs[orig], ct);
          slot_hit[b] = hit;
          if (hit) hit_cnt++;
          else if (has_medusa) need_medusa = true;
          block_ids[b * SPEC_K + 0] = ct;
          block_ids[b * SPEC_K + 1] = d3[0];
          block_ids[b * SPEC_K + 2] = d3[1];
          block_ids[b * SPEC_K + 3] = d3[2];
          rope_vec[b] = slot_rope_cpu[orig];
        }
        // Only pay synchronous K=4 verify when >= 50% of active slots hit (avoids stalling 5 slots for 1 hit!)
        if (hit_cnt * 2 >= cur_B) any_hit = true;
        // Fill N-Gram misses with Trained Medusa-3 ONLY at cur_B <= 2 (where B=1..2 is purely BW-bound -> 2.6x OOD speedup!)
        if (need_medusa && cur_B <= 2) {
          mx::array md = medusa_draft_3(last_h_fin);  // (3, cur_B)
          mx::eval(md);
          const int* mptr = md.data<int>();
          for (int b = 0; b < cur_B; ++b) {
            if (!slot_hit[b]) {
              block_ids[b * SPEC_K + 1] = mptr[0 * cur_B + b];
              block_ids[b * SPEC_K + 2] = mptr[1 * cur_B + b];
              block_ids[b * SPEC_K + 3] = mptr[2 * cur_B + b];
            }
          }
          any_hit = true;
        }
      }
      if (any_hit) {
        mx::array inp_blk = mx::array(block_ids.data(), {cur_B, SPEC_K}, mx::int32);
        mx::array spec_rope_off = mx::array(rope_vec.data(), {cur_B}, mx::int32);
        int next_pos = pos + SPEC_K;
        last_pos = next_pos;

        mx::array hist_vm = mx::broadcast_to(mx::slice(work_vm, {0, 0, 0, 0}, {cur_B, 1, 1, pos}), {cur_B, 1, SPEC_K, pos});
        mx::array blk_vm = mx::broadcast_to(spec_causal, {cur_B, 1, SPEC_K, SPEC_K});
        std::optional<mx::array> sp_mask = mx::concatenate({hist_vm, blk_vm}, 3);

        mx::array xd = mx::take(eng.embed_w, inp_blk, 0);
        mx::array hd = mx::fast::rms_norm(xd, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
        for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
          const auto& L = eng.layers[i];
          mx::array qkv = L.w_qkv.forward(hd);
          mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {cur_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM}), {cur_B, SPEC_K, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {cur_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {cur_B, SPEC_K, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {cur_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {cur_B, SPEC_K, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
          q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, spec_rope_off);
          k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, spec_rope_off);
          work_k[i] = mx::slice_update(work_k[i], k, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
          work_v[i] = mx::slice_update(work_v[i], v, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
          mx::array o = eng.sdpa_compat(
              q,
              mx::slice(work_k[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
              mx::slice(work_v[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM}),
              eng.ATTN_SCALE, "", true, sp_mask);
          mx::array attn_out = L.w_o.forward(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {cur_B, SPEC_K, mrl::MiniCPM5Engine::Q_DIM}));
          auto [x1, h_mlp] = eng.fused_res_rmsnorm(xd, attn_out, L.post_norm);
          xd = x1;
          mx::array mlp_out = L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h_mlp)));
          const mx::array& nw = (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) ? eng.layers[i + 1].in_norm : eng.final_norm;
          auto [x2, h_next] = eng.fused_res_rmsnorm(xd, mlp_out, nw);
          xd = x2;
          hd = h_next;
        }
        mx::array lg_blk = eng.lm_head.forward(hd);  // (cur_B, K, V)
        mx::array pred_blk = all_greedy
            ? mx::astype(mx::argmax(lg_blk, -1), mx::int32)
            : mx::where(
                mx::reshape(mx::greater(inv_temps, mx::array(0.0f)), {cur_B, 1}),
                mx::astype(mx::random::categorical(mx::multiply(mx::astype(lg_blk, mx::float32), mx::reshape(inv_temps, {cur_B, 1, 1}))), mx::int32),
                mx::astype(mx::argmax(lg_blk, -1), mx::int32));
        mx::eval(pred_blk);

        // Exact verification on CPU + update work_vm for rejected draft columns!
        const int* pptr = pred_blk.data<int>();
        std::vector<uint8_t> blk_valid_u8(cur_B * SPEC_K, 0);
        std::vector<int> next_tok_v(cur_B, PAD_ID);
        std::vector<int> bonus_h_idx(cur_B, 0);
        int min_adv = SPEC_K;
        for (int b = 0; b < cur_B; ++b) {
          int orig = active_orig[b];
          if (done[orig]) { bonus_h_idx[b] = b * SPEC_K; min_adv = std::min(min_adv, 1); continue; }
          int n_acc = 0;
          for (int j = 0; j < SPEC_K; ++j) {
            // Token block_ids[b*K + j] was fed at column pos + j and is valid!
            blk_valid_u8[b * SPEC_K + j] = 1;
            dec_valid_cpu[orig * max_dec_cols + (pos - prefill_end) + j] = 1;
            res.fed_counts[orig]++;
            slot_rope_cpu[orig]++;
            n_acc++;
            bonus_h_idx[b] = b * SPEC_K + j;
            int pt = pptr[b * SPEC_K + j];
            if (pt == EOS1 || pt == EOS2) {
              done[orig] = true;
              emit_slot_if_stream(orig);
              break;
            }
            res.outs[orig].push_back(pt);
            cur_tok_cpu[orig] = pt;
            bool no_fence_ramble = !stop_fence_ids.empty() && fence_cnt[orig] == 0 && res.outs[orig].size() >= 64;
            if ((is_fence_tok(pt) && ++fence_cnt[orig] >= 2) || no_fence_ramble || is_repeat_loop(res.outs[orig]) || static_cast<int>(res.outs[orig].size()) >= max_new) {
              done[orig] = true;
              emit_slot_if_stream(orig);
              break;
            }
            // If j + 1 < K, continue accepting ONLY if sampled/argmax pt == drafted block_ids[b*K + j + 1]!
            if (j + 1 < SPEC_K && pt != block_ids[b * SPEC_K + j + 1]) break;
          }
          next_tok_v[b] = cur_tok_cpu[orig];
          min_adv = std::min(min_adv, n_acc);
        }
        // Update last_h_fin to the exact hidden state of each slot's bonus token for next Medusa-3 draft!
        if (has_medusa) {
          mx::array bh_arr = mx::array(bonus_h_idx.data(), {cur_B}, mx::int32);
          last_h_fin = mx::take(mx::reshape(hd, {cur_B * SPEC_K, mrl::MiniCPM5Engine::D_MODEL}), bh_arr, 0);
        }
        // Commit exact block validity [pos .. next_pos) into work_vm
        std::vector<bool> bvb(cur_B * SPEC_K);
        for (size_t idx = 0; idx < blk_valid_u8.size(); ++idx) bvb[idx] = (blk_valid_u8[idx] != 0);
        // Build bool array via uint8 -> bool cast
        mx::array bv_arr = mx::astype(mx::reshape(mx::array(blk_valid_u8.data(), {cur_B, SPEC_K}, mx::uint8), {cur_B, 1, 1, SPEC_K}), mx::bool_);
        work_vm = mx::slice_update(work_vm, bv_arr, {0, 0, 0, pos}, {cur_B, 1, 1, next_pos});
        cur_tok = mx::array(next_tok_v.data(), {cur_B}, mx::int32);
        pos = next_pos;
        logical_step += std::max(1, min_adv);
        compact_active(pos);
        continue;
      }

      // ---- FAST PATH B: Large-Batch K=1 async_eval Pipelined Decode (cur_B > 6) ----
      int next_pos = pos + 1;
      last_pos = next_pos;
      std::vector<int> r_cur(cur_B);
      for (int b = 0; b < cur_B; ++b) r_cur[b] = slot_rope_cpu[active_orig[b]] + rope_step_off;
      mx::array dec_rope_off = mx::array(r_cur.data(), {cur_B}, mx::int32);
      mx::array xd = mx::reshape(mx::take(eng.embed_w, cur_tok, 0), {cur_B, 1, mrl::MiniCPM5Engine::D_MODEL});
      mx::array hd = mx::fast::rms_norm(xd, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);

      std::optional<mx::array> dec_mask = mx::slice(work_vm, {0, 0, 0, 0}, {cur_B, 1, 1, next_pos});

      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        const auto& L = eng.layers[i];
        mx::array qkv = L.w_qkv.forward(hd);
        auto qkv_outs = eng.qkv_rope_kernel(
            {qkv, dec_rope_off},
            {{cur_B, mrl::MiniCPM5Engine::N_HEADS, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {cur_B, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {cur_B, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM}},
            {qkv.dtype(), qkv.dtype(), qkv.dtype()},
            {cur_B * 20 * 64, 1, 1}, {256, 1, 1},
            {{"T", qkv.dtype()}}, std::nullopt, false, {});
        mx::array q = qkv_outs[0], k = qkv_outs[1], v = qkv_outs[2];
        work_k[i] = mx::slice_update(work_k[i], k, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        work_v[i] = mx::slice_update(work_v[i], v, {0, 0, pos, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});

        mx::array k_sl = mx::slice(work_k[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        mx::array v_sl = mx::slice(work_v[i], {0, 0, 0, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, next_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        mx::array o = eng.sdpa_compat(q, k_sl, v_sl, eng.ATTN_SCALE, "", true, dec_mask);
        mx::array attn_out = L.w_o.forward(mx::reshape(o, {cur_B, 1, mrl::MiniCPM5Engine::Q_DIM}));
        auto [x1, h_mlp] = eng.fused_res_rmsnorm(xd, attn_out, L.post_norm);
        xd = x1;
        mx::array mlp_out = L.w_down.forward(eng.fused_swiglu(L.w_gate_up.forward(h_mlp)));
        const mx::array& nw = (i + 1 < mrl::MiniCPM5Engine::N_LAYERS) ? eng.layers[i + 1].in_norm : eng.final_norm;
        auto [x2, h_next] = eng.fused_res_rmsnorm(xd, mlp_out, nw);
        xd = x2;
        hd = h_next;
      }
      if (has_medusa) last_h_fin = mx::squeeze(hd, 1);
      cur_tok = sample_tok(mx::squeeze(eng.lm_head.forward(hd), 1), cur_B);
      pending.push_back(cur_tok);
      pending_cols.push_back(pos - prefill_end);
      pos = next_pos;
      logical_step++;
      rope_step_off++;

      const int cur_sync = (cur_B > 32) ? 8 : SYNC_EVERY;
      if ((pending.size() & 3u) == 0u && static_cast<int>(pending.size()) < cur_sync) {
        mx::async_eval(cur_tok);
      }

      if (static_cast<int>(pending.size()) >= cur_sync || logical_step >= max_new) {
        mx::eval(pending);
        for (size_t pi = 0; pi < pending.size(); ++pi) {
          const int* ptr = pending[pi].data<int>();
          int dcol = pending_cols[pi];
          for (int b = 0; b < cur_B; ++b) {
            int orig = active_orig[b];
            if (!done[orig]) {
              dec_valid_cpu[orig * max_dec_cols + dcol] = 1;
              res.fed_counts[orig]++;
              slot_rope_cpu[orig]++;
              cur_tok_cpu[orig] = ptr[b];
              if (ptr[b] == EOS1 || ptr[b] == EOS2) {
                done[orig] = true;
                emit_slot_if_stream(orig);
              } else {
                res.outs[orig].push_back(ptr[b]);
                bool no_fence_ramble = !stop_fence_ids.empty() && fence_cnt[orig] == 0 && res.outs[orig].size() >= 64;
                if ((is_fence_tok(ptr[b]) && ++fence_cnt[orig] >= 2) || no_fence_ramble || is_repeat_loop(res.outs[orig])) {
                  done[orig] = true;
                  emit_slot_if_stream(orig);
                }
              }
            }
          }
        }
        pending.clear();
        pending_cols.clear();
        rope_step_off = 0;
        compact_active(pos);
      }
    }

    // 4. Commit decoded KV [prefill_end .. last_pos) back into sess.k_cache / sess.v_cache & exact valid_mask!
    // Skip KV commit on final turn (SESS_STEP_STREAM_LAST) since sess_end() immediately frees the cache!
    const int dec_span = last_pos - prefill_end;
    if (!skip_kv_commit) {
    if (dec_span > 0) {
      if (evicted_chunks.empty()) {
        sess.k_cache = std::move(work_k);
        sess.v_cache = std::move(work_v);
      } else {
        std::vector<int> perm_inv(n_act, 0);
        int cursor = 0;
        for (const auto& chk : evicted_chunks) {
          for (int r : chk.orig_rows) perm_inv[r] = cursor++;
        }
        if (cur_B > 0) {
          for (int r : active_orig) perm_inv[r] = cursor++;
        }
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
          if (cur_B > 0) {
            ks.push_back(mx::slice(work_k[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM}));
            vs.push_back(mx::slice(work_v[i], {0, 0, prefill_end, 0}, {cur_B, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM}));
          }
          mx::array k_all = mx::take(mx::concatenate(ks, 0), inv_idx, 0);
          mx::array v_all = mx::take(mx::concatenate(vs, 0), inv_idx, 0);
          sess.k_cache[i] = mx::slice_update(sess.k_cache[i], k_all, {0, 0, prefill_end, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM});
          sess.v_cache[i] = mx::slice_update(sess.v_cache[i], v_all, {0, 0, prefill_end, 0}, {n_act, mrl::MiniCPM5Engine::N_KV, last_pos, mrl::MiniCPM5Engine::HEAD_DIM});
        }
      }

      // Commit exact per-slot dec_valid_cpu on [prefill_end .. prefill_end + max_dec_cols)
      mx::array exact_dec_vm = mx::astype(
          mx::reshape(mx::array(dec_valid_cpu.data(), {n_act, max_dec_cols}, mx::uint8), {n_act, 1, 1, max_dec_cols}),
          mx::bool_);
      sess.valid_mask = mx::slice_update(
          sess.valid_mask, exact_dec_vm, {0, 0, 0, prefill_end}, {n_act, 1, 1, prefill_end + max_dec_cols});
    } else {
      sess.valid_mask = mx::slice_update(
          sess.valid_mask, mx::zeros({n_act, 1, 1, max_dec_cols}, mx::bool_),
          {0, 0, 0, prefill_end}, {n_act, 1, 1, prefill_end + max_dec_cols});
    }

    for (int b = 0; b < n_act; ++b) {
      sess.rope_pos[b] = slot_rope_cpu[b];
      if (!stream_done) index_ngrams(res.outs[b]);
    }
    sess.write_ptr = last_pos;
    mx::eval(sess.valid_mask);
    mx::eval(sess.k_cache);
    mx::eval(sess.v_cache);
    }

    res.decode_ms = mrl::elapsed_s(t1) * 1000.0;
    for (int b = 0; b < n_act; ++b) emit_slot_if_stream(b);
    return res;
  }

  // Frozen L00..LORA_START-1 prefill cache for repeated identical audit batches (e.g. CT25 across R0..R3) -> 100% bit-exact, 5.25x faster prefill!
  struct FrozenPrefixCache {
    int B = 0, max_p = 0, max_len = 0;
    std::vector<int> pad_lens;
    mx::array pad_1d{0};
    mx::array valid_mask{0};
    mx::array pref_mask{0};
    mx::array x_frozen{0};
    std::vector<mx::array> k_frozen;
    std::vector<mx::array> v_frozen;
  };
  std::unordered_map<std::string, FrozenPrefixCache> gen_caches;

  // High-throughput left-padded batched prefill + custom .metal decode with per-slot temperature sampling!
  std::vector<std::vector<int>> generate_batch(
      const std::vector<std::vector<int>>& prompts, int max_new, const std::vector<float>& temps,
      const std::string& cache_key = "") {
    const int B = static_cast<int>(prompts.size());
    int max_p = 0;
    for (const auto& p : prompts) max_p = std::max(max_p, static_cast<int>(p.size()));
    int max_len = max_p + max_new + 4;

    bool cache_hit = false;
    if (!cache_key.empty()) {
      auto it = gen_caches.find(cache_key);
      if (it != gen_caches.end() && it->second.B == B && it->second.max_p == max_p && it->second.max_len >= max_len) {
        cache_hit = true;
      }
    }

    std::vector<int> pad_lens(B, 0);
    mx::array pad_1d{0}, valid_mask{0}, pref_mask{0}, x{0};
    std::vector<mx::array> k_cache, v_cache;
    k_cache.reserve(mrl::MiniCPM5Engine::N_LAYERS);
    v_cache.reserve(mrl::MiniCPM5Engine::N_LAYERS);

    if (cache_hit) {
      const auto& fc = gen_caches.at(cache_key);
      max_len = fc.max_len;
      pad_lens = fc.pad_lens;
      pad_1d = fc.pad_1d;
      valid_mask = fc.valid_mask;
      pref_mask = fc.pref_mask;
      x = fc.x_frozen;
      for (int i = 0; i < LORA_START; ++i) {
        k_cache.push_back(fc.k_frozen[i]);
        v_cache.push_back(fc.v_frozen[i]);
      }
      for (int i = LORA_START; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        k_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
        v_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
      }
    } else {
      // Left-pad prompts and build validity mask (B, 1, 1, max_len)
      std::vector<int> flat_ids(B * max_p, PAD_ID);
      for (int b = 0; b < B; ++b) {
        int plen = static_cast<int>(prompts[b].size());
        int pad = max_p - plen;
        pad_lens[b] = pad;
        std::copy(prompts[b].begin(), prompts[b].end(), flat_ids.begin() + b * max_p + pad);
      }

      mx::array inp = mx::array(flat_ids.data(), {B, max_p}, mx::int32);
      pad_1d = mx::array(pad_lens.data(), {B}, mx::int32);
      mx::array pad_arr = mx::reshape(pad_1d, {B, 1, 1, 1});
      mx::array k_full = mx::reshape(mx::arange(0, max_len, mx::int32), {1, 1, 1, max_len});
      valid_mask = mx::greater_equal(k_full, pad_arr);  // (B, 1, 1, max_len) bool

      // Prefill attention mask (B, 1, max_p, max_p)
      mx::array q_idx = mx::reshape(mx::arange(0, max_p, mx::int32), {1, 1, max_p, 1});
      mx::array k_idx = mx::reshape(mx::arange(0, max_p, mx::int32), {1, 1, 1, max_p});
      pref_mask = mx::logical_and(mx::less_equal(k_idx, q_idx), mx::greater_equal(k_idx, pad_arr));

      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        k_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
        v_cache.push_back(mx::zeros({B, mrl::MiniCPM5Engine::N_KV, max_len, mrl::MiniCPM5Engine::HEAD_DIM}, mx::bfloat16));
      }
      x = mx::take(eng.embed_w, inp, 0);
    }

    mx::array pref_rope_off = mx::negative(pad_1d);
    const int start_layer = cache_hit ? LORA_START : 0;

    // Batched prefill forward pass (skips frozen L00..LORA_START-1 on cache hit!)
    for (int i = start_layer; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      if (!cache_hit && !cache_key.empty() && i == LORA_START) {
        FrozenPrefixCache fc;
        fc.B = B; fc.max_p = max_p; fc.max_len = max_len;
        fc.pad_lens = pad_lens;
        fc.pad_1d = pad_1d;
        fc.valid_mask = valid_mask;
        fc.pref_mask = pref_mask;
        fc.x_frozen = x;
        fc.k_frozen.assign(k_cache.begin(), k_cache.begin() + LORA_START);
        fc.v_frozen.assign(v_cache.begin(), v_cache.begin() + LORA_START);
        mx::eval({fc.pad_1d, fc.valid_mask, fc.pref_mask, fc.x_frozen});
        mx::eval(fc.k_frozen);
        mx::eval(fc.v_frozen);
        gen_caches[cache_key] = std::move(fc);
      }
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
    constexpr int SYNC_EVERY = 16;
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
        dec_mask = mx::slice(valid_mask, {0, 0, 0, 0}, {cur_B, 1, 1, next_pos});
      }

      for (int i = 0; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
        const auto& L = eng.layers[i];
        mx::array qkv = L.w_qkv.forward(hd);
        auto qkv_outs = eng.qkv_rope_kernel(
            {qkv, dec_rope_off},
            {{cur_B, mrl::MiniCPM5Engine::N_HEADS, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {cur_B, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM},
             {cur_B, mrl::MiniCPM5Engine::N_KV, 1, mrl::MiniCPM5Engine::HEAD_DIM}},
            {qkv.dtype(), qkv.dtype(), qkv.dtype()},
            {cur_B * 20 * 64, 1, 1}, {256, 1, 1},
            {{"T", qkv.dtype()}}, std::nullopt, false, {});
        mx::array q = qkv_outs[0], k = qkv_outs[1], v = qkv_outs[2];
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
      // Async GPU pipelining: kick off Metal command buffer every 4 steps so CPU graph build overlaps GPU!
      if ((pending.size() & 3u) == 0u && static_cast<int>(pending.size()) < SYNC_EVERY) {
        mx::async_eval(cur_tok);
      }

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
        const int dm = eng.layers[0].w_qkv.dense_min_rows;
        const bool crosses_hybrid = eng.is_q4 && (cur_B >= dm) && (n_alive < dm);
        const int min_drop = (cur_B <= 4) ? 1 : std::max(2, cur_B / 4);
        if (n_alive < cur_B && (crosses_hybrid || (cur_B - n_alive >= min_drop))) {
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
      mx::array lora_o = mx::matmul(mx::matmul(o, p[4 * pi]), p[4 * pi + 1]) * LORA_SCALE;
      auto [x1, h2] = mrl::train_res_rmsnorm_bf16(x, mx::add(base_o, lora_o), LW.post_norm);
      if (i + 1 == mrl::MiniCPM5Engine::N_LAYERS) {
        mx::array x1_a = mx::slice(x1, {0, prompt_len, 0}, {1, L, mrl::MiniCPM5Engine::D_MODEL});
        mx::array h2_a = mx::slice(h2, {0, prompt_len, 0}, {1, L, mrl::MiniCPM5Engine::D_MODEL});
        mx::array sw = mrl::train_swiglu(LW.w_gate_up.forward(h2_a));
        mx::array mlp_d = mx::add(mx::matmul(sw, mx::transpose(base_wdown_bf16[pi])),
                                  mx::matmul(mx::matmul(sw, p[4 * pi + 2]), p[4 * pi + 3]) * LORA_SCALE);
        x = mx::add(x1_a, mlp_d);
      } else {
        x = x1;
        mx::array sw = mrl::train_swiglu(LW.w_gate_up.forward(h2));
        mx::array mlp_d = mx::add(mx::matmul(sw, mx::transpose(base_wdown_bf16[pi])),
                                  mx::matmul(mx::matmul(sw, p[4 * pi + 2]), p[4 * pi + 3]) * LORA_SCALE);
        auto [x2, hn] = mrl::train_res_rmsnorm_bf16(x, mlp_d, eng.layers[i + 1].in_norm);
        x = x2;
        h = hn;
      }
    }
    mx::array h_asst = mx::astype(mx::fast::rms_norm(x, eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS), mx::bfloat16);
    mx::array logits = mx::squeeze(eng.lm_head.forward(h_asst), 0);
    return mx::negative(mx::mean(mx::fast::cross_entropy(logits, tgt_asst)));
  }

  std::vector<mx::array> grad_accum;
  int grad_accum_toks = 0;

  static void clip_grads_global_norm(std::vector<mx::array>& grads, float max_norm = 1.0f) {
    mx::array sum_sq = mx::array(0.0f, mx::float32);
    for (const auto& g : grads) {
      sum_sq = mx::add(sum_sq, mx::sum(mx::multiply(g, g)));
    }
    mx::array norm = mx::sqrt(mx::add(sum_sq, mx::array(1e-12f, mx::float32)));
    mx::array coef = mx::minimum(mx::array(1.0f, mx::float32), mx::divide(mx::array(max_norm, mx::float32), norm));
    for (auto& g : grads) g = mx::multiply(g, coef);
  }

  void apply_accumulated_step(float lr) {
    if (grad_accum.empty() || grad_accum_toks <= 0) return;
    float inv = 1.0f / static_cast<float>(grad_accum_toks);
    for (auto& g : grad_accum) g = mx::multiply(g, mx::array(inv, mx::float32));
    clip_grads_global_norm(grad_accum, 1.0f);
    adamw_step(grad_accum, lr);
    grad_accum.clear();
    grad_accum_toks = 0;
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
  // Fast no-grad reference logp under frozen base (uses fused decode kernels, zero autograd overhead!)
  mx::array tail_ref_logp_fast(const mx::array& xp, const mx::array& tgt_asst, int prompt_len) {
    int L = xp.shape(1);
    mx::array x = xp;
    mx::array h = mx::fast::rms_norm(x, eng.layers[LORA_START].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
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
      auto [x1, h2] = eng.fused_res_rmsnorm(x, base_o, LW.post_norm);
      if (i + 1 == mrl::MiniCPM5Engine::N_LAYERS) {
        mx::array x1_a = mx::slice(x1, {0, prompt_len, 0}, {1, L, mrl::MiniCPM5Engine::D_MODEL});
        mx::array h2_a = mx::slice(h2, {0, prompt_len, 0}, {1, L, mrl::MiniCPM5Engine::D_MODEL});
        x = mx::add(x1_a, LW.w_down.forward(eng.fused_swiglu(LW.w_gate_up.forward(h2_a))));
      } else {
        x = x1;
        mx::array mlp_d = LW.w_down.forward(eng.fused_swiglu(LW.w_gate_up.forward(h2)));
        auto [x2, hn] = eng.fused_res_rmsnorm(x, mlp_d, eng.layers[i + 1].in_norm);
        x = x2;
        h = hn;
      }
    }
    mx::array h_asst = mx::fast::rms_norm(x, eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS);
    mx::array logits = mx::squeeze(eng.lm_head.forward(h_asst), 0);
    return mx::negative(mx::mean(mx::fast::cross_entropy(logits, tgt_asst)));
  }

  // True batched (B, max_L, D) frozen prefix L00..LORA_START-1 -> reads weights ONCE for all K sequences!
  mx::array run_prefix_batched(const mx::array& inp_2d) {
    const int B = inp_2d.shape(0), L = inp_2d.shape(1);
    mx::array x = mx::take(eng.embed_w, inp_2d, 0);
    mx::array h = mx::fast::rms_norm(x, eng.layers[0].in_norm, mrl::MiniCPM5Engine::RMS_EPS);
    for (int i = 0; i < LORA_START; ++i) {
      const auto& LW = eng.layers[i];
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {B, L, mrl::MiniCPM5Engine::Q_DIM}), {B, L, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {B, L, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {B, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {B, L, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {B, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      mx::array o = mrl::MiniCPM5Engine::sdpa_compat(q, k, v, mrl::MiniCPM5Engine::ATTN_SCALE, std::string("causal"));
      mx::array attn_out = LW.w_o.forward(mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {B, L, mrl::MiniCPM5Engine::Q_DIM}));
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

  struct RlooMetrics {
    float loss = 0.0f;
    float kl_base = 0.0f;
    float entropy = 0.0f;
    float clip_frac = 0.0f;
  };
  float rloo_kl_beta = 0.02f;

  // Assistant-gathered batched (K, max_L, D) tail L26..41 (Attention W_o + MLP W_down LoRA):
  // Returns flat per-token logprobs (N_asst,) for exact Token-Level IS, Schulman k3 KL, and Token-Level Loss!
  // When fast_nograd==true, LoRA is skipped -> computes EXACT frozen-base (LoRA=0) reference token logprobs!
  mx::array tail_token_logps_batched(
      const mx::array& xp_all, const mx::array& asst_idx, const mx::array& asst_tgts,
      const std::vector<mx::array>& p, bool fast_nograd = false,
      mx::array* out_entropy = nullptr) {
    const int K = xp_all.shape(0), L = xp_all.shape(1);
    mx::array x = xp_all;
    mx::array h = fast_nograd
        ? mx::fast::rms_norm(x, eng.layers[LORA_START].in_norm, mrl::MiniCPM5Engine::RMS_EPS)
        : mx::astype(mx::fast::rms_norm(x, eng.layers[LORA_START].in_norm, mrl::MiniCPM5Engine::RMS_EPS), mx::bfloat16);
    for (int i = LORA_START; i < mrl::MiniCPM5Engine::N_LAYERS; ++i) {
      const auto& LW = eng.layers[i];
      int pi = i - LORA_START;
      mx::array qkv = LW.w_qkv.forward(h);
      mx::array q = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, 0}, {K, L, mrl::MiniCPM5Engine::Q_DIM}), {K, L, mrl::MiniCPM5Engine::N_HEADS, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array k = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM}, {K, L, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}), {K, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      mx::array v = mx::transpose(mx::reshape(mx::slice(qkv, {0, 0, mrl::MiniCPM5Engine::Q_DIM + mrl::MiniCPM5Engine::KV_DIM}, {K, L, mrl::MiniCPM5Engine::Q_DIM + 2 * mrl::MiniCPM5Engine::KV_DIM}), {K, L, mrl::MiniCPM5Engine::N_KV, mrl::MiniCPM5Engine::HEAD_DIM}), {0, 2, 1, 3});
      q = mx::fast::rope(q, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      k = mx::fast::rope(k, mrl::MiniCPM5Engine::HEAD_DIM, false, mrl::MiniCPM5Engine::ROPE_BASE, 1.0f, 0);
      mx::array o = mrl::MiniCPM5Engine::sdpa_compat(q, k, v, mrl::MiniCPM5Engine::ATTN_SCALE, std::string("causal"));
      o = mx::reshape(mx::transpose(o, {0, 2, 1, 3}), {K, L, mrl::MiniCPM5Engine::Q_DIM});
      mx::array attn_o = mx::matmul(o, mx::transpose(base_wo_bf16[pi]));
      if (!fast_nograd) {
        attn_o = mx::add(attn_o, mx::matmul(mx::matmul(o, p[4 * pi]), p[4 * pi + 1]) * LORA_SCALE);
      }
      auto [x1, h2] = fast_nograd
          ? eng.fused_res_rmsnorm(x, attn_o, LW.post_norm)
          : mrl::train_res_rmsnorm_bf16(x, attn_o, LW.post_norm);
      if (i + 1 == mrl::MiniCPM5Engine::N_LAYERS) {
        // Gather ONLY scored assistant rows (N_asst, D) before L41 MLP + lm_head!
        mx::array x1_a = mx::take(mx::reshape(x1, {K * L, mrl::MiniCPM5Engine::D_MODEL}), asst_idx, 0);
        mx::array h2_a = mx::take(mx::reshape(h2, {K * L, mrl::MiniCPM5Engine::D_MODEL}), asst_idx, 0);
        mx::array h2_3d = mx::reshape(h2_a, {1, asst_idx.shape(0), mrl::MiniCPM5Engine::D_MODEL});
        mx::array sw = fast_nograd
            ? mx::squeeze(eng.fused_swiglu(LW.w_gate_up.forward(h2_3d)), 0)
            : mx::squeeze(mrl::train_swiglu(LW.w_gate_up.forward(h2_3d)), 0);
        mx::array mlp_d = mx::matmul(sw, mx::transpose(base_wdown_bf16[pi]));
        if (!fast_nograd) {
          mlp_d = mx::add(mlp_d, mx::matmul(mx::matmul(sw, p[4 * pi + 2]), p[4 * pi + 3]) * LORA_SCALE);
        }
        x = mx::add(x1_a, mlp_d);
      } else {
        x = x1;
        mx::array sw = fast_nograd
            ? eng.fused_swiglu(LW.w_gate_up.forward(h2))
            : mrl::train_swiglu(LW.w_gate_up.forward(h2));
        mx::array mlp_d = mx::matmul(sw, mx::transpose(base_wdown_bf16[pi]));
        if (!fast_nograd) {
          mlp_d = mx::add(mlp_d, mx::matmul(mx::matmul(sw, p[4 * pi + 2]), p[4 * pi + 3]) * LORA_SCALE);
        }
        auto [x2, hn] = fast_nograd
            ? eng.fused_res_rmsnorm(x, mlp_d, eng.layers[i + 1].in_norm)
            : mrl::train_res_rmsnorm_bf16(x, mlp_d, eng.layers[i + 1].in_norm);
        x = x2;
        h = hn;
      }
    }
    mx::array h_asst = fast_nograd
        ? mx::fast::rms_norm(x, eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS)
        : mx::astype(mx::fast::rms_norm(x, eng.final_norm, mrl::MiniCPM5Engine::RMS_EPS), mx::bfloat16);
    mx::array logits = eng.lm_head.forward(h_asst);  // (N_asst, V)
    if (out_entropy != nullptr) {
      mx::array lg32 = mx::astype(mx::stop_gradient(logits), mx::float32);
      mx::array lp = mx::subtract(lg32, mx::logsumexp(lg32, -1, true));
      *out_entropy = mx::negative(mx::mean(mx::sum(mx::multiply(mx::exp(lp), lp), -1)));
    }
    return mx::negative(mx::fast::cross_entropy(logits, asst_tgts));  // (N_asst,) float32 per-token logp!
  }

  // Frontier-Lab DAPO/RLOO Step:
  // 1) True Token-Level IS Ratio against behavior policy log pi_old(a_t) (corrects off-policy + Q4/BF16 mismatch!)
  // 2) Clip-Higher [1 - 0.20, 1 + 0.28] (prevents entropy collapse!)
  // 3) Token-Level Schulman k3 Unbiased Non-Negative KL against frozen base (LoRA=0)!
  // 4) Token-Level Loss Aggregation (eliminates Dr.GRPO/DAPO length bias!)
  // 5) Exact multi-turn assistant_mask (sandbox <tool_response> tokens NEVER enter gradients!)
  RlooMetrics step_rloo_batch(
      const std::vector<std::vector<int>>& seqs,
      const std::vector<int>& plens,
      const std::vector<float>& advs,
      float lr,
      float kl_beta = -1.0f,
      const std::vector<std::vector<uint8_t>>& masks = {},
      const std::vector<std::vector<float>>& old_logps = {},
      bool do_step = true) {
    if (kl_beta < 0.0f) kl_beta = rloo_kl_beta;
    const int K = static_cast<int>(seqs.size());
    int max_L = 0;
    for (const auto& s : seqs) max_L = std::max(max_L, static_cast<int>(s.size()) - 1);
    std::vector<int> flat_inp(K * max_L, PAD_ID);
    std::vector<int> sls(K), eff_plens(K);
    for (int k = 0; k < K; ++k) {
      int sl = static_cast<int>(seqs[k].size()) - 1;
      int pl = std::min(plens[k], sl - 1);
      sls[k] = sl;
      eff_plens[k] = pl;
      std::copy(seqs[k].begin(), seqs[k].begin() + sl, flat_inp.begin() + k * max_L);
    }
    mx::array xp_all = run_prefix_batched(mx::array(flat_inp.data(), {K, max_L}, mx::int32));
    mx::eval(xp_all);

    // Build flat assistant-token gather indices + per-token advantage + behavior-policy old_logp!
    std::vector<int> asst_idx_v, asst_tgt_v;
    std::vector<float> asst_adv_v, asst_old_lp_v;
    bool has_any_old_lp = false;
    for (int k = 0; k < K; ++k) {
      int sl = sls[k], pl = eff_plens[k];
      size_t start_sz = asst_idx_v.size();
      bool has_mask = (static_cast<size_t>(k) < masks.size() && masks[k].size() == seqs[k].size());
      bool has_lp = (static_cast<size_t>(k) < old_logps.size() && old_logps[k].size() == seqs[k].size());
      if (has_mask) {
        for (int pos = 0; pos < sl; ++pos) {
          if (masks[k][pos + 1] != 0) {
            asst_idx_v.push_back(k * max_L + pos);
            asst_tgt_v.push_back(seqs[k][pos + 1]);
            asst_adv_v.push_back(advs[k]);
            float olp = has_lp ? old_logps[k][pos + 1] : 0.0f;
            if (olp < -1e-6f) has_any_old_lp = true;
            asst_old_lp_v.push_back(olp);
          }
        }
      }
      if (asst_idx_v.size() == start_sz) {
        for (int pos = pl; pos < sl; ++pos) {
          asst_idx_v.push_back(k * max_L + pos);
          asst_tgt_v.push_back(seqs[k][pos + 1]);
          asst_adv_v.push_back(advs[k]);
          float olp = has_lp ? old_logps[k][pos + 1] : 0.0f;
          if (olp < -1e-6f) has_any_old_lp = true;
          asst_old_lp_v.push_back(olp);
        }
      }
    }
    const int n_asst = static_cast<int>(asst_idx_v.size());
    mx::array asst_idx = mx::array(asst_idx_v.data(), {n_asst}, mx::int32);
    mx::array asst_tgts = mx::array(asst_tgt_v.data(), {n_asst}, mx::int32);
    mx::array asst_adv = mx::array(asst_adv_v.data(), {n_asst}, mx::float32);
    mx::array asst_old_lp = mx::array(asst_old_lp_v.data(), {n_asst}, mx::float32);

    // True Frozen-Base (LoRA=0) per-token reference logprobs for Schulman k3 KL anchor!
    mx::array base_tok_lps = mx::stop_gradient(tail_token_logps_batched(xp_all, asst_idx, asst_tgts, params, /*fast_nograd=*/true));
    mx::eval(base_tok_lps);

    mx::array ent_arr = mx::array(0.0f, mx::float32);
    mx::array kl_arr = mx::array(0.0f, mx::float32);
    mx::array clip_arr = mx::array(0.0f, mx::float32);
    constexpr float CLIP_LOW = 0.20f;
    constexpr float CLIP_HIGH = 0.28f;  // DAPO Clip-Higher: prevents entropy collapse!

    auto vg = mx::value_and_grad([&](const std::vector<mx::array>& p) -> std::vector<mx::array> {
      mx::array tok_lps = tail_token_logps_batched(xp_all, asst_idx, asst_tgts, p, /*fast_nograd=*/false, &ent_arr);
      // Behavior policy logp: use exact rollout old_logp where available (< 0), fallback to stop_grad(tok_lps)
      mx::array old_lps = has_any_old_lp
          ? mx::where(mx::less(asst_old_lp, mx::array(-1e-6f)), asst_old_lp, mx::stop_gradient(tok_lps))
          : mx::stop_gradient(tok_lps);
      // 1. Token-level IS ratio against behavior policy pi_old (corrects off-policy + Q4/BF16 mismatch!)
      mx::array log_ratio = mx::clip(mx::subtract(tok_lps, old_lps), mx::array(-5.0f), mx::array(5.0f));
      mx::array ratio = mx::exp(log_ratio);
      mx::array ratio_clip = mx::clip(ratio, mx::array(1.0f - CLIP_LOW), mx::array(1.0f + CLIP_HIGH));
      mx::array surr1 = mx::multiply(asst_adv, ratio);
      mx::array surr2 = mx::multiply(asst_adv, ratio_clip);
      mx::array pg_tok = mx::negative(mx::minimum(surr1, surr2));

      // 2. Token-level Schulman k3 unbiased non-negative KL(pi_theta || pi_ref) = r - log(r) - 1, r = pi_ref / pi_theta
      mx::array log_r_ref = mx::clip(mx::subtract(base_tok_lps, tok_lps), mx::array(-10.0f), mx::array(10.0f));
      mx::array kl_tok = mx::subtract(mx::subtract(mx::exp(log_r_ref), log_r_ref), mx::array(1.0f));

      // 3. Token-level loss aggregation (DAPO/Dr.GRPO: zero length bias!)
      kl_arr = mx::mean(mx::stop_gradient(kl_tok));
      mx::array clipped = mx::logical_or(mx::less(ratio, mx::array(1.0f - CLIP_LOW)),
                                         mx::greater(ratio, mx::array(1.0f + CLIP_HIGH)));
      clip_arr = mx::mean(mx::astype(mx::stop_gradient(clipped), mx::float32));
      return {mx::mean(mx::add(pg_tok, mx::multiply(mx::array(kl_beta), kl_tok)))};
    }, argnums);

    auto [vals, grads] = vg(params);
    if (do_step) {
      clip_grads_global_norm(grads, 1.0f);
      adamw_step(grads, lr);
    } else {
      // Exact token-weighted gradient accumulation across all micro-batches in a round!
      mx::array w_tok = mx::array(static_cast<float>(n_asst), mx::float32);
      if (grad_accum.empty()) {
        grad_accum.reserve(grads.size());
        for (const auto& g : grads) grad_accum.push_back(mx::multiply(g, w_tok));
      } else {
        for (size_t i = 0; i < grads.size(); ++i) {
          grad_accum[i] = mx::add(grad_accum[i], mx::multiply(grads[i], w_tok));
        }
      }
      grad_accum_toks += n_asst;
      mx::eval(grad_accum);
    }
    mx::eval({vals[0], kl_arr, ent_arr, clip_arr});
    RlooMetrics m;
    m.loss = vals[0].item<float>();
    m.kl_base = kl_arr.item<float>();
    m.entropy = ent_arr.item<float>();
    m.clip_frac = clip_arr.item<float>();
    return m;
  }
};

int main(int argc, char** argv) {
  mx::set_default_device(mx::Device::gpu);
  std::string model_path = "/Users/shiqi/models/MiniCPM5-2B/model-00000-of-00001.safetensors";
  std::string medusa_path;
  bool quantize_q = true;
  bool true_hybrid = false;
  int q_bits = 4;
  int q_group = 128;
  int dense_min = 64;
  int listen_port = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bf16") { quantize_q = false; true_hybrid = false; }
    else if (a == "--q8") { quantize_q = true; true_hybrid = false; q_bits = 8; q_group = 64; dense_min = 64; }
    else if (a == "--q4") { quantize_q = true; true_hybrid = false; q_bits = 4; q_group = 128; dense_min = 64; }
    else if (a == "--true-hybrid-q8") { quantize_q = true; true_hybrid = true; q_bits = 8; q_group = 64; dense_min = 20; }
    else if (a == "--true-hybrid-q4") { quantize_q = true; true_hybrid = true; q_bits = 4; q_group = 128; dense_min = 20; }
    else if (a == "--true-hybrid-q3") { quantize_q = true; true_hybrid = true; q_bits = 3; q_group = 128; dense_min = 20; }
    else if (a == "--dense-min" && i + 1 < argc) { dense_min = std::stoi(argv[++i]); }
    else if (a == "--medusa" && i + 1 < argc) { medusa_path = argv[++i]; }
    else if (a == "--listen" && i + 1 < argc) { listen_port = std::stoi(argv[++i]); }
    else { model_path = a; }
  }

  RLWorker worker(model_path, quantize_q, q_bits, q_group, dense_min, true_hybrid);
  if (!medusa_path.empty()) worker.load_medusa(medusa_path);

  int srv_fd = -1;
  if (listen_port > 0) {
    srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(listen_port));
    if (bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      throw std::runtime_error("metal_rl_worker --listen bind() failed");
    }
    listen(srv_fd, 8);
    std::cerr << "[metal_rl_worker] TCP listening on :" << listen_port << "\n";
  }

  auto serve_session = [&]() {
    std::cout << "READY\n" << std::flush;
    std::string cmd;
    while (std::cin >> cmd) {
    if (cmd == "GEN" || cmd == "GEN_CACHED") {
      std::string cache_key;
      if (cmd == "GEN_CACHED") std::cin >> cache_key;
      int B, max_new;
      std::cin >> B >> max_new;
      std::vector<float> temps(B);
      for (int b = 0; b < B; ++b) std::cin >> temps[b];
      std::string dummy;
      std::getline(std::cin, dummy);
      std::vector<std::vector<int>> prompts(B);
      for (int b = 0; b < B; ++b) prompts[b] = read_int_line();
      auto outs = worker.generate_batch(prompts, max_new, temps, cache_key);
      std::cout << "OUT " << B << "\n";
      for (int b = 0; b < B; ++b) {
        for (size_t j = 0; j < outs[b].size(); ++j) {
          if (j) std::cout << ' ';
          std::cout << outs[b][j];
        }
        std::cout << "\n";
      }
      std::cout << std::flush;
    } else if (cmd == "PREFIX_WARM") {
      std::string dummy;
      std::getline(std::cin, dummy);
      auto ids = read_int_line();
      double ms = worker.prefix_warm(ids);
      std::cout << "OK " << std::fixed << std::setprecision(2) << ms << "\n" << std::flush;
    } else if (cmd == "GEN_PREFIX") {
      int max_new = 256;
      float temp = 0.0f;
      std::cin >> max_new >> temp;
      std::string dummy;
      std::getline(std::cin, dummy);
      auto prompt = read_int_line();
      auto out = worker.generate_with_prefix(prompt, max_new, temp);
      std::cout << "OUT 1\n";
      for (size_t j = 0; j < out.size(); ++j) {
        if (j) std::cout << ' ';
        std::cout << out[j];
      }
      std::cout << "\n" << std::flush;
    } else if (cmd == "SESS_INIT") {
      int B, max_len;
      std::cin >> B >> max_len;
      worker.sess_init(B, max_len);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "SESS_STEP" || cmd == "SESS_STEP_STREAM" || cmd == "SESS_STEP_STREAM_LAST") {
      int n_act, max_new;
      std::cin >> n_act >> max_new;
      std::vector<int> slots(n_act);
      std::vector<float> temps(n_act);
      for (int b = 0; b < n_act; ++b) std::cin >> slots[b] >> temps[b];
      std::string dummy;
      std::getline(std::cin, dummy);
      std::vector<std::vector<int>> deltas(n_act);
      for (int b = 0; b < n_act; ++b) deltas[b] = read_int_line();
      worker.stream_done = (cmd == "SESS_STEP_STREAM" || cmd == "SESS_STEP_STREAM_LAST");
      worker.skip_kv_commit = (cmd == "SESS_STEP_STREAM_LAST");
      auto sr = worker.sess_step(slots, deltas, max_new, temps);
      if (worker.stream_done) {
        std::cout << "STEP_END " << std::fixed << std::setprecision(2)
                  << sr.prefill_ms << " " << sr.decode_ms << "\n" << std::flush;
      } else {
        std::cout << "OUT " << n_act << " " << std::fixed << std::setprecision(2)
                  << sr.prefill_ms << " " << sr.decode_ms << "\n";
        for (int b = 0; b < n_act; ++b) {
          std::cout << sr.fed_counts[b];
          for (int tok_id : sr.outs[b]) std::cout << ' ' << tok_id;
          std::cout << "\n";
        }
        std::cout << std::flush;
      }
      worker.stream_done = false;
      worker.skip_kv_commit = false;
    } else if (cmd == "POOL_INIT") {
      int ms, ml;
      std::cin >> ms >> ml;
      worker.pool_init(ms, ml);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "POOL_FREE") {
      int k;
      std::cin >> k;
      std::vector<int> fs(k);
      for (int i = 0; i < k; ++i) std::cin >> fs[i];
      worker.pool_free(fs);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "POOL_PREFILL") {
      int n;
      std::cin >> n;
      std::vector<int> slots(n), mnews(n);
      std::vector<float> temps(n);
      for (int j = 0; j < n; ++j) std::cin >> slots[j] >> temps[j] >> mnews[j];
      std::string dummy;
      std::getline(std::cin, dummy);
      std::vector<std::vector<int>> deltas(n);
      for (int j = 0; j < n; ++j) deltas[j] = read_int_line();
      double pms = worker.pool_prefill(slots, temps, mnews, deltas);
      std::cout << "PREFILL_END " << std::fixed << std::setprecision(2) << pms << "\n" << std::flush;
    } else if (cmd == "POOL_DECODE_TICK") {
      int n_steps;
      std::cin >> n_steps;
      auto [dms, still] = worker.pool_decode_tick(n_steps);
      std::cout << "TICK_END " << std::fixed << std::setprecision(2) << dms << " " << still << "\n" << std::flush;
    } else if (cmd == "POOL_END") {
      worker.pool_end();
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "SESS_END") {
      worker.sess_end();
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "STOP_FENCE") {
      int k;
      std::cin >> k;
      worker.stop_fence_ids.resize(k);
      for (int i = 0; i < k; ++i) std::cin >> worker.stop_fence_ids[i];
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "WARM_NGRAMS") {
      int n_lines;
      std::cin >> n_lines;
      std::string dummy;
      std::getline(std::cin, dummy);
      for (int l = 0; l < n_lines; ++l) worker.index_ngrams(read_int_line());
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "SAVE_LORA") {
      std::string p;
      std::cin >> p;
      worker.save_lora(p);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "LOAD_LORA") {
      std::string p;
      std::cin >> p;
      worker.load_lora(p);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "AVG_LORA") {
      std::string p;
      float ws, wo;
      std::cin >> p >> ws >> wo;
      worker.avg_lora(p, ws, wo);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "GET_LORA_BIN") {
      const std::string tmp = "/tmp/.mrl_bin_send.safetensors";
      worker.save_lora(tmp);
      std::ifstream ifs(tmp, std::ios::binary | std::ios::ate);
      size_t sz = static_cast<size_t>(ifs.tellg());
      ifs.seekg(0, std::ios::beg);
      std::string buf(sz, '\0');
      ifs.read(buf.data(), static_cast<std::streamsize>(sz));
      std::cout << "LORA_BIN " << sz << "\n";
      std::cout.write(buf.data(), static_cast<std::streamsize>(sz));
      std::cout << std::flush;
    } else if (cmd == "PUT_LORA_BIN") {
      size_t sz = 0;
      std::cin >> sz;
      std::string dummy;
      std::getline(std::cin, dummy);
      std::string buf(sz, '\0');
      std::cin.read(buf.data(), static_cast<std::streamsize>(sz));
      const std::string tmp = "/tmp/.mrl_bin_recv.safetensors";
      std::ofstream ofs(tmp, std::ios::binary);
      ofs.write(buf.data(), static_cast<std::streamsize>(sz));
      ofs.close();
      worker.load_lora(tmp);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "AVG_LORA_BIN") {
      float ws = 0.5f, wo = 0.5f;
      size_t sz = 0;
      std::cin >> ws >> wo >> sz;
      std::string dummy;
      std::getline(std::cin, dummy);
      std::string buf(sz, '\0');
      std::cin.read(buf.data(), static_cast<std::streamsize>(sz));
      const std::string tmp = "/tmp/.mrl_bin_avg.safetensors";
      std::ofstream ofs(tmp, std::ios::binary);
      ofs.write(buf.data(), static_cast<std::streamsize>(sz));
      ofs.close();
      worker.avg_lora(tmp, ws, wo);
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
    } else if (cmd == "SET_KL_BETA") {
      float b = 0.02f;
      std::cin >> b;
      worker.rloo_kl_beta = std::clamp(b, 0.0f, 0.5f);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "RLOO_BATCH" || cmd == "RLOO_BATCH_MASK" || cmd == "RLOO_BATCH_FULL" || cmd == "RLOO_ACCUM_FULL") {
      int K;
      float lr;
      std::cin >> K >> lr;
      std::vector<float> advs(K);
      std::vector<int> plens(K);
      for (int k = 0; k < K; ++k) std::cin >> advs[k] >> plens[k];
      std::string dummy;
      std::getline(std::cin, dummy);
      std::vector<std::vector<int>> seqs(K);
      for (int k = 0; k < K; ++k) seqs[k] = read_int_line();
      std::vector<std::vector<uint8_t>> masks;
      if (cmd == "RLOO_BATCH_MASK" || cmd == "RLOO_BATCH_FULL" || cmd == "RLOO_ACCUM_FULL") {
        masks.resize(K);
        for (int k = 0; k < K; ++k) {
          auto ml = read_int_line();
          masks[k].reserve(ml.size());
          for (int v : ml) masks[k].push_back(v ? 1 : 0);
        }
      }
      std::vector<std::vector<float>> old_lps;
      if (cmd == "RLOO_BATCH_FULL" || cmd == "RLOO_ACCUM_FULL") {
        old_lps.resize(K);
        for (int k = 0; k < K; ++k) old_lps[k] = read_float_line();
      }
      bool do_step = (cmd != "RLOO_ACCUM_FULL");
      auto m = worker.step_rloo_batch(seqs, plens, advs, lr, -1.0f, masks, old_lps, do_step);
      std::cout << "OK " << std::fixed << std::setprecision(5) << m.loss << ' '
                << m.kl_base << ' ' << m.entropy << ' ' << m.clip_frac << "\n" << std::flush;
    } else if (cmd == "RLOO_STEP") {
      float lr = 1.2e-5f;
      std::cin >> lr;
      worker.apply_accumulated_step(lr);
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "MERGE") {
      worker.sync_lora_to_inference();
      std::cout << "OK\n" << std::flush;
    } else if (cmd == "QUIT") {
      break;
    }
    }
  };

  if (srv_fd >= 0) {
    int saved_in = dup(STDIN_FILENO);
    int saved_out = dup(STDOUT_FILENO);
    while (true) {
      int cfd = accept(srv_fd, nullptr, nullptr);
      if (cfd < 0) continue;
      dup2(cfd, STDIN_FILENO);
      dup2(cfd, STDOUT_FILENO);
      close(cfd);
      std::cin.clear();
      std::cout.clear();
      serve_session();
      dup2(saved_in, STDIN_FILENO);
      dup2(saved_out, STDOUT_FILENO);
    }
    close(srv_fd);
  } else {
    serve_session();
  }
  return 0;
}
