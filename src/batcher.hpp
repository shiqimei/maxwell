#pragma once
// Microsecond Continuous Batching Scheduler for Multi-Turn RL Sandboxes (C++20).
// Manages B active KV-cache slots: whenever any slot emits EOS or hits max_tokens,
// it is immediately recycled for the next queued sandbox prompt without waiting for slow slots!

#include <deque>
#include <functional>
#include <iostream>
#include <vector>
#include "mlx/mlx.h"

namespace mrl {
namespace mx = mlx::core;

struct RolloutRequest {
  int req_id = 0;
  std::vector<int> prompt_ids;
  std::vector<int> output_ids;
  int max_new_tokens = 128;
  bool finished = false;
};

struct SlotState {
  bool active = false;
  int req_idx = -1;
  int pos = 0;
  int gen_count = 0;
};

class ContinuousBatcher {
 public:
  int B;
  int max_len;
  std::vector<SlotState> slots;
  std::deque<int> waiting;

  ContinuousBatcher(int batch_size, int max_seq_len)
      : B(batch_size), max_len(max_seq_len), slots(batch_size) {}

  void enqueue(int req_idx) { waiting.push_back(req_idx); }

  // Assign any free slots from waiting queue; returns number of newly admitted slots.
  int admit_waiting(const std::vector<RolloutRequest>& reqs) {
    int admitted = 0;
    for (int s = 0; s < B && !waiting.empty(); ++s) {
      if (!slots[s].active) {
        int ridx = waiting.front();
        waiting.pop_front();
        slots[s] = SlotState{true, ridx, static_cast<int>(reqs[ridx].prompt_ids.size()), 0};
        admitted++;
      }
    }
    return admitted;
  }

  // Mark completed slots free in O(B) microseconds so they are immediately reused on the next step!
  int retire_finished(std::vector<RolloutRequest>& reqs, const std::vector<int>& new_toks, int eos1, int eos2) {
    int retired = 0;
    for (int s = 0; s < B; ++s) {
      if (!slots[s].active) continue;
      auto& r = reqs[slots[s].req_idx];
      int t = new_toks[s];
      if (t == eos1 || t == eos2 || slots[s].gen_count + 1 >= r.max_new_tokens || slots[s].pos + 1 >= max_len) {
        r.finished = true;
        slots[s].active = false;
        retired++;
      } else {
        r.output_ids.push_back(t);
        slots[s].pos++;
        slots[s].gen_count++;
      }
    }
    return retired;
  }

  bool has_work() const {
    if (!waiting.empty()) return true;
    for (const auto& s : slots) {
      if (s.active) return true;
    }
    return false;
  }
};

}  // namespace mrl
