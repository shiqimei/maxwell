#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>
#include "mlx/mlx.h"

namespace mrl {
namespace mx = mlx::core;

enum class PromptMode { independent, paired, shared };

struct OrpoOptions {
  PromptMode prompts = PromptMode::independent;
  bool bf16_blocks = false;
  std::uint64_t seed = 20270170;
  int rank0_pairs = 3;
  bool bf16_head = false;
  bool share_attention = false;
  bool use_rloo = false;
  bool overlap_reduce = false;
  bool compact_tail = false;
};

struct OrpoStep {
  mx::array loss;
  std::vector<mx::array> gradients;
  std::vector<mx::array> parameters;  // Post-update snapshot for tests only.
};

// Chosen rows precede rejected rows. A shared pair stores [prompt, chosen,
// rejected] between attention calls. Each answer attends to the full prompt
// and its own causal prefix, with positions starting at the prompt length.
struct OrpoPairs {
  int pairs;
  int length;  // Input rows per sequence, excluding the final target.
  int prompt;
  bool shared;

  mx::array inputs(const mx::array& ids) const {
    if (pairs <= 0 || prompt <= 0 || prompt >= length || ids.ndim() != 2 ||
        ids.shape(0) != 2 * pairs || ids.shape(1) != length + 1)
      throw std::invalid_argument("invalid ORPO batch shape or prompt length");
    if (!shared) return mx::slice(ids, {0, 0}, {2 * pairs, length});
    auto chosen = mx::slice(ids, {0, 0}, {pairs, prompt});
    auto rejected = mx::slice(ids, {pairs, 0}, {2 * pairs, prompt});
    if (!mx::array_equal(chosen, rejected).item<bool>())
      throw std::invalid_argument("ORPO sharing requires identical prompt IDs in each pair");
    return mx::concatenate({mx::slice(ids, {0, 0}, {pairs, length}),
                            mx::slice(ids, {pairs, prompt}, {2 * pairs, length})}, 1);
  }

  mx::array expand_qkv(const mx::array& packed) const {
    if (!shared) return packed;
    auto parts = mx::split(packed, mx::Shape{prompt, length}, 1);
    // Autograd sums both contributions to the shared prompt.
    return mx::concatenate({mx::concatenate({parts[0], parts[0]}, 0),
                            mx::concatenate({parts[1], parts[2]}, 0)}, 1);
  }

  mx::array compact_attention(const mx::array& output) const {
    if (!shared) return output;
    auto rows = mx::split(output, 2, 0);
    // Causality makes the two prompt outputs identical.
    return mx::concatenate({rows[0], mx::slice(rows[1], {0, prompt, 0},
                                              {pairs, length, output.shape(-1)})}, 1);
  }

  mx::array answers(const mx::array& hidden) const {
    if (!shared)
      return mx::slice(hidden, {0, prompt, 0}, {2 * pairs, length, hidden.shape(-1)});
    auto parts = mx::split(hidden, mx::Shape{prompt, length}, 1);
    return mx::concatenate({parts[1], parts[2]}, 0);
  }
};

}  // namespace mrl
