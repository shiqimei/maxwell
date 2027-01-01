#pragma once
// Algorithmic work of dense matrix products. A multiply-add counts as two
// FLOPs even when weights are stored in a quantized format.
namespace mrl {

struct ModelWork {
  int layers, hidden, intermediate, query, kv, vocab;

  constexpr double mlp_weights() const { return 3.0 * hidden * intermediate; }
  constexpr double block_weights() const {
    return mlp_weights() + 2.0 * hidden * (query + kv);
  }
  constexpr double head_weights() const { return double(hidden) * vocab; }

  constexpr double decode_flops(double mean_context) const {
    double linear = 2 * (layers * block_weights() + head_weights());
    return linear + 4.0 * layers * query * mean_context;
  }

  // Input tok/s includes the final token, even though it is only a target.
  // For a frozen linear layer the backward pass needs only the input gradient.
  constexpr double orpo_flops(int seq_len, int head_rows, int first_lora, int rank,
                              int shared_prompt_rows = 0, bool share_attention = false,
                              bool compact_tail = false) const {
    int active = layers - first_lora;
    double body = 2.0 * layers * block_weights();
    // The first adapter sits on W_o. Its attention inputs are constants.
    body += 2.0 * ((active - 1) * block_weights() + mlp_weights());
    // LoRA forward, weight gradients and input gradients, excluding the
    // constant input to the first adapter's A matrix.
    body += 6.0 * active * rank * (query + hidden) - 2.0 * query * rank;
    // Causal QK and AV products have mean context seq_len / 2, with
    // two additional products per operation in the differentiable layers.
    double causal_pairs = (seq_len - 1) * (seq_len / 2.0);
    // Sharing removes one triangle of prompt queries per pair of sequences.
    if (share_attention)
      causal_pairs -= shared_prompt_rows * (shared_prompt_rows + 1.0) / 4.0;
    double attention = 4.0 * query * causal_pairs * (layers + 2 * (active - 1));
    // Both branches still score their own answers.
    double linear_rows = seq_len - 1 - shared_prompt_rows / 2.0;
    // Skip both forward and input gradients of the final frozen MLP for
    // unscored rows. The last attention and its adapter still run in full.
    double saved = compact_tail ? 4.0 * mlp_weights() * (linear_rows - head_rows) : 0.0;
    return (body * linear_rows + attention - saved
            + 4.0 * head_weights() * head_rows) / seq_len;
  }
};

}  // namespace mrl
