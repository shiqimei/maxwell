#pragma once

#include "engine.hpp"
#include "lookup_policy.hpp"

namespace mrl::lookup {

struct Result {
  Tokens tokens;
  Stats stats;
  double seconds = 0;
};

inline Result generate(const MiniCPM5Engine& model, const Tokens& prompt, int cap, int draft_limit) {
  if (!model.is_q4 || model.q_bits != 4)
    throw std::invalid_argument("Prompt lookup requires Q4 weights");
  if (prompt.empty() || cap < 0 || draft_limit < 0 || draft_limit > MAX_DRAFT ||
      prompt.size() > size_t(std::numeric_limits<int>::max() - cap) ||
      prompt.size() > size_t(std::numeric_limits<int>::max() / model.D_FF))
    throw std::invalid_argument("Invalid prompt length, generation cap or draft length");
  for (int id : prompt)
    if (id < 0 || id >= model.embed_w.shape(0)) throw std::invalid_argument("Invalid prompt ID");
  if (!cap) return {};

  Result result;
  Tokens history = prompt;
  history.reserve(prompt.size() + cap);
  int prefix = static_cast<int>(prompt.size()) - 1;
  std::vector<mx::array> keys, values;
  for (int i = 0; i < model.N_LAYERS; ++i) {
    mx::Shape shape{1, model.N_KV, prefix + cap, model.HEAD_DIM};
    keys.push_back(mx::zeros(shape, mx::bfloat16));
    values.push_back(mx::zeros(shape, mx::bfloat16));
  }
  if (prefix > 0) {
    auto input = mx::array(prompt.begin(), {1, prefix}, mx::int32);
    model.verify_chunk(input, keys, values, 0, /*prefill_only=*/true);
  }
  mx::eval(keys);
  mx::eval(values);

  auto start = Clock::now();
  while (!result.stats.eos) {
    int remaining = cap - static_cast<int>(history.size() - prompt.size());
    if (!remaining) break;
    // Reserve one output for the correction/bonus. The next write starts
    // at the last committed token, overwriting any rejected cache suffix.
    auto draft = propose(history, std::min(draft_limit, remaining - 1));
    int pos = static_cast<int>(history.size()) - 1;
    auto predict = [&]() {
      if (draft.empty())
        return model.decode_step(mx::array({history.back()}, mx::int32), keys, values, pos);
      Tokens chunk{history.back()};
      chunk.insert(chunk.end(), draft.begin(), draft.end());
      auto input = mx::array(chunk.begin(), {static_cast<int>(chunk.size())}, mx::int32);
      return model.decode_step<true>(input, keys, values, pos);
    };
    auto prediction = mx::astype(predict(), mx::int32);
    mx::eval(prediction);
    result.stats.commit(history, draft, {prediction.data<int>(), prediction.size()});
  }
  result.seconds = elapsed_s(start);
  result.tokens.assign(history.begin() + prompt.size(), history.end());
  return result;
}

inline bool benchmark(const MiniCPM5Engine& model, const std::string& path, int rank) {
  constexpr int cap = 128, repeats = 4;
  double greedy_s = 0, lookup_s = 0;
  size_t count = 0;
  auto prompts = read_prompts(path, model.embed_w.shape(0));
  for (const auto& prompt : prompts) {
    auto run = [&](int k) { return generate(model, prompt.ids, cap, k); };
    auto reference = run(0);
    auto matches = [&](const Result& result) {
      return result.tokens == reference.tokens && result.stats.eos == reference.stats.eos;
    };
    auto warm = run(MAX_DRAFT);
    if (!matches(warm)) {
      std::cerr << "[Rank " << rank << "] Lookup warmup mismatch on " << prompt.name << "\n";
      return false;
    }
    double base = 0, opt = 0;
    for (int i = 0; i < repeats; ++i) {
      // Alternate the order to reduce sensitivity to drift in GPU speed.
      for (bool lookup_first : {true, false}) {
        bool use_lookup = lookup_first != (i % 2);
        auto out = run(use_lookup ? MAX_DRAFT : 0);
        if (!matches(out)) {
          std::cerr << "[Rank " << rank << "] Lookup benchmark mismatch on " << prompt.name << "\n";
          return false;
        }
        (use_lookup ? opt : base) += out.seconds;
      }
    }
    size_t n = reference.tokens.size() * repeats;
    count += n;
    greedy_s += base;
    lookup_s += opt;
    std::cout << "[Rank " << rank << "] " << prompt.name << " tokens=" << reference.tokens.size()
              << " eos=" << warm.stats.eos << " rounds=" << warm.stats.rounds
              << " accepted=" << warm.stats.accepted << "/" << warm.stats.proposed
              << " rejected_rounds=" << warm.stats.rejected_rounds
              << std::fixed << std::setprecision(5) << " greedy_s=" << base << " lookup_s=" << opt
              << std::setprecision(1) << " greedy=" << n / base << " lookup=" << n / opt
              << " tok/s, parity PASS\n" << std::flush;
  }
  std::cout << "[Rank " << rank << "] Measured B=1, " << repeats << " repeats, " << count
            << " delivered tokens per mode, excluding prefill, K=" << MAX_DRAFT
            << std::fixed << std::setprecision(5) << " greedy_s=" << greedy_s
            << " lookup_s=" << lookup_s << std::setprecision(1) << " greedy=" << count / greedy_s
            << " lookup=" << count / lookup_s << " tok/s, parity PASS\n" << std::flush;
  return true;
}

}  // namespace mrl::lookup
