#pragma once

#include <algorithm>
#include <charconv>
#include <fstream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mrl::lookup {
using Tokens = std::vector<int>;
constexpr int MAX_DRAFT = 3;

struct Prompt {
  std::string name;
  Tokens ids;
};

inline std::vector<Prompt> read_prompts(const std::string& path, int vocab) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open prompt file " + path);
  std::vector<Prompt> prompts;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream row(line);
    Prompt p;
    if (!(row >> p.name)) continue;
    std::string word;
    while (row >> word) {
      int id;
      auto end = word.data() + word.size();
      auto result = std::from_chars(word.data(), end, id);
      if (result.ec != std::errc{} || result.ptr != end || id < 0 || id >= vocab)
        throw std::invalid_argument("Invalid token ID in " + p.name);
      p.ids.push_back(id);
    }
    if (p.ids.empty()) throw std::invalid_argument("Empty prompt " + p.name);
    prompts.push_back(std::move(p));
  }
  if (input.bad() || prompts.empty()) throw std::runtime_error("No readable prompts in " + path);
  return prompts;
}

// Longest matching suffix first, most recent occurrence on ties. The source
// stops at the end of the committed history, even for overlapping matches.
inline Tokens propose(const Tokens& history, int limit) {
  if (limit <= 0) return {};
  const int size = static_cast<int>(history.size());
  for (int n = std::min(8, size - 1); n >= 3; --n) {
    for (int p = size - n - 1; p >= std::max(0, size - 4096); --p) {
      if (std::equal(history.end() - n, history.end(), history.begin() + p)) {
        int start = p + n;
        return {history.begin() + start, history.begin() + start + std::min(limit, size - start)};
      }
    }
  }
  return {};
}

struct Stats {
  int rounds = 0, proposed = 0, accepted = 0, rejected_rounds = 0;
  bool eos = false;

  // Only commit verified tokens. A mismatch delivers the model's correction
  // and a full match delivers the extra prediction. Stop before either EOS.
  void commit(Tokens& history, const Tokens& draft, std::span<const int> predictions) {
    if (predictions.size() != draft.size() + 1)
      throw std::invalid_argument("Expected one prediction per draft token plus one");
    ++rounds;
    proposed += static_cast<int>(draft.size());
    for (size_t j = 0; j < predictions.size(); ++j) {
      int id = predictions[j];
      if (id == 1 || id == 130073) {
        eos = true;
        break;
      }
      history.push_back(id);
      if (j == draft.size()) break;
      if (id != draft[j]) {
        ++rejected_rounds;
        break;
      }
      ++accepted;
    }
  }
};

}  // namespace mrl::lookup
