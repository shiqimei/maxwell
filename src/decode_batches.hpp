#pragma once

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace mrl {

// A single number keeps the original 2:1 split. An explicit second number
// lets the smaller GPU run at its own throughput or memory limit.
struct DecodeBatch {
  int primary, secondary;

  int local(int rank) const { return rank == 1 ? secondary : primary; }

  bool supports_tiles(DecodeBatch tiles, int ranks, int min_rows) const {
    for (int rank = 0; rank < std::min(2, ranks); ++rank) {
      const int b = local(rank), tile = tiles.local(rank);
      if (tile && b > tile && (tile < min_rows || b % tile != 0)) return false;
    }
    return true;
  }

  static DecodeBatch parse(std::string_view spec) {
    auto positive = [](std::string_view s) {
      if (s.empty()) throw std::invalid_argument("Missing decode batch size");
      int n = 0;
      const char* end = s.data() + s.size();
      auto result = std::from_chars(s.data(), end, n);
      if (result.ec != std::errc{} || result.ptr != end || n <= 0)
        throw std::invalid_argument("Expected a positive decode batch size");
      return n;
    };
    const auto slash = spec.find('/');
    const int primary = positive(spec.substr(0, slash));
    const int secondary = slash == spec.npos ? std::max(1, primary / 2)
                                              : positive(spec.substr(slash + 1));
    return {primary, secondary};
  }
};

inline std::vector<DecodeBatch> decode_sweep(std::string_view spec) {
  std::vector<DecodeBatch> points;
  while (true) {
    auto comma = spec.find(',');
    points.push_back(DecodeBatch::parse(spec.substr(0, comma)));
    if (comma == spec.npos) return points;
    spec.remove_prefix(comma + 1);
  }
}

}  // namespace mrl
