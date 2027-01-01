#include <cassert>
#include "decode_batches.hpp"

int main() {
  auto points = mrl::decode_sweep("1,129,256/192,256/192,129,1");
  assert(points.size() == 6);
  assert(points[0].local(0) == 1 && points[0].local(1) == 1);
  assert(points[1].local(0) == 129 && points[1].local(1) == 64);
  assert(points[2].local(0) == 256 && points[2].local(1) == 192);
  assert(points[3].local(1) == 192 && points[3].local(2) == 256);
  assert(points[4].local(0) == 129 && points[5].local(0) == 1);
  assert(points[2].supports_tiles({256, 64}, 2, 64));
  assert(points[2].supports_tiles({128, 128}, 1, 64));
  assert(!points[2].supports_tiles({128, 128}, 2, 64));
  assert(!points[2].supports_tiles({32, 64}, 2, 64));
  assert(points[0].supports_tiles({256, 64}, 2, 64));
  assert(points[1].supports_tiles({0, 0}, 2, 64));
  for (auto bad : {"", "0", "-2", "1/", "/1", "2/0", "1/2/3", ",2", "1,", "1,,2",
                   "1.1", "3x", "2147483648", "2/2147483648"}) {
    try {
      mrl::decode_sweep(bad);
      return 1;
    } catch (const std::invalid_argument&) {}
  }
}
