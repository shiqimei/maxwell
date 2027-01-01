// Full-cache forward and input-gradient parity on a high-memory rank.
#include <algorithm>
#include <stdexcept>
#include "engine.hpp"

namespace mx = mlx::core;
using mrl::LinearWeight;

static float relative_l2(const mx::array& ref, const mx::array& out) {
  auto a = mx::astype(ref, mx::float32);
  auto b = mx::astype(out, mx::float32);
  auto error = mx::sqrt(mx::sum(mx::square(a - b)) / mx::sum(mx::square(a)));
  if (!mx::isfinite(error).item<bool>()) throw std::runtime_error("nonfinite projection");
  return error.item<float>();
}

int main(int argc, char** argv) {
  if (argc != 4) throw std::invalid_argument("expected CHECKPOINT GROUP_SIZE BITS");
  mx::set_default_device(mx::Device::gpu);
  mx::random::seed(42);
  mrl::MiniCPM5Engine model(argv[1], true, 0, std::stoi(argv[2]), std::stoi(argv[3]));
  model.cache_gate_up();
  model.cache_batch_weights(true);
  float fwd = 0, bwd = 0;
  auto check = [&](const LinearWeight& cached, int rows) {
    if (!cached.dense_batch) throw std::runtime_error("missing training cache");
    auto ref = cached;
    ref.dense_batch.reset();
    auto x = mx::random::normal({rows, cached.dense_batch->shape(1)}, mx::bfloat16);
    auto dy = mx::random::normal({rows, cached.w.shape(0)}, mx::bfloat16);
    auto run = [&](const LinearWeight& w) {
      return mx::vjp([&](const mx::array& input) { return w.forward(input); }, x, dy);
    };
    auto [y, dx] = run(ref);
    auto [y_cache, dx_cache] = run(cached);
    fwd = std::max(fwd, relative_l2(y, y_cache));
    bwd = std::max(bwd, relative_l2(dx, dx_cache));
  };
  for (int i : {0, 16, 41}) {
    const auto& l = model.layers[i];
    int rows = (i == 0 ? 2 : 6) * 511;
    check(l.w_qkv, rows);
    check(l.w_o, rows);
    check(l.w_gate_up, rows);
    check(l.w_down, rows);
  }
  check(model.lm_head, 2 * 255);
  std::cout << std::scientific << std::setprecision(6) << "Worst relative L2, forward " << fwd
            << ", input gradient " << bwd << std::endl;
  if (fwd > 0.005f || bwd > 0.005f) throw std::runtime_error("training cache mismatch");
}
