// Exercise the actual checkpoint, affine quantizer and Metal kernels.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "engine.hpp"

namespace mx = mlx::core;
using Engine = mrl::MiniCPM5Engine;

static mx::array generate(const Engine& model, int batch) {
  constexpr int steps = 8;
  std::vector<mx::array> k, v, generated;
  for (int i = 0; i < Engine::N_LAYERS; ++i) {
    mx::Shape shape{batch, Engine::N_KV, steps, Engine::HEAD_DIM};
    k.push_back(mx::zeros(shape, mx::bfloat16));
    v.push_back(mx::zeros(shape, mx::bfloat16));
  }
  auto ids = mx::arange(100, 100 + batch, mx::int32);
  for (int pos = 0; pos < steps; ++pos) {
    ids = model.decode_step(ids, k, v, pos);
    generated.push_back(ids);
  }
  auto tokens = mx::stack(generated, 0);
  mx::eval(tokens);
  return tokens;
}

int main(int argc, char** argv) {
  bool test_head = argc == 5 && std::string(argv[4]) == "--head";
  if (argc != 4 && !test_head) throw std::invalid_argument("expected CHECKPOINT GROUP_SIZE BITS [--head]");
  mx::set_default_device(mx::Device::gpu);
  mx::random::seed(42);
  Engine reference(argv[1], true, 0, std::stoi(argv[2]), std::stoi(argv[3]));
  if (test_head) reference.cache_gate_up();
  auto cached = reference;
  if (test_head) cached.cache_decode_head();
  else cached.cache_gate_up();
  const size_t linear_weights = 2249195520ULL;
  const size_t packed = linear_weights * reference.q_bits / 8
                      + linear_weights / reference.q4_group * 4;
  const size_t norms_and_row = (2 * Engine::N_LAYERS + 2) * Engine::D_MODEL * 2;
  if (cached.decode_weight_bytes(1) != packed + norms_and_row ||
      cached.decode_weight_bytes(63) != reference.decode_weight_bytes(63) ||
      cached.decode_weight_bytes(64) <= reference.decode_weight_bytes(64))
    throw std::runtime_error("incorrect decode weight traffic estimate");
  double worst = 0;
  for (const int rows : {1, 63, 64, 128, 512}) {
    auto x = mx::random::normal({rows, Engine::D_MODEL}, mx::bfloat16);
    for (int layer = 0; layer < (test_head ? 1 : Engine::N_LAYERS); ++layer) {
      auto a = (test_head ? reference.lm_head : reference.layers[layer].w_gate_up).forward(x);
      auto b = (test_head ? cached.lm_head : cached.layers[layer].w_gate_up).forward(x);
      if (test_head && !mx::array_equal(a, b).item<bool>())
        throw std::runtime_error("lm_head logits changed");
      auto ref = mx::astype(a, mx::float32);
      auto diff = ref - mx::astype(b, mx::float32);
      float error = mx::sqrt(mx::sum(mx::square(diff)) / mx::sum(mx::square(ref))).item<float>();
      if (!(error >= 0 && error <= (rows < 64 ? 0.f : 0.005f)))
        throw std::runtime_error("gate/up projection mismatch at layer " + std::to_string(layer));
      worst = std::max(worst, double(error));
    }
  }
  std::cout << "Worst relative L2: " << std::scientific << std::setprecision(6) << worst << std::endl;
  for (int batch : {1, 64, 128}) {
    auto a = generate(reference, batch);
    auto b = generate(cached, batch);
    int matches = mx::sum(mx::astype(mx::equal(a, b), mx::int32)).item<int>();
    std::cout << "B=" << batch << " greedy token agreement " << matches << "/" << a.size() << std::endl;
    if (matches != a.size()) throw std::runtime_error("greedy output changed");
  }
}
