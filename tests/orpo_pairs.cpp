// Compare full and shared execution on exactly the same synthetic pairs.
#include <algorithm>
#include <stdexcept>
#include "engine.hpp"

namespace mx = mlx::core;
using namespace mrl;

static void check_layout() {
  const OrpoPairs layout{2, 5, 2, true};
  auto ids = mx::reshape(mx::array({1,2,3,4,5,6, 7,8,9,10,11,12,
                                   1,2,13,14,15,16, 7,8,17,18,19,20}), {4,6});
  auto packed = mx::expand_dims(layout.inputs(ids), -1);
  auto full = mx::expand_dims(mx::slice(ids, {0,0}, {4,5}), -1);
  auto answers = mx::slice(full, {0,2,0}, {4,5,1});
  if (!mx::array_equal(layout.expand_qkv(packed), full).item<bool>() ||
      !mx::array_equal(layout.compact_attention(full), packed).item<bool>() ||
      !mx::array_equal(layout.answers(packed), answers).item<bool>())
    throw std::runtime_error("pair layout changed prompt, answer or target order");
  try {
    layout.inputs(mx::reshape(mx::arange(24), {4,6}));
  } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("accepted mismatched prompts");
}

static mx::array flatten(const OrpoStep& step) {
  std::vector<mx::array> parts;
  for (const auto& grad : step.gradients)
    parts.push_back(mx::reshape(mx::astype(grad, mx::float32), {-1}));
  return mx::concatenate(parts, 0);
}

int main(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "--model")
    throw std::invalid_argument("expected --model CHECKPOINT [--backend ring]");
  mx::set_default_device(mx::Device::gpu);
  check_layout();
  auto cluster = ClusterContext::init(argc == 5 ? argv[4] : "any");
  MiniCPM5Engine engine(argv[2], true, cluster.rank, 128, 4);
  engine.cache_batch_weights(cluster.rank == 0);
  if (cluster.all_sum_scalar(engine.verify_custom_kernels()) != cluster.world_size) return 1;

  constexpr int steps = 4;
  auto run = [&](PromptMode mode) {
    std::vector<OrpoStep> saved;
    mx::reset_peak_memory();
    double speed = engine.bench_distributed_orpo(cluster, 512, steps, 16, mode, &saved);
    std::cout << "rank " << cluster.rank << (mode == PromptMode::shared ? " shared " : " paired ")
              << speed << " input tok/s, peak " << mx::get_peak_memory()/1048576.0 << " MiB\n" << std::flush;
    return saved;
  };
  auto ref = run(PromptMode::paired);
  auto shared = run(PromptMode::shared);
  bool ok = ref.size() == steps && shared.size() == steps;
  for (int i = 0; i < steps && ok; ++i) {
    auto a = flatten(ref[i]), b = flatten(shared[i]);
    auto rel = mx::sqrt(mx::sum(mx::square(a - b)) / mx::sum(mx::square(a)));
    auto loss_error = mx::abs(ref[i].loss - shared[i].loss);
    ok = (mx::isfinite(rel) && mx::isfinite(loss_error) &&
          (rel < 2e-5f) && (loss_error < 5e-5f)).item<bool>();
    std::cout << std::scientific << std::setprecision(6) << "rank " << cluster.rank
              << " step " << i << " gradient rel L2 " << rel.item<float>()
              << " loss abs " << loss_error.item<float>() << std::endl;
  }
  return cluster.all_sum_scalar(ok) == cluster.world_size ? 0 : 1;
}
