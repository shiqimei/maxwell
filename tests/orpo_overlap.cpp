// Verify the entire update sequence on two or more ranks, including the drain.
#include <stdexcept>
#include "engine.hpp"

using namespace mrl;

static bool identical(const std::vector<mx::array>& a, const std::vector<mx::array>& b) {
  if (a.empty() || a.size() != b.size()) return false;
  auto same = mx::array(true);
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].shape() != b[i].shape() || a[i].dtype() != b[i].dtype()) return false;
    same = mx::logical_and(same, mx::array_equal(a[i], b[i]));
    same = mx::logical_and(same, mx::all(mx::isfinite(a[i])));
  }
  return same.item<bool>();
}

static bool compare(const MiniCPM5Engine& engine, const ClusterContext& cluster,
                    std::uint64_t seed, bool reverse, int steps, int length) {
  OrpoOptions opts{PromptMode::shared, true, seed, 2, true, true};
  auto run = [&](bool overlap) {
    opts.overlap_reduce = overlap;
    std::vector<OrpoStep> audit;
    double speed = engine.bench_distributed_orpo(cluster, length, steps, 16, opts, &audit);
    std::cout << "rank " << cluster.rank << " seed " << seed << " steps " << steps
              << (overlap ? " overlap " : " serial ") << std::fixed << std::setprecision(3)
              << speed << " input tok/s\n" << std::flush;
    return audit;
  };
  auto first = run(reverse);
  auto second = run(!reverse);
  bool same = first.size() == steps && second.size() == steps;
  for (int i = 0; i < steps && same; ++i) {
    const auto& a = first[i];
    const auto& b = second[i];
    same = identical({a.loss}, {b.loss}) && identical(a.gradients, b.gradients) &&
           identical(a.parameters, b.parameters);
    if (!same) std::cerr << "rank " << cluster.rank << " update mismatch at step " << i << "\n";
  }
  bool pass = cluster.all_sum_scalar(same) == cluster.world_size;
  if (cluster.rank == 0)
    std::cout << "Loss, gradients and updated adapters across " << steps << " steps "
              << (pass ? "PASS" : "FAIL") << std::endl;
  return pass;
}

int main(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "--model")
    throw std::invalid_argument("expected --model CHECKPOINT [--backend ring]");
  mx::set_default_device(mx::Device::gpu);
  auto cluster = ClusterContext::init(argc > 4 ? argv[4] : "ring");
  if (cluster.world_size < 2) throw std::runtime_error("Run the overlap test on at least two ranks");
  MiniCPM5Engine engine(argv[2], true, cluster.rank, 128, 4);
  engine.cache_batch_weights(true, true);
  if (cluster.all_sum_scalar(engine.verify_custom_kernels()) != cluster.world_size) return 1;
  if (!compare(engine, cluster, 20270170, false, 4, 512)) return 1;
  if (!compare(engine, cluster, 7319, true, 4, 512)) return 1;
  return compare(engine, cluster, 616, false, 1, 128) ? 0 : 1;
}
