// Verify complete update sequences, including the final reduction and update.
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
                    std::uint64_t seed, bool reverse, int steps, int length, bool compact = false) {
  OrpoOptions opts{PromptMode::shared, true, seed, 2, true, true};
  auto run = [&](bool candidate) {
    opts.overlap_reduce = compact || candidate;
    opts.compact_tail = compact && candidate;
    std::vector<OrpoStep> audit;
    double speed = engine.bench_distributed_orpo(cluster, length, steps, 16, opts, &audit);
    std::cout << "rank " << cluster.rank << " seed " << seed << " steps " << steps
              << (opts.compact_tail ? " compact " : opts.overlap_reduce ? " overlap " : " serial ")
              << std::fixed << std::setprecision(3)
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

static bool check_attention(const ClusterContext& cluster) {
  using E = MiniCPM5Engine;
  mx::random::seed(111 + cluster.rank);
  bool ok = true;
  for (OrpoPairs layout : {OrpoPairs{2, 63, 17, true}, OrpoPairs{1, 511, 256, true}}) {
    const int rows = 2 * layout.length - layout.prompt;
    auto x = mx::random::normal({layout.pairs, rows, E::Q_DIM + 2 * E::KV_DIM}, mx::bfloat16);
    auto dy = mx::random::normal({layout.pairs, rows, E::Q_DIM}, mx::bfloat16);
    auto run = [&](bool split) {
      auto fn = [&](const mx::array& t) { return E::orpo_attention(t, layout, true, split); };
      return mx::vjp(fn, x, dy);
    };
    auto [a, da] = run(false);
    auto [b, db] = run(true);
    ok &= identical({a, da}, {b, db});
  }
  std::cout << "rank " << cluster.rank << " packed attention and VJP "
            << (ok ? "PASS" : "FAIL") << std::endl;
  return cluster.all_sum_scalar(ok) == cluster.world_size;
}

int main(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "--model")
    throw std::invalid_argument("expected --model CHECKPOINT [--backend ring] [--compact-tail]");
  bool compact = false;
  std::string backend = "ring";
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (arg == "--compact-tail") compact = true;
    else throw std::invalid_argument("unexpected argument " + arg);
  }
  mx::set_default_device(mx::Device::gpu);
  auto cluster = ClusterContext::init(backend);
  if (!compact && cluster.world_size < 2)
    throw std::runtime_error("Run the overlap test on at least two ranks");
  MiniCPM5Engine engine(argv[2], true, cluster.rank, 128, 4);
  engine.cache_batch_weights(true, true);
  if (cluster.all_sum_scalar(engine.verify_custom_kernels()) != cluster.world_size) return 1;
  if (compact && !check_attention(cluster)) return 1;
  if (!compare(engine, cluster, 20270170, false, 4, 512, compact)) return 1;
  if (!compare(engine, cluster, 7319, true, 4, 512, compact)) return 1;
  return compare(engine, cluster, 616, false, 1, compact ? 512 : 128, compact) ? 0 : 1;
}
