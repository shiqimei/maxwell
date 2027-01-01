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

static bool compare(MiniCPM5Engine& engine, const ClusterContext& cluster,
                    bool mixed, std::uint64_t seed, bool reverse, bool cache = false,
                    bool attention = false) {
  constexpr int steps = 4;
  auto run = [&](OrpoOptions options) {
    std::vector<OrpoStep> saved;
    mx::reset_peak_memory();
    double speed = engine.bench_distributed_orpo(cluster, 512, steps, 16, options, &saved);
    std::cout << std::fixed << std::setprecision(3) << "rank " << cluster.rank << " seed " << seed
              << (options.prompts == PromptMode::shared ? " shared" : " paired")
              << (options.bf16_blocks ? " BF16 blocks " : " standard ")
              << (cache ? (engine.train_head_fp32 ? "full cache " : "packed head ") : "")
              << (attention ? (options.share_attention ? "shared attention " : "full attention ") : "")
              << speed << " input tok/s, peak " << mx::get_peak_memory()/1048576.0 << " MiB\n" << std::flush;
    return saved;
  };
  OrpoOptions reference{mixed ? PromptMode::shared : PromptMode::paired, false, seed};
  OrpoOptions candidate{PromptMode::shared, mixed, seed};
  if (cache) reference = candidate = OrpoOptions{PromptMode::shared, true, seed, 2};
  if (attention) {
    reference = OrpoOptions{PromptMode::shared, true, seed, 2, true};
    candidate = reference;
    candidate.share_attention = true;
  }
  auto ref = run(reverse ? candidate : reference);
  if (cache) engine.cache_all_for_training();
  auto trial = run(reverse ? reference : candidate);
  if (reverse) std::swap(ref, trial);
  bool ok = ref.size() == steps && trial.size() == steps;
  for (int i = 0; i < steps && ok; ++i) {
    auto a = flatten(ref[i]), b = flatten(trial[i]);
    auto norm = [](const mx::array& x) { return mx::sqrt(mx::sum(mx::square(x))); };
    auto rel = norm(a - b) / norm(a);
    auto cosine = mx::sum(a * b) / (norm(a) * norm(b));
    auto loss_error = mx::abs(ref[i].loss - trial[i].loss);
    // Sharing only changes the order of reductions. BF16 block products
    // also round activations and their cotangents.
    ok = (mx::isfinite(rel) && mx::isfinite(loss_error) && mx::isfinite(cosine) &&
          (rel < (mixed ? 0.01f : 2e-5f)) && (loss_error < (mixed ? 0.02f : 5e-5f)) &&
          (cosine > 0.99995f)).item<bool>();
    if (cache || attention) ok &= (mx::array_equal(a, b) && mx::array_equal(ref[i].loss, trial[i].loss)).item<bool>();
    if (mixed || cache) {
      for (const auto& grad : trial[i].gradients) ok &= grad.dtype() == mx::float32;
      ok &= trial[i].loss.dtype() == mx::float32;
    }
    std::cout << std::scientific << std::setprecision(8) << "rank " << cluster.rank
              << " step " << i << " gradient rel L2 " << rel.item<float>()
              << " cosine " << cosine.item<float>() << " loss abs " << loss_error.item<float>() << std::endl;
  }
  return cluster.all_sum_scalar(ok) == cluster.world_size;
}

int main(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "--model")
    throw std::invalid_argument("expected --model CHECKPOINT [--backend ring] [--bf16-blocks | --cache-train-all | --share-attention]");
  std::string backend = "any";
  bool mixed = false;
  bool cache = false;
  bool attention = false;
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--backend" && i+1 < argc) backend = argv[++i];
    else if (arg == "--bf16-blocks") mixed = true;
    else if (arg == "--cache-train-all") cache = true;
    else if (arg == "--share-attention") attention = true;
    else throw std::invalid_argument("unexpected argument " + arg);
  }
  mx::set_default_device(mx::Device::gpu);
  check_layout();
  auto cluster = ClusterContext::init(backend);
  MiniCPM5Engine engine(argv[2], true, cluster.rank, 128, 4);
  engine.cache_batch_weights(attention || cluster.rank == 0, /*include_head=*/!cache);
  if (cluster.all_sum_scalar(engine.verify_custom_kernels()) != cluster.world_size) return 1;
  if (attention) {
    // Compare the packed output directly, including both answer boundaries.
    OrpoPairs layout{2, 511, 256, true};
    auto input = mx::random::normal({2, 766, engine.Q_DIM + 2 * engine.KV_DIM}, mx::bfloat16);
    auto full = engine.orpo_attention(input, layout, false);
    auto shared = engine.orpo_attention(input, layout, true);
    if (cluster.all_sum_scalar(mx::array_equal(full, shared).item<bool>()) != cluster.world_size) {
      std::cerr << "Shared attention output mismatch\n";
      return 1;
    }
    if (!compare(engine, cluster, false, 20270170, false, false, true)) return 1;
    if (!compare(engine, cluster, false, 7319, true, false, true)) return 1;
    return 0;
  }
  if (cache) return compare(engine, cluster, false, 20270170, false, true) ? 0 : 1;
  if (!compare(engine, cluster, mixed, 20270170, false)) return 1;
  if (mixed && !compare(engine, cluster, true, 7319, true)) return 1;
  if (mixed && !compare(engine, cluster, true, 616, false)) return 1;
}
