#include <algorithm>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "batcher.hpp"
#include "decode_batches.hpp"
#include "distributed.hpp"
#include "engine.hpp"
#include "lookup.hpp"

int main(int argc, char** argv) {
  mlx::core::set_default_device(mlx::core::Device::gpu);

  std::string model_path = "/Users/shiqi/models/MiniCPM5-2B/model-00000-of-00001.safetensors";
  bool use_q4 = true;
  int q_bits = 4;
  int q4_group = 64;
  mrl::DecodeBatch batch{128, 64};
  mrl::DecodeBatch projection_batch{0, 0};
  std::vector<mrl::DecodeBatch> sweep;
  int lora_start = 16;
  int orpo_steps = 4;
  mrl::OrpoOptions orpo;
  std::string backend = "any";
  std::string lookup_path;
  bool run_orpo = true;
  bool test_kernels = false;
  bool cache_gate_up = false;
  bool cache_decode_all = false;
  bool cache_head = false;
  bool cache_train = false;
  bool cache_train_all = false;
  bool gqa_fold = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--lookup-bench") {
      if (++i >= argc || !*argv[i]) {
        std::cerr << "Expected a prompt file after --lookup-bench\n";
        return 2;
      }
      lookup_path = argv[i];
    }
    else if (a == "--bf16") use_q4 = false;
    else if (a == "--q4") { use_q4 = true; q_bits = 4; }
    else if (a == "--q3") { use_q4 = true; q_bits = 3; }
    else if (a == "--g128") q4_group = 128;
    else if (a == "--batch" || a == "--projection-batch" || a == "--decode-sweep") {
      try {
        const char* spec = i + 1 < argc ? argv[++i] : "";
        if (a == "--batch") batch = mrl::DecodeBatch::parse(spec);
        else if (a == "--projection-batch") projection_batch = mrl::DecodeBatch::parse(spec);
        else sweep = mrl::decode_sweep(spec);
      } catch (const std::invalid_argument& e) {
        std::cerr << a << " " << e.what() << "\n";
        return 2;
      }
    }
    else if (a == "--lora-start" && i + 1 < argc) lora_start = std::stoi(argv[++i]);
    else if (a == "--orpo-steps" || a == "--rank0-pairs") {
      std::string value = i + 1 < argc ? argv[++i] : "";
      const auto end = value.data() + value.size();
      int& target = a == "--orpo-steps" ? orpo_steps : orpo.rank0_pairs;
      auto result = std::from_chars(value.data(), end, target);
      if (result.ec != std::errc{} || result.ptr != end || target <= 0) {
        std::cerr << "Expected a positive integer after " << a << "\n";
        return 2;
      }
    }
    else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--no-orpo") run_orpo = false;
    else if (a == "--paired-prompts") orpo.prompts = mrl::PromptMode::paired;
    else if (a == "--share-prompts") orpo.prompts = mrl::PromptMode::shared;
    else if (a == "--share-attention" || a == "--compact-tail") {
      orpo.prompts = mrl::PromptMode::shared;
      orpo.share_attention = true;
      if (a == "--compact-tail") orpo.compact_tail = true;
    }
    else if (a == "--overlap-reduce") orpo.overlap_reduce = true;
    else if (a == "--bf16-blocks") orpo.bf16_blocks = true;
    else if (a == "--bf16-head") orpo.bf16_head = true;
    else if (a == "--rloo") orpo.use_rloo = true;
    else if (a == "--cache-train") cache_train = true;
    else if (a == "--cache-train-all") cache_train_all = true;
    else if (a == "--cache-gate-up") cache_gate_up = true;
    else if (a == "--cache-decode-all") cache_decode_all = true;
    else if (a == "--cache-head") cache_head = true;
    else if (a == "--test-kernels") test_kernels = true;
    else if (a == "--no-gqa-fold") gqa_fold = false;
  }

  if (orpo.share_attention && orpo.prompts != mrl::PromptMode::shared) {
    std::cerr << "Shared attention requires shared prompts\n";
    return 2;
  }
  if (!sweep.empty() && !lookup_path.empty()) {
    std::cerr << "Choose one of --lookup-bench and --decode-sweep\n";
    return 2;
  }
  if (orpo_steps < 1 || lora_start < 0 || lora_start >= mrl::MiniCPM5Engine::N_LAYERS) {
    std::cerr << "Expected positive --batch and --orpo-steps and --lora-start in [0, 41]\n";
    return 2;
  }
  auto cluster = mrl::ClusterContext::init(backend);
  int local_b = batch.local(cluster.rank);
  // Validate both ranks before either enters a collective.
  auto compatible = [&](mrl::DecodeBatch point) {
    return point.supports_tiles(projection_batch, cluster.world_size, mrl::LinearWeight::DENSE_MIN_ROWS);
  };
  if (sweep.empty() ? !compatible(batch) : !std::all_of(sweep.begin(), sweep.end(), compatible)) {
    std::cerr << "A split projection needs equally sized batches of at least 64 rows on each rank\n";
    return 2;
  }

  mrl::MiniCPM5Engine eng(model_path, use_q4, cluster.rank, q4_group, q_bits);
  eng.gqa_fold = gqa_fold;
  eng.projection_batch = projection_batch.local(cluster.rank);

  if (cache_decode_all) eng.cache_batch_weights(/*full=*/true, /*include_head=*/cache_head);
  else if (cache_gate_up) eng.cache_gate_up();
  bool use_head = sweep.empty() && local_b >= mrl::LinearWeight::DENSE_MIN_ROWS;
  for (const auto& point : sweep)
    use_head |= point.local(cluster.rank) >= mrl::LinearWeight::DENSE_MIN_ROWS;
  if (cache_head && use_head) eng.cache_decode_head();
  if (test_kernels) {
    bool pass = eng.verify_custom_kernels();
    if (cluster.all_sum_scalar(pass ? 1 : 0) != cluster.world_size) return 1;
  }

  if (!lookup_path.empty()) {
    bool pass = false;
    try {
      pass = mrl::lookup::benchmark(eng, lookup_path, cluster.rank);
    } catch (const std::exception& e) {
      std::cerr << "[Rank " << cluster.rank << "] " << e.what() << "\n";
    }
    return cluster.all_sum_scalar(pass ? 1 : 0) == cluster.world_size ? 0 : 1;
  }

  if (!sweep.empty()) {
    // Keep the model and weight cache resident. Drop unused allocations
    // from earlier KV shapes before measuring each point independently.
    for (size_t i = 0; i < sweep.size(); ++i) {
      mlx::core::clear_cache();
      mlx::core::reset_peak_memory();
      cluster.all_sum_scalar(1);
      auto m = eng.bench_decode(sweep[i].local(cluster.rank), 256, 64);
      double peak = mlx::core::get_peak_memory() / 1048576.0;
      double total = cluster.all_sum_scalar(m.tok_s);
      std::cout << "[Sweep " << i + 1 << " rank " << cluster.rank << "] B=" << m.batch
                << std::fixed << std::setprecision(2) << " " << m.tok_s << " tok/s, "
                << m.ms_per_step << " ms/step, " << peak << " MiB peak active, "
                << total << " aggregate tok/s, " << m.flops_per_token * total / 1e12
                << " effective TFLOPS\n" << std::flush;
    }
    return 0;
  }

  auto m1 = eng.bench_decode(1, 256, 64);
  mlx::core::reset_peak_memory();
  auto mb = eng.bench_decode(local_b, 256, 64);
  double decode_peak = mlx::core::get_peak_memory() / 1048576.0;

  double agg_tok_s = cluster.all_sum_scalar(mb.tok_s);
  std::cout << "[Rank " << cluster.rank << "/" << cluster.world_size << "] "
            << (use_q4 ? ("Q" + std::to_string(q_bits)) : "BF16") << " B=1: " << std::fixed << std::setprecision(1) << m1.tok_s
            << " tok/s (" << m1.eff_bw_gbs << " GB/s est. weight reads, "
            << std::setprecision(2) << m1.flops_per_token * m1.tok_s / 1e12
            << " effective TFLOPS) | B=" << std::setprecision(1) << local_b << ": " << mb.tok_s
            << " tok/s (" << mb.ms_per_step << " ms/step, " << decode_peak << " MiB peak active)\n"
            << std::flush;

  if (cluster.rank == 0) {
    std::cout << "==> CLUSTER AGGREGATE DECODE (" << cluster.world_size << " nodes): "
              << std::fixed << std::setprecision(1) << agg_tok_s << " tok/s ("
              << std::setprecision(2) << mb.flops_per_token * agg_tok_s / 1e12 << " effective TFLOPS)\n"
              << std::flush;
  }

  // GPU-Side Speculative Decoding: K=7 (L=8 exact GEMV sweet spot!)
  eng.bench_speculative_decode(cluster.rank, /*K=*/7, /*rounds=*/16);

  if (use_q4) {
    double repack_ms = eng.bench_q4_repack();
    std::cout << "[Rank " << cluster.rank << "] Hot Q" << q_bits << " LoRA Merge & Re-Quantize (42L W_o): "
              << std::fixed << std::setprecision(1) << repack_ms << " ms\n"
              << std::flush;
  }

  if (run_orpo) {
    if (!orpo.bf16_head && (cache_train_all || !cache_train || cluster.rank != 0)) eng.lm_head.dense_batch.reset();
    if (cache_train_all) {
      if (orpo.bf16_head) {
        eng.cache_batch_weights(/*full=*/true, /*include_head=*/true);
      } else {
        eng.cache_all_for_training();
      }
    }
    else if (cache_train) eng.cache_batch_weights(/*full=*/cluster.rank == 0);
    mlx::core::reset_peak_memory();
    constexpr int seq_len = 512;
    constexpr int prompt_len = seq_len / 2;
    const auto prompts = orpo.prompts;
    if ((orpo.bf16_blocks || orpo.bf16_head) && cluster.rank == 0)
      std::cout << "ORPO mixed precision, " << (orpo.bf16_blocks ? "BF16" : "standard")
                << " blocks, FP32 adapters, " << (orpo.bf16_head ? "BF16" : "FP32")
                << " vocabulary projection\n" << std::flush;
    if (orpo.overlap_reduce && cluster.rank == 0)
      std::cout << "ORPO gradient reduction overlaps "
                << (cluster.world_size > 1 && lora_start > 0 ? orpo_steps - 1 : 0)
                << " frozen prefix passes\n" << std::flush;
    double train_tok_s = eng.bench_distributed_orpo(cluster, seq_len, orpo_steps, lora_start, orpo);
    double flops = eng.work().orpo_flops(seq_len, seq_len - 1 - prompt_len, lora_start,
                                         eng.LORA_RANK, prompts == mrl::PromptMode::shared ? prompt_len : 0,
                                         orpo.share_attention, orpo.compact_tail);
    std::cout << "[Rank " << cluster.rank << "] ORPO peak active memory: " << std::fixed
              << std::setprecision(1) << mlx::core::get_peak_memory() / 1048576.0 << " MiB\n" << std::flush;
    if (cluster.rank == 0) {
      if (prompts != mrl::PromptMode::independent) {
        double pairs_s = train_tok_s / (2 * seq_len);
        std::cout << "ORPO paired prompts (sharing "
                  << (orpo.share_attention ? "including attention" : prompts == mrl::PromptMode::shared ? "on" : "off") << "): "
                  << std::setprecision(3) << pairs_s << " pairs/s, "
                  << std::setprecision(1) << pairs_s * (2 * seq_len - prompt_len)
                  << " input tok/s counting each prompt once\n";
      }
      std::cout << "==> CLUSTER HETEROGENEOUS ORPO TRAINING (" << cluster.world_size
                << " nodes, L" << lora_start << "..41, all_sum): "
                << std::fixed << std::setprecision(1) << train_tok_s << " train tok/s ("
                << std::setprecision(2) << flops * train_tok_s / 1e12 << " effective TFLOPS, "
                << orpo_steps << " timed steps, "
                << (cluster.world_size > 1 ? orpo.rank0_pairs + cluster.world_size - 1 : 1)
                << " pairs/step)\n"
                << std::flush;
    }
  }
  return 0;
}
