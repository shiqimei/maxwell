#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "distributed.hpp"
#include "engine.hpp"

int main(int argc, char** argv) {
  mlx::core::set_default_device(mlx::core::Device::gpu);

  std::string model_path = "/Users/shiqi/models/MiniCPM5-2B/model-00000-of-00001.safetensors";
  bool use_q4 = true;
  int q4_group = 64;
  int batch = 128;
  std::string backend = "any";
  bool run_orpo = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--bf16") use_q4 = false;
    else if (a == "--q4") use_q4 = true;
    else if (a == "--g128") q4_group = 128;
    else if (a == "--batch" && i + 1 < argc) batch = std::stoi(argv[++i]);
    else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--no-orpo") run_orpo = false;
  }

  auto cluster = mrl::ClusterContext::init(backend);
  // Heterogeneous batch scaling: Rank 0 (Jarvis M4 Pro 20-core) runs full `batch`,
  // Rank 1 (Mac Mini M4 10-core) runs `batch / 2` so both finish in lockstep!
  int local_b = (cluster.world_size > 1 && cluster.rank == 1) ? std::max(1, batch / 2) : batch;

  mrl::MiniCPM5Engine eng(model_path, use_q4, cluster.rank, q4_group);

  auto m1 = eng.bench_decode(1, 256, 64);
  auto mb = eng.bench_decode(local_b, 256, 64);

  double agg_tok_s = cluster.all_sum_scalar(mb.tok_s);
  std::cout << "[Rank " << cluster.rank << "/" << cluster.world_size << "] "
            << (use_q4 ? "Q4" : "BF16") << " B=1: " << std::fixed << std::setprecision(1) << m1.tok_s
            << " tok/s (" << m1.eff_bw_gbs << " GB/s) | B=" << local_b << ": " << mb.tok_s << " tok/s\n"
            << std::flush;

  if (cluster.rank == 0) {
    std::cout << "==> CLUSTER AGGREGATE DECODE (" << cluster.world_size << " nodes): "
              << std::fixed << std::setprecision(1) << agg_tok_s << " tok/s\n"
              << std::flush;
  }

  // GPU-Side Speculative Decoding (K=4 draft + 5-token parallel verify + spec_verify_metal kernel!)
  eng.bench_speculative_decode(cluster.rank, /*K=*/4, /*rounds=*/16);

  // Hot Q4 LoRA Merge & Re-Quantize latency (0 inference overhead after RL step!)
  if (use_q4) {
    double repack_ms = eng.bench_q4_repack();
    std::cout << "[Rank " << cluster.rank << "] Hot Q4 LoRA Merge & Re-Quantize (42L W_o): "
              << std::fixed << std::setprecision(1) << repack_ms << " ms\n"
              << std::flush;
  }

  if (run_orpo) {
    double train_tok_s = eng.bench_distributed_orpo(cluster, /*seq_len=*/512, /*n_steps=*/4);
    if (cluster.rank == 0) {
      std::cout << "==> CLUSTER 2:1 HETEROGENEOUS ORPO TRAINING (" << cluster.world_size << " nodes, all_sum): "
                << std::fixed << std::setprecision(1) << train_tok_s << " train tok/s\n"
                << std::flush;
    }
  }
  return 0;
}
