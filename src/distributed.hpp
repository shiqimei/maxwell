#pragma once
// Native Multi-Node Apple Silicon Distributed Backend (Ring over LAN / JACCL over Thunderbolt RDMA)
// Wraps mlx::core::distributed::{init, all_sum, all_gather} with zero MPI/Python dependencies.

#include <iostream>
#include <string>
#include <vector>
#include "mlx/mlx.h"

namespace mrl {
namespace mx = mlx::core;

struct ClusterContext {
  mx::distributed::Group group;
  int rank = 0;
  int world_size = 1;
  std::string backend = "singleton";

  static ClusterContext init(const std::string& preferred_backend = "any") {
    auto g = mx::distributed::init(/*strict=*/false, preferred_backend);
    ClusterContext ctx{g, g.rank(), g.size(), preferred_backend};
    if (ctx.world_size > 1) {
      std::cout << "[Cluster] Initialized rank " << ctx.rank << "/" << ctx.world_size
                << " via MLX distributed backend (" << preferred_backend << ")\n"
                << std::flush;
    }
    return ctx;
  }

  // Coalesced single-shot AllReduce: packs all LoRA gradients into ONE contiguous 1D buffer
  // so 84 LoRA tensors traverse the LAN ring in 1 round-trip instead of 84!
  void all_reduce_coalesced(std::vector<mx::array>& grads, float scale,
                            bool start_early = false) const {
    if (world_size <= 1 || grads.empty()) return;
    std::vector<mx::array> flat;
    std::vector<mx::Shape> shapes;
    mx::Shape split_pts;
    flat.reserve(grads.size());
    shapes.reserve(grads.size());
    int acc = 0;
    for (size_t i = 0; i < grads.size(); ++i) {
      shapes.push_back(grads[i].shape());
      flat.push_back(mx::reshape(grads[i], {-1}));
      acc += static_cast<int>(grads[i].size());
      if (i + 1 < grads.size()) split_pts.push_back(acc);
    }
    mx::array packed = mx::concatenate(flat, 0);
    auto total = mx::distributed::all_sum(packed, group);
    // Start just the collective. Scaling and the optimizer stay on the GPU
    // and consume its result after any independent prefix computation.
    if (start_early) mx::async_eval(total);
    mx::array reduced = total * scale;
    auto parts = mx::split(reduced, split_pts, 0);
    for (size_t i = 0; i < grads.size(); ++i) {
      grads[i] = mx::reshape(parts[i], shapes[i]);
    }
  }

  // Average a list of LoRA gradient tensors across all nodes in-place!
  void all_reduce_mean(std::vector<mx::array>& grads) const {
    if (world_size <= 1) return;
    all_reduce_coalesced(grads, 1.0f / static_cast<float>(world_size));
  }

  // Sum a scalar metric (e.g., aggregate tok/s across Jarvis + Mac Mini)
  double all_sum_scalar(double local_val) const {
    if (world_size <= 1) return local_val;
    mx::array a = mx::array(static_cast<float>(local_val));
    mx::array s = mx::distributed::all_sum(a, group);
    mx::eval(s);
    return static_cast<double>(s.item<float>());
  }
};

}  // namespace mrl
