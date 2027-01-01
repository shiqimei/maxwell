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

  // Average a list of LoRA gradient tensors across all nodes in-place!
  void all_reduce_mean(std::vector<mx::array>& grads) const {
    if (world_size <= 1) return;
    float inv_n = 1.0f / static_cast<float>(world_size);
    for (auto& g : grads) {
      g = mx::distributed::all_sum(g, group) * inv_n;
    }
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
