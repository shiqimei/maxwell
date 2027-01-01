// Compare one wide batch with the same requests in smaller batches. Use
// different tokens in every slot and check all written K/V rows in all layers.
#include "decode_batches.hpp"
#include "engine.hpp"

using namespace mrl;
using Arrays = std::vector<mx::array>;

static Arrays trace(const MiniCPM5Engine& engine, const mx::array& tokens) {
  constexpr int start = 256;
  const int steps = tokens.shape(0), batch = tokens.shape(1);
  Arrays k, v, outputs;
  for (int i = 0; i < engine.N_LAYERS; ++i) {
    mx::Shape shape{batch, engine.N_KV, start + steps, engine.HEAD_DIM};
    k.push_back(mx::zeros(shape, mx::bfloat16));
    v.push_back(mx::zeros(shape, mx::bfloat16));
  }
  mx::eval(k);
  mx::eval(v);
  for (int i = 0; i < steps; ++i) {
    auto input = mx::reshape(mx::slice(tokens, {i, 0}, {i + 1, batch}), {batch});
    outputs.push_back(engine.decode_step(input, k, v, start + i));
    mx::eval(outputs.back());
  }
  for (auto* cache : {&k, &v}) {
    for (const auto& layer : *cache)
      outputs.push_back(mx::contiguous(mx::slice(layer, {0, 0, start, 0}, layer.shape())));
  }
  mx::eval(outputs);
  return outputs;
}

int main(int argc, char** argv) {
  if ((argc != 7 && argc != 8) || std::string(argv[1]) != "--model" || std::string(argv[3]) != "--backend")
    throw std::invalid_argument("expected --model CHECKPOINT --backend ring SMALL LARGE [TILE]");
  mx::set_default_device(mx::Device::gpu);
  auto cluster = ClusterContext::init(argv[4]);
  int small = DecodeBatch::parse(argv[5]).local(cluster.rank);
  int large = DecodeBatch::parse(argv[6]).local(cluster.rank);
  auto tile = argc == 8 ? DecodeBatch::parse(argv[7]) : DecodeBatch{0, 0};
  if (!DecodeBatch::parse(argv[6]).supports_tiles(tile, cluster.world_size, LinearWeight::DENSE_MIN_ROWS))
    throw std::invalid_argument("Invalid projection tile for LARGE");
  if (cluster.all_sum_scalar(large % small != 0 || large <= small) != 0)
    throw std::invalid_argument("LARGE must be a larger multiple of SMALL on each rank");

  MiniCPM5Engine engine(argv[2], true, cluster.rank, 128, 4);
  engine.cache_batch_weights(true, true);
  if (cluster.all_sum_scalar(engine.verify_custom_kernels()) != cluster.world_size) return 1;
  constexpr int steps = 16;
  mx::random::seed(20270170 + cluster.rank);
  auto tokens = mx::random::randint(10, 20000, {steps, large}, mx::int32);
  engine.projection_batch = tile.local(cluster.rank);
  auto wide = trace(engine, tokens);
  engine.projection_batch = 0;
  mx::clear_cache();
  bool ok = true;
  for (int j = 0; j < large; j += small) {
    auto part = trace(engine, mx::slice(tokens, {0, j}, {steps, j + small}));
    auto same = mx::array(true);
    for (size_t i = 0; i < wide.size(); ++i) {
      auto begin = mx::Shape(wide[i].ndim(), 0);
      auto end = wide[i].shape();
      begin[0] = j;
      end[0] = j + small;
      same = mx::logical_and(same, mx::array_equal(mx::slice(wide[i], begin, end), part[i]));
    }
    ok &= same.item<bool>();
  }
  std::cout << "rank " << cluster.rank << " B=" << small << " vs " << large
            << " teacher-forced predictions=" << steps * large << " and all updated KV rows "
            << (ok ? "PASS" : "FAIL") << std::endl;
  return cluster.all_sum_scalar(ok) == cluster.world_size ? 0 : 1;
}
