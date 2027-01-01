// Run on each Mac against its local MiniCPM5 checkpoint.
#include "lookup.hpp"

using namespace mrl;
using namespace mrl::lookup;

int main(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "--model")
    throw std::invalid_argument("expected --model CHECKPOINT [--backend ring]");
  mx::set_default_device(mx::Device::gpu);
  auto c = ClusterContext::init(argc > 4 ? argv[4] : "any");
  for (int group : {64, 128}) {
    MiniCPM5Engine model(argv[2], true, c.rank, group, 4);
    if (c.all_sum_scalar(model.verify_custom_kernels()) != c.world_size) return 1;
    bool ok = true;
    for (const auto& prompt : {Tokens{55}, Tokens{25,26,27,25,26,27}, Tokens(8, 33)}) {
      for (int cap : {0, 1, 2, 3, 4, 5, 7, 9}) {
        auto base = generate(model, prompt, cap, 0);
        auto opt = generate(model, prompt, cap, MAX_DRAFT);
        ok &= opt.tokens == base.tokens && opt.stats.eos == base.stats.eos;
        ok &= static_cast<int>(opt.tokens.size()) <= cap;
        ok &= opt.stats.eos || static_cast<int>(opt.tokens.size()) == cap;
      }
    }
    auto invalid = [&](Tokens prompt, int cap, int k) {
      try {
        generate(model, prompt, cap, k);
      } catch (const std::invalid_argument&) { return true; }
      return false;
    };
    ok &= invalid({}, 8, 3) && invalid({10}, -1, 3) && invalid({-1}, 4, 3)
       && invalid({model.embed_w.shape(0)}, 4, 3) && invalid({10}, 1, -1)
       && invalid({10}, 1, MAX_DRAFT + 1);
    std::cout << "Rank " << c.rank << " Q4 g" << group << " prompt limits "
              << (ok ? "PASS" : "FAIL") << std::endl;
    if (c.all_sum_scalar(ok) != c.world_size) return 1;
  }
}
