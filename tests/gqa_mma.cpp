// GQA-MMA parity: teacher-forced B=128 decode, reference vector-SDPA vs GQA-MMA SDPA.
// Both paths get identical input tokens every step (reference's greedy choice); compare next-token argmax.
#include "engine.hpp"
using namespace mrl;
int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s MODEL.safetensors\n", argv[0]); return 2; }
  mx::set_default_device(mx::Device::gpu);
  MiniCPM5Engine eng(argv[1], true, 0, 128, 4);
  const int B = 128, S = 48;
  std::vector<mx::array> kr, vr, kf, vf;
  for (int i = 0; i < 42; ++i) {
    kr.push_back(mx::zeros({B, 2, 80, 128}, mx::bfloat16)); vr.push_back(mx::zeros({B, 2, 80, 128}, mx::bfloat16));
    kf.push_back(mx::zeros({B, 2, 80, 128}, mx::bfloat16)); vf.push_back(mx::zeros({B, 2, 80, 128}, mx::bfloat16));
  }
  mx::random::seed(7);
  mx::array t = mx::random::randint(10, 20000, {B}, mx::int32);
  size_t same = 0, total = 0, same_late = 0, total_late = 0;
  for (int s = 0; s < S; ++s) {
    eng.gqa_fold = false; mx::array a = eng.decode_step(t, kr, vr, s);
    eng.gqa_fold = true;  mx::array b = eng.decode_step(t, kf, vf, s);
    mx::eval(a, b);
    auto pa = a.data<int>(), pb = b.data<int>();
    for (int i = 0; i < B; ++i) { same += pa[i] == pb[i]; ++total; if (s > 8) { same_late += pa[i] == pb[i]; ++total_late; } }
    t = a;
  }
  // attention-output relative L2 on real-scale random data
  mx::array q = mx::astype(mx::random::normal({B, 16, 1, 128}), mx::bfloat16);
  mx::array k = mx::astype(mx::random::normal({B, 2, 300, 128}), mx::bfloat16);
  mx::array v = mx::astype(mx::random::normal({B, 2, 300, 128}), mx::bfloat16);
  auto ref = mx::astype(mx::reshape(mx::transpose(MiniCPM5Engine::sdpa_compat(q, k, v, 0.088f, ""), {0, 2, 1, 3}), {B, 2048}), mx::float32);
  auto qf = mx::concatenate({mx::reshape(q, {B, 2, 8, 128}), mx::zeros({B, 2, 1, 128}, mx::bfloat16)}, 2);
  auto got = mx::astype(mx::reshape(mx::slice(MiniCPM5Engine::sdpa_compat(qf, k, v, 0.088f, ""), {0, 0, 0, 0}, {B, 2, 8, 128}), {B, 2048}), mx::float32);
  auto rel = mx::sqrt(mx::sum(mx::square(ref - got))) / mx::sqrt(mx::sum(mx::square(ref)));
  mx::eval(rel);
  std::printf("teacher-forced next-token match: %zu / %zu (%.2f%%), steps>8 (MMA active): %zu / %zu\n",
              same, total, 100.0 * same / total, same_late, total_late);
  std::printf("attention output relative L2: %.3g\n", rel.item<float>());
}
