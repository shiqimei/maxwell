#include "work.hpp"

constexpr mrl::ModelWork model{42, 2048, 6144, 2048, 256, 130560};
static_assert(model.block_weights() == 47185920);
static_assert(model.head_weights() == 267386880);
static_assert(model.decode_flops(0) == 4498391040);
static_assert(model.decode_flops(292.5) == 4599029760);
// v3 scores all positions with 42 adapters. v12 scores 255 with 26 adapters.
static_assert(model.orpo_flops(512, 511, 0, 16) == 9236329088);
static_assert(model.orpo_flops(512, 255, 16, 16) == 7121298048);
static_assert(model.orpo_flops(512, 255, 16, 16, 256) == 5519155840);

// One of two 256-row prompt triangles is computed once per pair.
static_assert(model.orpo_flops(512, 255, 16, 16, 256, true) ==
              5519155840.0 - 4.0 * 2048 * 92 * 256 * 257 / (4 * 512));
static_assert(model.orpo_flops(512, 255, 16, 16, 0, true) == 7121298048);
static_assert(model.orpo_flops(512, 255, 16, 16, 256, true, true) == 5457195648);
static_assert(model.orpo_flops(512, 383, 16, 16, 256, true, true) ==
              model.orpo_flops(512, 383, 16, 16, 256, true));

int main() {}
