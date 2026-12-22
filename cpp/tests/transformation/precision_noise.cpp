#include "proofline/transformation/precision_noise.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <vector>

int
main() {
    using namespace proofline::transformation;
    using namespace proofline::expression;
    const PrecisionNoise policy{256, 16, 6., 3., 1., 0.5, 1., 2., 2., 8., 1.};
    const Expression variance(
        "a*a",
        {"w", "a", "acc", "sfu", "kv"},
        std::vector<Instruction>{{"load", 1}, {"load", 1}, {"*", 0}}
    );
    const RecipeNoise dense{{0.0, false}, {0.5, true}, 0., 1., false, 0, 0, false, 1., 0., {}, {}};
    RecipeNoise block = dense;
    block.block_size = 64;
    RecipeNoise rotated = block;
    rotated.rotate = true;
    rotated.rounding_bound = 1.;
    RecipeNoise sparse = rotated;
    sparse.sparse_rms = 0.5;
    const std::vector<ErrorEstimate> estimates =
        estimate_noise(policy, variance, std::array{dense, block, rotated, sparse});
    assert(estimates[0].rms == 1. && estimates[0].envelope == 8.);
    assert(estimates[1].rms == 0.625);
    assert(estimates[2].rms == 0.5 && estimates[2].envelope == 1. + std::sqrt(3.) / 2.);
    assert(estimates[3].rms == std::sqrt(0.5));
}
