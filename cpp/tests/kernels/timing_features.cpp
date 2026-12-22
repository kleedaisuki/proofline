#include "proofline/kernels/timing_features.hpp"

#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline;
    using namespace proofline::kernels::timing;
    const launch::Problem product{1024, 1024, 128, 1, 1, 2};
    const launch::Machine machine{1e14, 1e12, 4e12, 4e6, 1};
    const Budget time{1, 12};
    const Rates rates{1e14, 1e12, 2};
    for (const Factors& features :
         {normalize({0, 0, 0, 1}, 12),
          generic(time, .5, .5, .2),
          matrix(time, product, machine, {64, 64, 0, 0}),
          attention(time, rates, {1, 16, 8, 128, 128, 128}, {0, 0, 0}, {.5, .1}, 1e6),
          experts(time, rates, {1024, 2, 64, 4096, 1024}, .25),
          reduction(time, rates, {16, 8192, 1, 1e12}, .1)}) {
        assert(features[3] == 1.);
        assert(
            std::abs(std::max(features[0], features[1] + features[2]) + features[3] - 12) < 1e-10
        );
    }

    const occupancy::Limits
        limits{32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 128, 1024, 101376, 102400, true};
    const Tile tile{64, 64, 32, 2, 4, 1, 96, true};
    const double pipeline[] = {.25, 0};
    const Penalties policy{24, 4, 1.2, .35, 0, .8, 1, pipeline};
    const Estimate estimate = neighbor(product, machine, limits, 120, 1, tile, policy);
    assert(estimate.shared_kib == 16.);
    assert(estimate.registers == 56);
    assert(estimate.predicted_us() > 1.);
    const double parallelism = 120. * occupancy::evaluate(limits, {56, 128, 16384}).resident_ctas;
    const Factors reference =
        launch::neighbor(product, machine, {64, 64, 1, parallelism, 1}, {.35, 0, 1, .8, 1, 1});
    assert(estimate.features == reference);
}
