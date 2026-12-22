#include "proofline/training.hpp"

#include <array>
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline::training;
    const Resources device{110, 10, 10, 128, 512, 1, 100, 1000, 50, 0.1, 0.2};
    const Job job{20, 30, 4, 50, 100, 30, 0, 50, 600, 400, 1, 2};
    const Curve curve = sweep(device, job, 3, true);
    const auto& [independent, packed] = curve.at(1);
    assert(independent.spill == 250 && independent.peak == 1250);
    assert(packed.spill == 0 && packed.peak == 800);
    assert(!packed.evicted);
    assert(packed.ceilings[4] == 70. / 128 + 200. / 512);
    assert(curve.back().second.evicted && curve.back().second.ceilings[4] == 390. / 128);
    const std::array<Job, 2> jobs{job, job};
    assert(concurrent(device, jobs, true, true).ceilings == packed.ceilings);
    const std::array<double, 4> candidates{1, 2, 4, 8};
    const BatchFit fit = fit_batches(
        {8, 4, 103},
        {16, 5, 203},
        8,
        10,
        4,
        0,
        0,
        303,
        .5,
        1.5,
        .1,
        candidates,
        8,
        .8,
        1,
        2
    );
    assert(fit.store_limit == 3 && fit.remat_limit == 6 && fit.saturation == 4);
    assert(fit.store_rate == .75 && std::abs(fit.remat_rate - 2. / 3) < 1e-12);
}
