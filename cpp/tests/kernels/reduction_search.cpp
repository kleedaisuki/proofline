#include "proofline/kernels/reduction_search.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::kernels;
    proofline::nongemm::Count width = 16384;
    ReductionRequest request{
        2.,
        {1e14, 1e13, 1e12, 1e12, 1e-6, 132},
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 256, 1024, 227 * 1024, 228 * 1024, true},
        50e6,
        255,
        1,
        {RowPattern::normalized, 5, 1, 0},
        {{64, 128, 256}, 2048, {1, 2, 4, 8}, 28, 36, 36, 32, 34, 8, .7, .05, .5, .25}
    };
    const ReductionPlan result = schedule_reduction(request, 4, width);
    assert(result.ranked.size() == 1);
    assert(result.alu == 327680);
    assert(result.traffic == 9 * 16384 * 2);
    assert(std::ranges::all_of(result.winners, [](const auto& w) { return w.has_value(); }));
    assert(result.winners[3]->reread);
    request.operation = {RowPattern::scalar_loss, 5, 0, 1};
    const ReductionPlan scalar = schedule_reduction(request, 4, width);
    assert(!scalar.winners[3]->reread);
    assert(scalar.traffic == (2 * 16384 + 8 + 4) * 4);
    width = 4234;
    request.operation = {RowPattern::paired_residual, 10, 3, 3};
    const ReductionPlan paired = schedule_reduction(request, 4, width);
    assert(paired.winners[3]->chunk.value() % 2 == 0);
    request.register_limit = 1;
    const ReductionPlan empty = schedule_reduction(request, 4, width);
    assert(empty.ranked.empty() && empty.attempted == empty.rejections.at("register_cap_exceeded"));
    width = 4235;
    try {
        (void)schedule_reduction(request, 4, width);
        assert(false);
    } catch (const std::invalid_argument&) {}
}
