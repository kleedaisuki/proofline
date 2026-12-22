#include <proofline/kernels/reduction_catalog.hpp>
#include <proofline/resources/catalog.hpp>

#include <cassert>
#include <cmath>
#include <stdexcept>

int
main() {
    using namespace proofline::kernels;
    const auto& target = proofline::resources::builtin_target("h100");
    ReductionRequest defaults = builtin_reduction(target);
    assert(defaults.operation.pattern == RowPattern::normalized);
    const auto plan = schedule_reduction(defaults, 4, 16384);
    assert(plan.attempted == 105 && plan.feasible == 104 && plan.ranked.size() == 3);
    const auto& best = plan.ranked.front();
    assert(best.strategy == RowStrategy::shared && best.threads == 256 && best.split == 1);
    assert(std::abs(best.cost.seconds * 1e6 - 1.761) < .00051);
    defaults.policy.splits = {2};
    assert(builtin_reduction(target, "RMSNorm").policy.splits.front() == 1);
    const auto loss = schedule_reduction(target, 4, 16384, "cross_entropy", "bf16");
    assert(loss.ranked.front().strategy == RowStrategy::streaming && !loss.ranked.front().reread);
    try {
        (void)builtin_reduction(target, "not_a_row");
        assert(false);
    } catch (const std::invalid_argument&) {}
}
