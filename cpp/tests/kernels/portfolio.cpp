#include "proofline/kernels/portfolio.hpp"

#include <cassert>

int
main() {
    using namespace proofline::kernels::portfolio;
    proofline::occupancy::Limits
        limits{32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 128, 1024, 101376, 102400, true};
    const std::vector<Candidate> candidates{
        {"reference", 1.0, 0, 32, std::nullopt},
        {"repaired", 0.1, 200000, 256, 4, false, false},
        {"repaired", 2.0, 8192, 128, 4},
        {"repaired", 0.2, 4096, 32, 4},
        {"tie", 2.0, 8192, 128, 4},
        {"accuracy", 3.0, 4096, 64, 4, true, true, true},
    };
    const Selection plan = select(limits, candidates, 3);
    assert((plan.retained == std::vector<std::size_t>{0, 2, 5}));
    assert((plan.rejected == std::vector<std::size_t>{1, 3, 4}));
    assert(!plan.assessments[0].occupancy_pct);
    assert(plan.assessments[2].occupancy_pct == 25.0);
    assert(
        (plan.assessments[1].reasons
         == std::vector<Rejection>{
             Rejection::Syntax,
             Rejection::SharedMemory,
             Rejection::Registers,
             Rejection::Stability,
             Rejection::Residency
         })
    );
    assert(plan.assessments[3].reasons.front() == Rejection::Duplicate);
    assert(plan.assessments[4].reasons.front() == Rejection::OutsideBudget);
    assert(select(limits, candidates, 1).retained.front() == 5);
    limits.supported = false;
    assert(!select(limits, candidates, 3).assessments[2].occupancy_pct);
    const std::vector<Recipe> recipes{
        {"primary", 0.5, 0.01, false},
        {"overflow", 0.1, 0.001, true},
        {"unknown", 0.2, std::nullopt, false},
        {"too-coarse", 0.3, 0.1, false},
        {"valid", 1.0, 0.02, false},
        {"better", 1.0, 0.01, false}
    };
    assert(alternate(recipes, "primary", 0.02) == 5);
    assert(!alternate(recipes, std::nullopt, 0.005));
}
