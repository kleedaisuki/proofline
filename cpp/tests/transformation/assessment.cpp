#include "proofline/transformation/assessment.hpp"

#include <cassert>
#include <limits>

using namespace proofline::transformation;

int
main() {
    BlueprintClaims claims{};
    claims.whole_plan_feasible = claims.has_work = true;
    claims.certified_feasible = claims.bounds_consistent = true;
    claims.budget.forward_only = true;
    claims.fused_us = 2.;
    claims.unfused_us = 8.;
    claims.fused_mb = 10.;
    claims.unfused_mb = 30.;
    claims.forward.raw = {4.};
    const BlueprintAssessment forward = certify_blueprint(claims);
    assert(forward.certified && forward.fwd_speedup_x == 4. && forward.hbm_reduction_x == 3.);
    claims.include_backward = true;
    claims.budget.forward_only = false;
    assert(!certify_blueprint(claims).certified);

    // Fused activations fit the smaller upstream limit, the baseline does not.
    claims.budget.step_present = claims.budget.step_complete = true;
    claims.budget.training_mb = 100.;
    claims.budget.upstream_mb = 60.;
    claims.budget.planned_mb = 55.;
    claims.budget.baseline_mb = 65.;
    claims.step_unfused_us = 12.;
    claims.step_fused_us = 6.;
    const BlueprintAssessment limited = certify_blueprint(claims);
    assert(limited.certified && limited.fwd_certified && !limited.step_speedup_x);
    claims.budget.caller_mb = 50.;
    assert(assess_budget(claims.budget).budget_status == BudgetStatus::Inconsistent);
    claims.budget.training_mb = 45.;
    assert(assess_budget(claims.budget).upstream_budget_contradiction);
    claims.budget.flagged_exceeded = true;
    assert(assess_budget(claims.budget).budget_status == BudgetStatus::Exceeded);

    claims.forward.legacy = {1.};
    claims.forward.withheld = true;
    const BlueprintAssessment inconsistent = certify_blueprint(claims);
    assert(
        !inconsistent.forward.ok && inconsistent.forward.withheld && !inconsistent.fwd_speedup_x
    );
    assert(!bounds_consistent(0., 0., true));
    assert(bounds_consistent(0., 0., false));
    assert(!positive_ratio(1., 0.));
    assert(matches_serialized_ratio(1.13, 1.125, false, 2));
    assert(matches_serialized_ratio(1.12, 1.125, false, 2));
    assert(!matches_serialized_ratio(1.115, 1.125, false, 2));
    assert(matches_serialized_ratio(1.23e-12, 1.234e-12, false, 3));
    assert(!matches_serialized_ratio(1.23e-12, 1.236e-12, false, 3));
    const double tiny = std::numeric_limits<double>::denorm_min();
    assert(!matches_serialized_ratio(tiny * 2, tiny, true));
    assert(!matches_serialized_ratio(tiny * 2, tiny, false));
}
