#include "proofline/transformation/selection.hpp"
#include <cassert>
#include <stdexcept>
#include <vector>

using namespace proofline::transformation;

int
main() {
    // All candidates use one target and one timing scope. A layout audit has
    // exactly the same verified cost as eager, so it loses the effort tie.
    SelectionRequest request{};
    request.scope.floor_us = request.scope.forward_floor_us = 10.;
    request.estimates.eager = {100., 60.};
    request.estimates.canonical = {70., 30.};
    BlueprintOffer& bp = request.blueprint;
    bp.generated = bp.manifest_complete = true;
    bp.claims.whole_plan_feasible = true;
    bp.claims.unfused_us = 80.;
    bp.claims.fused_us = 50.;
    bp.claims.fused_mb = 20.;
    bp.claims.has_work = true;
    bp.claims.budget.forward_only = true;
    bp.replay = ManifestReplay{true, true, false, true};
    using K = PlanKind;
    const auto normal = select_execution_plan(request);
    assert((normal.frontier == std::vector<K>{K::Baseline, K::Compiled, K::Blueprint}));
    assert(normal.headroom.captured_percent == 60.);
    assert(normal.blueprint.forward_speedup == 1.6);
    assert(normal.candidates[3].speedup == 2.);
    bp.replay->portable = false;
    assert(!select_execution_plan(request).candidates[3].certified);
    bp.replay->portable = true;
    bp.claims.forward.withheld = true;
    const auto withheld = select_execution_plan(request);
    assert(withheld.frontier == normal.frontier);
    assert(!withheld.candidates[3].speedup && !withheld.blueprint.forward_speedup);

    request.scope.backward = true;
    request.scope.activation_budget_mb = 100.;
    request.estimates.proxy = TrainingProxy{{100., 15.}, 2, 1e-6, 3e-6};
    const auto proxy = select_execution_plan(request);
    assert(proxy.candidates.size() == 3 && proxy.frontier.empty());
    assert(proxy.candidates.front().proxy && proxy.candidates.front().cost.latency_us == 108.);
    assert(!proxy.candidates.back().unconstrained_speedup);

    bp.replay->portable_backward = bp.claims.include_backward = true;
    bp.claims.budget.forward_only = false;
    bp.claims.budget.step_present = bp.claims.budget.step_complete = true;
    bp.claims.budget.baseline_mb = 150.;
    bp.claims.budget.planned_mb = 80.;
    bp.claims.step_unfused_us = 100.;
    bp.claims.step_fused_us = 50.;
    bp.step_unfused_mb = 10.;
    bp.step_fused_mb = 4.;
    const auto constrained = select_execution_plan(request);
    assert((constrained.frontier == std::vector<K>{K::Blueprint}));
    assert(constrained.unconstrained == normal.frontier);
    assert(constrained.candidates[3].unconstrained_speedup == 2.);
    assert(!constrained.candidates[3].speedup);
    assert(constrained.headroom.status == HeadroomStatus::BaselineExceeded);
    assert(constrained.unconstrained_headroom.captured_percent == 60.);

    bp.claims.fused_us = 1.;
    const auto violated = select_execution_plan(request);
    assert(violated.issue == BoundsIssue::ForwardBelowFloor);
    assert(violated.frontier.empty());
    assert(violated.headroom.status == HeadroomStatus::InconsistentBounds);
}
