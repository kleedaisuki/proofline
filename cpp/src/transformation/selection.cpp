#include "proofline/transformation/selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::transformation {

bool
BlueprintOffer::has_training_costs() const noexcept {
    return generated
           && manifest_complete
           && claims.budget.step_complete
           && claims.budget.planned_mb
           && claims.step_unfused_us
           && step_unfused_mb
           && claims.step_fused_us
           && step_fused_mb;
}

namespace {

void
require_cost(ExecutionCost cost) {
    if (!std::isfinite(cost.latency_us)
        || cost.latency_us < 0
        || !std::isfinite(cost.hbm_mb)
        || cost.hbm_mb < 0)
        throw std::invalid_argument(
            "Whole-plan cost must have finite nonnegative latency and traffic"
        );
}

ExecutionCost
baseline_cost(const SelectionRequest& request) {
    const auto& [scope, estimates, offer, persistent] = request;
    if (!scope.backward)
        return estimates.eager;
    if (offer.has_training_costs())
        return {*offer.claims.step_unfused_us, *offer.step_unfused_mb};
    if (!estimates.proxy)
        throw std::invalid_argument(
            "Training without a complete step requires the raw stage estimate"
        );
    const auto& proxy = *estimates.proxy;
    require_cost(proxy.stages);
    const double eager =
        proxy.eager_dispatch_s.value_or(std::max(proxy.graph_dispatch_s * 4., 3.5e-6));
    if (!(std::isfinite(eager)
          && eager >= 0.
          && std::isfinite(proxy.graph_dispatch_s)
          && proxy.graph_dispatch_s >= 0.))
        throw std::invalid_argument("Invalid graph or eager launch cost");
    const double extra = std::max(0., eager - proxy.graph_dispatch_s) * 1e6;
    return {
        proxy.stages.latency_us + 2. * static_cast<double>(proxy.node_count) * extra,
        proxy.stages.hbm_mb
    };
}

BoundsIssue
check_bounds(const ExecutionScope& scope, double us, bool veto = false) {
    if (scope.work == GraphWork::Invalid)
        return BoundsIssue::InvalidWork;
    if (!bounds_consistent(us, scope.floor_us, scope.work != GraphWork::Empty))
        return BoundsIssue::BelowFloor;
    return veto ? BoundsIssue::UpstreamVeto : BoundsIssue::None;
}

// Baseline, compiler and blueprint compare within one scope. Persistent
// execution has its own sequential comparator and never changes this ratio.
Headroom
headroom(
    const PlanDecision& base,
    const PlanDecision& compiled,
    const PlanDecision* blueprint,
    double resolution_us
) {
    using H = HeadroomStatus;
    if (base.issue != BoundsIssue::None || compiled.alert || (blueprint && blueprint->alert))
        return {H::InconsistentBounds, {}};
    if (!blueprint || !blueprint->structural)
        return {H::MissingBlueprint, {}};
    const double available = base.cost.latency_us - blueprint->cost.latency_us;
    if (available <= resolution_us)
        return {H::BelowResolution, {}};
    if (compiled.cost.latency_us < blueprint->cost.latency_us)
        return {H::CompilerFaster, {}};
    const double saved = base.cost.latency_us - compiled.cost.latency_us;
    const double ratio = (saved / available) * 100.;
    if (!std::isfinite(ratio))
        return {H::NonfiniteRatio, {}};
    return {saved < 0 ? H::CompilerRegression : H::Comparable, ratio};
}

Headroom
certified_headroom(
    Headroom any,
    const PlanDecision& base,
    const PlanDecision& compiled,
    const PlanDecision* blueprint
) {
    using H = HeadroomStatus;
    if (any.status == H::InconsistentBounds)
        return any;
    if (!blueprint || !blueprint->certified)
        return {H::MissingBlueprint, {}};
    if (base.budget_status == BudgetStatus::Exceeded)
        return {H::BaselineExceeded, {}};
    if (!base.budget_verified)
        return {H::BaselineUnverified, {}};
    if (!compiled.budget_verified)
        return {H::CompilerUnverified, {}};
    return any;
}

class Ranking {
    const ExecutionScope& scope_;
    PlanSelection& result_;
    bool budget_active_;
    bool baseline_verified_;
    double best_any_{std::numeric_limits<double>::infinity()};
    double best_certified_{std::numeric_limits<double>::infinity()};

public:
    Ranking(
        const ExecutionScope& scope,
        PlanSelection& result,
        bool budget_active,
        bool baseline_verified
    )
        : scope_(scope),
          result_(result),
          budget_active_(budget_active),
          baseline_verified_(baseline_verified) {}

    void
    consider(PlanDecision candidate, bool suppress_speedup = false) {
        require_cost(candidate.cost);
        const bool valid_work = scope_.work != GraphWork::Invalid;
        const bool bounded = candidate.issue == BoundsIssue::None;
        candidate.budget_verified =
            candidate.budget_status
            == (budget_active_ ? BudgetStatus::Satisfied : BudgetStatus::NotApplicable);
        candidate.alert =
            !bounded && (candidate.structural || candidate.issue == BoundsIssue::UpstreamVeto);
        if (candidate.alert)
            result_.issue = result_.issue == BoundsIssue::None || result_.issue == candidate.issue
                                ? candidate.issue
                                : BoundsIssue::Mixed;
        const bool eligible = candidate.structural && bounded;
        candidate.certified =
            eligible && candidate.feasible && candidate.budget_verified && !candidate.proxy;
        const double us = candidate.cost.latency_us;
        if (eligible && us < best_any_) {
            result_.unconstrained.push_back(candidate.kind);
            best_any_ = us;
        }
        if (candidate.certified && us < best_certified_) {
            result_.frontier.push_back(candidate.kind);
            best_certified_ = us;
        }
        const auto& baseline = result_.candidates.empty() ? candidate : result_.candidates.front();
        if (valid_work
            && eligible
            && !suppress_speedup
            && !baseline.proxy
            && baseline.issue == BoundsIssue::None) {
            candidate.unconstrained_speedup = positive_ratio(baseline.cost.latency_us, us);
            if (candidate.certified && baseline_verified_)
                candidate.speedup = candidate.unconstrained_speedup;
        }
        result_.candidates.push_back(std::move(candidate));
    }
};

BudgetStatus
baseline_budget(const BlueprintOffer& offer, bool active, bool compliant) {
    if (!active)
        return BudgetStatus::NotApplicable;
    if (!offer.has_training_costs() || !offer.claims.budget.baseline_mb)
        return BudgetStatus::Unknown;
    return compliant ? BudgetStatus::Satisfied : BudgetStatus::Exceeded;
}

// The emitted record can also be reopened without the original DAG. Apply
// the same assessment rules as that reader, but before rendering or rounding.
bool
replayable(
    const BlueprintOffer& offer,
    const BudgetAssessment& budget,
    const ExecutionScope& scope
) {
    if (offer.replay && (!offer.replay->matches_dag || !offer.replay->portable))
        return false;
    BlueprintClaims published = offer.claims;
    published.include_backward = scope.backward;
    published.budget.forward_only = !scope.backward;
    published.has_work |= scope.work != GraphWork::Empty;
    published.certified_feasible = true;
    published.bounds_consistent = true;
    published.fwd_bounds_consistent = true;
    published.budget.blueprint_mb =
        scope.activation_budget_mb ? scope.activation_budget_mb : offer.claims.budget.blueprint_mb;
    published.budget.upstream_mb = budget.upstream_mb;
    published.budget.caller_mb.reset();
    published.budget.invalid_upstream = budget.upstream_budget_contradiction;
    // A speedup claim is orthogonal to the feasibility of the implementation.
    // The raw declarations are reconciled exactly once in assess_offer.
    published.forward = {};
    published.step = {};
    if (!certify_blueprint(published).certified)
        return false;
    // A validated nonempty graph and its projection have the same coverage
    // and phase. A legacy or empty graph may require a second witness.
    if (!offer.replay)
        return true;
    const auto& replay = *offer.replay;
    published.include_backward = replay.portable_backward;
    published.budget.forward_only = !replay.portable_backward;
    published.has_work = replay.portable_has_work;
    return certify_blueprint(published).certified;
}

void
assess_offer(const SelectionRequest& request, PlanSelection& result, Ranking& ranking) {
    const auto& scope = request.scope;
    auto& out = result.blueprint;
    const auto& offer = request.blueprint;
    const auto& claims = offer.claims;
    const auto fwd_ratio = positive_ratio(claims.unfused_us, claims.fused_us);
    const auto step_ratio = positive_ratio(claims.step_unfused_us, claims.step_fused_us);
    const auto fwd = assess_speedup(claims.forward, fwd_ratio);
    const auto step = assess_speedup(claims.step, step_ratio);
    const auto& active = scope.backward ? step : fwd;
    out.speedup_conflict = !active.ok;
    out.speedup_withheld = active.withheld;
    out.present = scope.backward ? offer.has_training_costs()
                                 : offer.generated && claims.fused_us && claims.fused_mb;
    if (!out.present)
        return;

    const ExecutionCost cost = scope.backward
                                   ? ExecutionCost{*claims.step_fused_us, *offer.step_fused_mb}
                                   : ExecutionCost{*claims.fused_us, *claims.fused_mb};
    const bool structural = offer.manifest_complete && claims.whole_plan_feasible;
    const bool veto = !offer.upstream_bounds_ok || !claims.fwd_bounds_consistent;
    BoundsIssue issue = check_bounds(scope, cost.latency_us, veto);
    const auto above_forward_floor = [&](std::optional<double> us) {
        return us && bounds_consistent(*us, scope.forward_floor_us, scope.work != GraphWork::Empty);
    };
    out.forward_bounds_ok =
        scope.work != GraphWork::Invalid
        && claims.fwd_bounds_consistent
        && above_forward_floor(claims.fused_us)
        && (!claims.unfused_time_declared || above_forward_floor(claims.unfused_us));
    if (issue == BoundsIssue::None && !out.forward_bounds_ok)
        issue = BoundsIssue::ForwardBelowFloor;

    const auto& budget = out.budget;
    const bool check_budget =
        scope.backward || budget.any_budget || budget.upstream_budget_contradiction;
    const auto status = check_budget ? budget.budget_status : BudgetStatus::NotApplicable;
    if (check_budget)
        out.budget_satisfied = budget.candidate_budget_ok;
    if (scope.backward)
        out.planned_mb = claims.budget.planned_mb;
    const bool feasible = structural
                          && claims.fused_mb
                          && issue == BoundsIssue::None
                          && (!check_budget || budget.candidate_budget_ok)
                          && replayable(offer, budget, scope);
    ranking.consider(
        {PlanKind::Blueprint, cost, false, structural, feasible, status, issue},
        !active.ok || active.withheld
    );
    const PlanDecision& plan = result.candidates.back();
    if (plan.certified && fwd.ok && !fwd.withheld)
        out.forward_speedup = fwd_ratio;
    if (scope.backward)
        out.step_speedup = plan.speedup;
}

} // namespace

PlanSelection
select_execution_plan(const SelectionRequest& request) {
    const auto& [scope, estimates, offer, persistent] = request;
    if (scope.activation_budget_mb
        && (!scope.backward
            || *scope.activation_budget_mb <= 0
            || !std::isfinite(*scope.activation_budget_mb)))
        throw std::invalid_argument("Activation budget requires a positive finite training budget");
    if (!std::isfinite(scope.resolution_us) || scope.resolution_us < 0)
        throw std::invalid_argument("Invalid headroom resolution");
    if (!(std::isfinite(scope.floor_us)
          && scope.floor_us >= 0.
          && std::isfinite(scope.forward_floor_us)
          && scope.forward_floor_us >= 0.))
        throw std::invalid_argument("Invalid forward or whole-plan timing floor");
    PlanSelection result{};
    result.candidates.reserve(5);
    result.budget_requested = scope.activation_budget_mb.has_value();
    BudgetFacts budgets = offer.claims.budget;
    budgets.caller_mb = scope.activation_budget_mb;
    budgets.forward_only = !scope.backward;
    const BudgetAssessment budget = assess_budget(budgets);
    result.blueprint.budget = budget;
    const bool active = budget.any_budget || budget.upstream_budget_contradiction;
    result.budget_evaluated = active && offer.has_training_costs();
    const bool proxy = scope.backward && !offer.has_training_costs();
    const auto base = baseline_cost(request);
    const auto status = baseline_budget(offer, active, budget.baseline_budget_ok);
    const bool base_ok = !active || status == BudgetStatus::Satisfied;
    const bool checked = base_ok && (!scope.backward || budget.baseline_budget_ok);
    Ranking ranking(scope, result, active, checked);
    const auto issue = check_bounds(scope, base.latency_us);
    // Layout-only savings are hypothetical until the graph lowering verifies
    // them; ties therefore leave the lower-effort baseline on the frontier.
    for (const auto kind : {PlanKind::Baseline, PlanKind::Layout})
        ranking.consider({kind, base, proxy, true, base_ok, status, issue});
    ranking.consider(
        {PlanKind::Compiled,
         estimates.canonical,
         false,
         true,
         !active,
         active ? BudgetStatus::Unknown : BudgetStatus::NotApplicable,
         check_bounds(scope, estimates.canonical.latency_us)}
    );
    assess_offer(request, result, ranking);
    result.persistent = assess_persistent(
        persistent,
        {scope.floor_us,
         scope.work != GraphWork::Empty,
         scope.work != GraphWork::Invalid,
         scope.inference(),
         active,
         scope.kernel_depth}
    );
    const auto& p = result.persistent;
    if (p.include)
        ranking.consider(
            {PlanKind::Persistent,
             {*p.latency_us, *p.hbm_mb},
             false,
             p.structural,
             p.certified,
             active ? BudgetStatus::Unknown : BudgetStatus::NotApplicable,
             check_bounds(scope, *p.latency_us, p.upstream_veto)}
        );
    const auto& base_plan = result.candidates.front();
    const auto& compiled = result.candidates[2];
    const auto* blueprint = result.blueprint.present ? &result.candidates[3] : nullptr;
    result.unconstrained_headroom = headroom(base_plan, compiled, blueprint, scope.resolution_us);
    result.headroom =
        certified_headroom(result.unconstrained_headroom, base_plan, compiled, blueprint);
    return result;
}

} // namespace proofline::transformation
