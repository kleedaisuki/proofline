#pragma once

#include "proofline/transformation/assessment.hpp"
#include "proofline/transformation/persistence.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace proofline::transformation {

// The activation budget covers only stored training activations, not a local
// kernel's temporary workspace. Times and HBM traffic always travel as a pair.
struct ExecutionCost {
    double latency_us{};
    double hbm_mb{};
};

enum class GraphWork { Empty, Nonzero, Invalid };

struct ExecutionScope {
    bool backward{};
    bool evaluation{true};
    bool kernel_depth{true};
    GraphWork work{GraphWork::Nonzero};
    double floor_us{};
    double forward_floor_us{};
    double resolution_us{};
    std::optional<double> activation_budget_mb;

    [[nodiscard]] bool
    inference() const noexcept {
        return evaluation && !backward;
    }
};

// An incomplete training manifest only permits an explicitly marked proxy.
// The host supplies the cost of the unfused stage graph on demand.
struct TrainingProxy {
    ExecutionCost stages;
    std::size_t node_count;
    double graph_dispatch_s;
    std::optional<double> eager_dispatch_s;
};

struct PlanEstimates {
    ExecutionCost eager;
    ExecutionCost canonical;
    std::optional<TrainingProxy> proxy;
};

struct ManifestReplay {
    bool matches_dag;
    bool portable;
    bool portable_backward;
    bool portable_has_work;
};

struct BlueprintOffer {
    BlueprintClaims claims;
    bool generated{};
    bool manifest_complete{};
    bool upstream_bounds_ok{true};
    std::optional<double> step_unfused_mb;
    std::optional<double> step_fused_mb;
    // A changed scope at serialization (e.g. zero-work DAG) requires
    // an independent witness for how the portable manifest is interpreted.
    std::optional<ManifestReplay> replay;

    [[nodiscard]] bool has_training_costs() const noexcept;
};

struct SelectionRequest {
    ExecutionScope scope;
    PlanEstimates estimates;
    BlueprintOffer blueprint;
    PersistentFacts persistent;
};

enum class PlanKind { Baseline, Layout, Compiled, Blueprint, Persistent };
enum class BoundsIssue { None, InvalidWork, BelowFloor, UpstreamVeto, ForwardBelowFloor, Mixed };

struct PlanDecision {
    PlanKind kind;
    ExecutionCost cost;
    bool proxy;
    bool structural;
    bool feasible;
    BudgetStatus budget_status;
    BoundsIssue issue{BoundsIssue::None};
    bool alert{};
    bool budget_verified{};
    bool certified{};
    std::optional<double> speedup{};
    std::optional<double> unconstrained_speedup{};
};

struct BlueprintDecision {
    BudgetAssessment budget;
    bool present{};
    bool forward_bounds_ok{};
    bool speedup_conflict{};
    bool speedup_withheld{};
    std::optional<bool> budget_satisfied;
    std::optional<double> planned_mb;
    std::optional<double> forward_speedup;
    std::optional<double> step_speedup;
};

enum class HeadroomStatus {
    Comparable,
    InconsistentBounds,
    MissingBlueprint,
    BelowResolution,
    CompilerFaster,
    NonfiniteRatio,
    CompilerRegression,
    BaselineExceeded,
    BaselineUnverified,
    CompilerUnverified
};

struct Headroom {
    HeadroomStatus status;
    std::optional<double> captured_percent;
};

struct PlanSelection {
    std::vector<PlanDecision> candidates;
    // The effort order is fixed by PlanKind. Equal latency favors lower effort.
    std::vector<PlanKind> unconstrained;
    std::vector<PlanKind> frontier;
    BoundsIssue issue{BoundsIssue::None};
    bool budget_evaluated{};
    bool budget_requested{};
    Headroom headroom;
    Headroom unconstrained_headroom;
    BlueprintDecision blueprint;
    PersistentDecision persistent;
};

// Assess every option in a single phase. No rounded display value is a ranking input.
[[nodiscard]] PlanSelection select_execution_plan(const SelectionRequest& request);

} // namespace proofline::transformation
