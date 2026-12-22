#include "proofline/transformation/selection.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation;

std::optional<std::string_view>
reason(BoundsIssue issue) {
    switch (issue) {
    case BoundsIssue::None:
        return {};
    case BoundsIssue::InvalidWork:
        return "invalid_dag_work";
    case BoundsIssue::BelowFloor:
        return "below_absolute_floor";
    case BoundsIssue::UpstreamVeto:
        return "upstream_bounds_veto";
    case BoundsIssue::ForwardBelowFloor:
        return "blueprint_fwd_below_floor";
    case BoundsIssue::Mixed:
        return "mixed_bounds_violations";
    }
    throw std::logic_error("Unknown execution bounds issue");
}

std::string_view
status(const Headroom& headroom) {
    switch (headroom.status) {
    case HeadroomStatus::Comparable:
        return "comparable";
    case HeadroomStatus::InconsistentBounds:
        return "inconsistent_bounds";
    case HeadroomStatus::MissingBlueprint:
        return "no_comparable_custom_plan";
    case HeadroomStatus::BelowResolution:
        return "no_resolvable_headroom";
    case HeadroomStatus::CompilerFaster:
        return "compiler_outperforms_blueprint";
    case HeadroomStatus::NonfiniteRatio:
        return "nonfinite_headroom_ratio";
    case HeadroomStatus::CompilerRegression:
        return "compiler_regression_vs_baseline";
    case HeadroomStatus::BaselineExceeded:
        return "baseline_budget_exceeded";
    case HeadroomStatus::BaselineUnverified:
        return "baseline_budget_unverified";
    case HeadroomStatus::CompilerUnverified:
        return "compiler_budget_unverified";
    }
    throw std::logic_error("Unknown compiler headroom status");
}
} // namespace

void
bind_selection(py::module_& m) {
    using namespace proofline::transformation;
    py::enum_<GraphWork>(m, "GraphWork")
        .value("EMPTY", GraphWork::Empty)
        .value("NONZERO", GraphWork::Nonzero)
        .value("INVALID", GraphWork::Invalid);
    py::enum_<PlanKind>(m, "PlanKind")
        .value("BASELINE", PlanKind::Baseline)
        .value("LAYOUT", PlanKind::Layout)
        .value("COMPILED", PlanKind::Compiled)
        .value("BLUEPRINT", PlanKind::Blueprint)
        .value("PERSISTENT", PlanKind::Persistent);
    py::class_<ExecutionCost>(m, "ExecutionCost")
        .def(py::init<double, double>(), py::arg("latency_us"), py::arg("hbm_mb"))
        .def_readonly("latency_us", &ExecutionCost::latency_us)
        .def_readonly("hbm_mb", &ExecutionCost::hbm_mb);
    py::class_<ExecutionScope>(m, "ExecutionScope")
        .def(
            py::init<bool, bool, bool, GraphWork, double, double, double, std::optional<double>>(),
            py::kw_only(),
            py::arg("backward"),
            py::arg("evaluation"),
            py::arg("kernel_depth"),
            py::arg("work"),
            py::arg("floor_us"),
            py::arg("forward_floor_us"),
            py::arg("resolution_us"),
            py::arg("activation_budget_mb")
        )
        .def_readonly("backward", &ExecutionScope::backward)
        .def_readonly("evaluation", &ExecutionScope::evaluation)
        .def_property_readonly("inference", &ExecutionScope::inference)
        .def_readonly("kernel_depth", &ExecutionScope::kernel_depth)
        .def_readonly("work", &ExecutionScope::work)
        .def_readonly("floor_us", &ExecutionScope::floor_us)
        .def_readonly("forward_floor_us", &ExecutionScope::forward_floor_us)
        .def_readonly("activation_budget_mb", &ExecutionScope::activation_budget_mb);
    py::class_<TrainingProxy>(m, "TrainingProxy")
        .def(
            py::init<ExecutionCost, std::size_t, double, std::optional<double>>(),
            py::arg("stages"),
            py::arg("node_count"),
            py::arg("graph_dispatch_s"),
            py::arg("eager_dispatch_s")
        );
    py::class_<PlanEstimates>(m, "PlanEstimates")
        .def(
            py::init<ExecutionCost, ExecutionCost, std::optional<TrainingProxy>>(),
            py::arg("eager"),
            py::arg("canonical"),
            py::arg("proxy") = py::none()
        );
    py::class_<ManifestReplay>(m, "ManifestReplay")
        .def(
            py::init<bool, bool, bool, bool>(),
            py::kw_only(),
            py::arg("matches_dag"),
            py::arg("portable"),
            py::arg("portable_backward"),
            py::arg("portable_has_work")
        );
    py::class_<BlueprintOffer>(m, "BlueprintOffer")
        .def(
            py::init<
                BlueprintClaims,
                bool,
                bool,
                bool,
                std::optional<double>,
                std::optional<double>,
                std::optional<ManifestReplay>
            >(),
            py::kw_only(),
            py::arg("claims"),
            py::arg("generated"),
            py::arg("manifest_complete"),
            py::arg("upstream_bounds_ok"),
            py::arg("step_unfused_mb"),
            py::arg("step_fused_mb"),
            py::arg("replay")
        )
        .def("has_training_costs", &BlueprintOffer::has_training_costs);
    py::class_<SelectionRequest>(m, "SelectionRequest")
        .def(
            py::init<ExecutionScope, PlanEstimates, BlueprintOffer, PersistentFacts>(),
            py::arg("scope"),
            py::arg("estimates"),
            py::arg("blueprint"),
            py::arg("persistent")
        )
        .def_readonly("scope", &SelectionRequest::scope);
    py::class_<PlanDecision>(m, "PlanDecision")
        .def_readonly("kind", &PlanDecision::kind)
        .def_readonly("cost", &PlanDecision::cost)
        .def_readonly("proxy", &PlanDecision::proxy)
        .def_readonly("structural", &PlanDecision::structural)
        .def_readonly("feasible", &PlanDecision::feasible)
        .def_property_readonly(
            "budget_status",
            [](const PlanDecision& p) { return budget_status_name(p.budget_status); }
        )
        .def_property_readonly("issue", [](const PlanDecision& p) { return reason(p.issue); })
        .def_readonly("alert", &PlanDecision::alert)
        .def_readonly("budget_verified", &PlanDecision::budget_verified)
        .def_readonly("certified", &PlanDecision::certified)
        .def_readonly("speedup", &PlanDecision::speedup)
        .def_readonly("unconstrained_speedup", &PlanDecision::unconstrained_speedup);
    py::class_<BlueprintDecision>(m, "BlueprintDecision")
        .def_readonly("budget", &BlueprintDecision::budget)
        .def_readonly("present", &BlueprintDecision::present)
        .def_readonly("forward_bounds_ok", &BlueprintDecision::forward_bounds_ok)
        .def_readonly("speedup_conflict", &BlueprintDecision::speedup_conflict)
        .def_readonly("speedup_withheld", &BlueprintDecision::speedup_withheld)
        .def_readonly("budget_satisfied", &BlueprintDecision::budget_satisfied)
        .def_readonly("planned_mb", &BlueprintDecision::planned_mb)
        .def_readonly("forward_speedup", &BlueprintDecision::forward_speedup)
        .def_readonly("step_speedup", &BlueprintDecision::step_speedup);
    py::class_<Headroom>(m, "Headroom")
        .def_property_readonly("status", &status)
        .def_readonly("captured_percent", &Headroom::captured_percent);
    py::class_<PlanSelection>(m, "PlanSelection")
        .def_readonly("candidates", &PlanSelection::candidates)
        .def_readonly("unconstrained", &PlanSelection::unconstrained)
        .def_readonly("frontier", &PlanSelection::frontier)
        .def_property_readonly("issue", [](const PlanSelection& p) { return reason(p.issue); })
        .def_readonly("budget_evaluated", &PlanSelection::budget_evaluated)
        .def_readonly("budget_requested", &PlanSelection::budget_requested)
        .def_readonly("headroom", &PlanSelection::headroom)
        .def_readonly("unconstrained_headroom", &PlanSelection::unconstrained_headroom)
        .def_readonly("blueprint", &PlanSelection::blueprint)
        .def_readonly("persistent", &PlanSelection::persistent);
    m.def(
        "select_execution_plan",
        &select_execution_plan,
        py::arg("request"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
