#include "proofline/transformation/assessment.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_assessment(py::module_& m) {
    using namespace proofline::transformation;
    py::class_<BudgetFacts>(m, "BudgetFacts")
        .def(py::init<>())
        .def_readwrite("caller_mb", &BudgetFacts::caller_mb)
        .def_readwrite("blueprint_mb", &BudgetFacts::blueprint_mb)
        .def_readwrite("upstream_mb", &BudgetFacts::upstream_mb)
        .def_readwrite("training_mb", &BudgetFacts::training_mb)
        .def_readwrite("invalid_upstream", &BudgetFacts::invalid_upstream)
        .def_readwrite("upstream_budget_present", &BudgetFacts::upstream_budget_present)
        .def_readwrite("forward_only", &BudgetFacts::forward_only)
        .def_readwrite("step_present", &BudgetFacts::step_present)
        .def_readwrite("step_complete", &BudgetFacts::step_complete)
        .def_readwrite("flagged_exceeded", &BudgetFacts::flagged_exceeded)
        .def_readwrite("planned_mb", &BudgetFacts::planned_mb)
        .def_readwrite("baseline_mb", &BudgetFacts::baseline_mb);
    py::class_<BudgetAssessment>(m, "BudgetAssessment")
        .def_readonly("any_budget", &BudgetAssessment::any_budget)
        .def_readonly("upstream_budget_present", &BudgetAssessment::upstream_budget_present)
        .def_readonly("upstream_mb", &BudgetAssessment::upstream_mb)
        .def_readonly(
            "upstream_budget_contradiction",
            &BudgetAssessment::upstream_budget_contradiction
        )
        .def_readonly("candidate_budget_ok", &BudgetAssessment::candidate_budget_ok)
        .def_readonly("baseline_budget_ok", &BudgetAssessment::baseline_budget_ok)
        .def_property_readonly("budget_status", [](const BudgetAssessment& result) {
            return budget_status_name(result.budget_status);
        });
    py::class_<SpeedupClaims>(m, "SpeedupClaims")
        .def(py::init<>())
        .def(
            py::init<std::vector<double>, std::vector<double>, std::vector<double>, bool, bool>(),
            py::arg("raw"),
            py::arg("displayed"),
            py::arg("legacy"),
            py::arg("withheld"),
            py::arg("invalid")
        )
        .def_readwrite("raw", &SpeedupClaims::raw)
        .def_readwrite("displayed", &SpeedupClaims::displayed)
        .def_readwrite("legacy", &SpeedupClaims::legacy)
        .def_readwrite("withheld", &SpeedupClaims::withheld)
        .def_readwrite("invalid", &SpeedupClaims::invalid);
    py::class_<SpeedupAssessment>(m, "SpeedupAssessment")
        .def_readonly("ok", &SpeedupAssessment::ok)
        .def_readonly("withheld", &SpeedupAssessment::withheld);
    py::class_<BlueprintClaims>(m, "BlueprintClaims")
        .def(py::init<>())
        .def_readwrite("whole_plan_feasible", &BlueprintClaims::whole_plan_feasible)
        .def_readwrite("has_work", &BlueprintClaims::has_work)
        .def_readwrite("include_backward", &BlueprintClaims::include_backward)
        .def_readwrite("certified_feasible", &BlueprintClaims::certified_feasible)
        .def_readwrite("bounds_consistent", &BlueprintClaims::bounds_consistent)
        .def_readwrite("fwd_bounds_consistent", &BlueprintClaims::fwd_bounds_consistent)
        .def_readwrite("unfused_time_declared", &BlueprintClaims::unfused_time_declared)
        .def_readwrite("unfused_hbm_declared", &BlueprintClaims::unfused_hbm_declared)
        .def_readwrite("unfused_us", &BlueprintClaims::unfused_us)
        .def_readwrite("fused_us", &BlueprintClaims::fused_us)
        .def_readwrite("unfused_mb", &BlueprintClaims::unfused_mb)
        .def_readwrite("fused_mb", &BlueprintClaims::fused_mb)
        .def_readwrite("step_unfused_us", &BlueprintClaims::step_unfused_us)
        .def_readwrite("step_fused_us", &BlueprintClaims::step_fused_us)
        .def_readwrite("hbm_reduction_x", &BlueprintClaims::hbm_reduction_x)
        .def_readwrite("budget", &BlueprintClaims::budget)
        .def_readwrite("forward", &BlueprintClaims::forward)
        .def_readwrite("step", &BlueprintClaims::step);
    py::class_<BlueprintAssessment>(m, "BlueprintAssessment")
        .def_readonly("whole_plan_feasible", &BlueprintAssessment::whole_plan_feasible)
        .def_readonly("certified", &BlueprintAssessment::certified)
        .def_readonly("fwd_speedup_x", &BlueprintAssessment::fwd_speedup_x)
        .def_readonly("fwd_certified", &BlueprintAssessment::fwd_certified)
        .def_readonly("step_speedup_x", &BlueprintAssessment::step_speedup_x)
        .def_readonly("step_certified", &BlueprintAssessment::step_certified)
        .def_readonly("hbm_reduction_x", &BlueprintAssessment::hbm_reduction_x)
        .def_readonly("hbm_reduction_verified", &BlueprintAssessment::hbm_reduction_verified)
        .def_readonly("budget", &BlueprintAssessment::budget)
        .def_readonly("fwd_bounds_consistent", &BlueprintAssessment::fwd_bounds_consistent)
        .def_readonly("forward", &BlueprintAssessment::forward)
        .def_readonly("step", &BlueprintAssessment::step);
    m.def("bounds_consistent", &bounds_consistent);
    m.def("budget_tolerance_mb", &budget_tolerance_mb);
    m.def("positive_ratio", &positive_ratio);
    m.def(
        "matches_serialized_ratio",
        &matches_serialized_ratio,
        py::arg("declared"),
        py::arg("recomputed"),
        py::arg("is_raw"),
        py::arg("digits") = 3
    );
    m.def("assess_budget", &assess_budget);
    m.def("assess_speedup", &assess_speedup);
    m.def("certify_blueprint", &certify_blueprint);
}
} // namespace proofline::bindings
