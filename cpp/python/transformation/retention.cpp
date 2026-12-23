#include "proofline/transformation/retention.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_retention(py::module_& module) {
    using namespace proofline::transformation;
    py::enum_<RetentionPolicy>(module, "Policy")
        .value("AUTO", RetentionPolicy::Auto)
        .value("STORE_ALL", RetentionPolicy::StoreAll)
        .value("RECOMPUTE_CHEAP", RetentionPolicy::Cheap);
    py::enum_<RetentionDecision>(module, "Decision")
        .value("SAVE", RetentionDecision::Save)
        .value("RECOMPUTE", RetentionDecision::Recompute)
        .value("COMPACT", RetentionDecision::Compact);
    py::enum_<RetentionReason>(module, "Reason")
        .value("MANDATORY", RetentionReason::Mandatory)
        .value("COMPACT", RetentionReason::Compact)
        .value("STORE_ALL", RetentionReason::StoreAll)
        .value("CHEAP_REMAT", RetentionReason::CheapRemat)
        .value("HEAVY_SAVE", RetentionReason::HeavySave)
        .value("AUTO_REMAT", RetentionReason::AutoRemat)
        .value("AUTO_SAVE", RetentionReason::AutoSave)
        .value("UNECONOMICAL", RetentionReason::Uneconomical)
        .value("IMPURE", RetentionReason::Impure)
        .value("ANCHOR", RetentionReason::Anchor)
        .value("REQUIRED_ANCHOR", RetentionReason::RequiredAnchor)
        .value("DEMOTION", RetentionReason::Demotion);
    py::class_<RetentionBudget>(module, "Budget")
        .def(
            py::init<RetentionPolicy, std::optional<double>, double, double, double, double>(),
            py::arg("policy"),
            py::arg("memory_bytes"),
            py::arg("bandwidth"),
            py::arg("tensor_rate"),
            py::arg("alu_rate"),
            py::arg("element_bytes")
        );
    py::class_<Retained>(module, "Entry")
        .def_readonly("candidate", &Retained::candidate)
        .def_readonly("decision", &Retained::decision)
        .def_readonly("reason", &Retained::reason)
        .def_readonly("work", &Retained::work)
        .def_readonly("decision_us", &Retained::decision_us)
        .def_readonly("read_write_us", &Retained::read_write_us)
        .def_readonly("alternative_us", &Retained::alternative_us)
        .def_readonly("freed_bytes", &Retained::freed_bytes)
        .def_readonly("saved_bytes", &Retained::saved_bytes)
        .def_readonly("anchor_for", &Retained::anchor_for);
    py::class_<RetentionPlan>(module, "RetentionPlan")
        .def(
            py::init<const PrimalPlan&, const RetentionBudget&>(),
            py::arg("primals"),
            py::arg("budget"),
            py::call_guard<py::gil_scoped_release>()
        )
        .def_readonly("entries", &RetentionPlan::entries)
        .def_readonly("exceeded", &RetentionPlan::exceeded);
}

} // namespace proofline::bindings
