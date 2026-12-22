#include "proofline/transformation/persistence.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_persistence(py::module_& module) {
    using namespace proofline::transformation;
    py::enum_<PersistentClaim>(module, "PersistentClaim")
        .value("ABSENT", PersistentClaim::Absent)
        .value("YES", PersistentClaim::Yes)
        .value("NO", PersistentClaim::No)
        .value("INVALID", PersistentClaim::Invalid);
    py::class_<PersistentFacts>(module, "PersistentFacts")
        .def(py::init<>())
        .def_readwrite("applicable", &PersistentFacts::applicable)
        .def_readwrite("multiple_stages", &PersistentFacts::multiple_stages)
        .def_readwrite("work", &PersistentFacts::work)
        .def_readwrite("raw_feasible", &PersistentFacts::raw_feasible)
        .def_readwrite("certified_feasible", &PersistentFacts::certified_feasible)
        .def_readwrite("certified_bounds", &PersistentFacts::certified_bounds)
        .def_readwrite("certified_sequential", &PersistentFacts::certified_sequential)
        .def_readwrite("latency_us", &PersistentFacts::latency_us)
        .def_readwrite("hbm_mb", &PersistentFacts::hbm_mb)
        .def_readwrite("sequential_us", &PersistentFacts::sequential_us)
        .def_readwrite("floor_us", &PersistentFacts::floor_us)
        .def_readwrite("invalid_floor", &PersistentFacts::invalid_floor)
        .def_readwrite("null_display_floor", &PersistentFacts::null_display_floor)
        .def_readwrite("certified_ratio_declared", &PersistentFacts::certified_ratio_declared)
        .def_readwrite("speedups", &PersistentFacts::speedups);
    py::class_<PersistentDecision>(module, "PersistentDecision")
        .def_readonly("applicable", &PersistentDecision::applicable)
        .def_readonly("include", &PersistentDecision::include)
        .def_readonly("structural", &PersistentDecision::structural)
        .def_readonly("certified", &PersistentDecision::certified)
        .def_readonly("bounds", &PersistentDecision::bounds)
        .def_readonly("sequential_bounds", &PersistentDecision::sequential_bounds)
        .def_readonly("upstream_veto", &PersistentDecision::upstream_veto)
        .def_readonly("has_work", &PersistentDecision::has_work)
        .def_readonly("floor_us", &PersistentDecision::floor_us)
        .def_readonly("latency_us", &PersistentDecision::latency_us)
        .def_readonly("hbm_mb", &PersistentDecision::hbm_mb)
        .def_readonly("sequential_us", &PersistentDecision::sequential_us)
        .def_readonly("speedup", &PersistentDecision::speedup);
    py::class_<PersistentScope>(module, "PersistentScope")
        .def(
            py::init<double, bool, bool, bool, bool, bool>(),
            py::arg("floor_us"),
            py::arg("has_work"),
            py::arg("valid_work"),
            py::arg("inference"),
            py::arg("budget_active"),
            py::arg("kernel_depth")
        );
    module.def("assess_persistent", &assess_persistent, py::arg("facts"), py::arg("scope"));
    module.def("certify_persistent", &certify_persistent, py::arg("facts"));
}
} // namespace proofline::bindings
