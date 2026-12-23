#include "proofline/transformation/fx_partition.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace proofline::bindings {
void
bind_fx_partition(py::module_& m) {
    using namespace proofline::transformation;
    py::enum_<FxRole>(m, "Role")
        .value("REFERENCE", FxRole::Reference)
        .value("PRODUCT", FxRole::Product)
        .value("REDUCTION", FxRole::Reduction)
        .value("POINTWISE", FxRole::Pointwise)
        .value("ADD", FxRole::Add);
    py::class_<FxCapability>(m, "Capability")
        .def(
            py::init<
                semantics::Id,
                FxRole,
                std::vector<semantics::Id>,
                std::optional<semantics::Id>
            >(),
            py::arg("id"),
            py::arg("role"),
            py::arg("core") = std::vector<semantics::Id>{},
            py::arg("reduction_input") = py::none()
        );
    py::class_<FxGroup>(m, "Group")
        .def_readonly("role", &FxGroup::role)
        .def_readonly("anchor", &FxGroup::anchor)
        .def_readonly("members", &FxGroup::members)
        .def_readonly("outputs", &FxGroup::outputs)
        .def_readonly("residual", &FxGroup::residual)
        .def_readonly("epilogue", &FxGroup::epilogue);
    m.def(
        "partition",
        [](const semantics::Region& region, const std::vector<FxCapability>& capabilities) {
            return partition_fx(region, capabilities);
        },
        py::arg("region"),
        py::arg("capabilities"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
