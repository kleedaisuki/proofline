#include "proofline/transformation/specialization.hpp"
#include "mode.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_specialization(py::module_& m) {
    using namespace proofline::transformation;
    py::class_<Scenario>(m, "Scenario")
        .def(
            py::init<InputShape, double, std::optional<double>, std::optional<double>>(),
            py::arg("shape"),
            py::arg("weight") = 1.,
            py::arg("reference_us") = py::none(),
            py::arg("kernel_us") = py::none()
        );
    py::class_<Variant>(m, "Variant")
        .def_readonly("shape", &Variant::shape)
        .def_readonly("guard", &Variant::guard)
        .def_property_readonly("block", [](const Variant& v) { return v.guard.block; })
        .def_property_readonly("warps", [](const Variant& v) { return v.guard.warps; });
    py::class_<Portfolio>(m, "Portfolio")
        .def_readonly("variants", &Portfolio::variants)
        .def_readonly("excluded_shapes", &Portfolio::excluded_shapes)
        .def_readonly("baseline_us", &Portfolio::baseline_us)
        .def_readonly("expected_us", &Portfolio::expected_us)
        .def_readonly("reason", &Portfolio::reason)
        .def_readonly("adaptive", &Portfolio::adaptive)
        .def_readonly("hot_threshold", &Portfolio::hot_threshold)
        .def_readonly("max_variants", &Portfolio::max_variants);
    m.def(
        "plan",
        [](const std::vector<kernels::KernelSpec>& specs,
           const std::vector<Scenario>& scenarios,
           const std::string& mode,
           bool dynamic,
           double bandwidth,
           double launch_us,
           double dispatch_us,
           double setup_us,
           std::size_t reuse,
           std::size_t max_variants,
           std::size_t hot_threshold) {
            return plan_specializations(
                specs,
                scenarios,
                {specialization_mode(mode),
                 dynamic,
                 bandwidth,
                 launch_us,
                 dispatch_us,
                 setup_us,
                 reuse,
                 max_variants,
                 hot_threshold}
            );
        },
        py::arg("kernels"),
        py::arg("scenarios"),
        py::kw_only(),
        py::arg("mode"),
        py::arg("dynamic"),
        py::arg("bandwidth"),
        py::arg("launch_us"),
        py::arg("dispatch_us") = 0.,
        py::arg("setup_us") = 0.,
        py::arg("reuse") = 1,
        py::arg("max_variants") = 8,
        py::arg("hot_threshold") = 4,
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
