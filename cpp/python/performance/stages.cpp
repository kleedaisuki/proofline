#include "proofline/stages.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_stages(py::module_& m) {
    using namespace proofline::stages;
    using Column = std::vector<double>;
    py::class_<Machine>(m, "Machine")
        .def(
            py::init<double, double, double, double, double, double>(),
            py::arg("throughput"),
            py::arg("bandwidth"),
            py::arg("step_seconds"),
            py::arg("dispatch_seconds"),
            py::arg("cache_capacity"),
            py::arg("cache_bandwidth")
        )
        .def_readonly("cache_capacity", &Machine::cache_capacity);
    py::class_<Policy>(m, "Policy")
        .def(
            py::init<double, double, double>(),
            py::arg("backward_work_ratio"),
            py::arg("backward_traffic_ratio"),
            py::arg("recurrent_l2_fraction")
        );
    py::class_<Trace>(m, "Trace")
        .def(
            py::init<
                Costs,
                double,
                double,
                std::size_t,
                Column,
                Column,
                Column,
                double,
                double,
                std::size_t,
                Column,
                double,
                double
            >(),
            py::arg("costs"),
            py::kw_only(),
            py::arg("minimum_io"),
            py::arg("unfused_bytes"),
            py::arg("kernels"),
            py::arg("serial_steps"),
            py::arg("backward_ratios"),
            py::arg("cache_hits"),
            py::arg("parameter_bytes"),
            py::arg("peak_activation_bytes"),
            py::arg("max_reuse"),
            py::arg("parameter_reads"),
            py::arg("weight_scale"),
            py::arg("activation_scale")
        );
    py::class_<Estimate>(m, "Estimate")
        .def_readonly("work", &Estimate::work)
        .def_readonly("fused_bytes", &Estimate::fused_bytes)
        .def_readonly("unfused_bytes", &Estimate::unfused_bytes)
        .def_readonly("minimum_io", &Estimate::minimum_io)
        .def_readonly("repeated_bytes", &Estimate::repeated_bytes)
        .def_readonly("intensity", &Estimate::intensity)
        .def_readonly("compute", &Estimate::compute)
        .def_readonly("memory", &Estimate::memory)
        .def_readonly("serial", &Estimate::serial)
        .def_readonly("forward", &Estimate::forward)
        .def_readonly("train", &Estimate::train)
        .def_readonly("floor", &Estimate::floor)
        .def_readonly("unfused", &Estimate::unfused)
        .def_readonly("eager", &Estimate::eager)
        .def_readonly("cached_forward", &Estimate::cached_forward)
        .def_readonly("cached_floor", &Estimate::cached_floor)
        .def_readonly("working_set", &Estimate::working_set)
        .def_readonly("resident", &Estimate::resident)
        .def_readonly("binding", &Estimate::binding)
        .def_readonly("scaled_costs", &Estimate::scaled_costs);
    m.def(
        "evaluate",
        &evaluate,
        py::arg("trace"),
        py::arg("machine"),
        py::arg("policy"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "evaluate_phase",
        &evaluate_phase,
        py::arg("costs"),
        py::arg("machine"),
        py::arg("policy"),
        py::arg("minimum_io"),
        py::arg("parameters"),
        py::arg("input_output"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
