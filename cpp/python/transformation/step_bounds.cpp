#include "proofline/transformation/step_bounds.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_step_bounds(py::module_& m) {
    using namespace proofline::transformation;
    py::class_<Duration>(m, "Duration")
        .def(py::init<std::optional<double>, bool>(), py::arg("us"), py::arg("raw"))
        .def_readonly("us", &Duration::us)
        .def_readonly("raw", &Duration::raw);
    py::class_<PhaseTotals>(m, "PhaseTotals")
        .def(
            py::init<
                Duration,
                std::optional<double>,
                std::optional<double>,
                std::optional<double>
            >(),
            py::arg("fused"),
            py::arg("unfused_us"),
            py::arg("fused_mb"),
            py::arg("unfused_mb")
        )
        .def_readonly("fused", &PhaseTotals::fused)
        .def_readonly("unfused_us", &PhaseTotals::unfused_us)
        .def_readonly("fused_mb", &PhaseTotals::fused_mb)
        .def_readonly("unfused_mb", &PhaseTotals::unfused_mb);
    py::class_<BackwardSchedule>(m, "BackwardSchedule")
        .def(
            py::init<
                Duration,
                Duration,
                Duration,
                Duration,
                std::size_t,
                std::size_t,
                std::optional<double>,
                std::optional<double>,
                std::optional<double>,
                bool
            >(),
            py::arg("overlapped"),
            py::arg("serial"),
            py::arg("dx"),
            py::arg("dw"),
            py::arg("kernels"),
            py::arg("displayed_kernels"),
            py::arg("longest_us"),
            py::arg("longest_raw_us"),
            py::arg("sum_us"),
            py::arg("explicit_zero")
        )
        .def_readonly("overlapped", &BackwardSchedule::overlapped)
        .def_readonly("serial", &BackwardSchedule::serial)
        .def_readonly("dx", &BackwardSchedule::dx)
        .def_readonly("dw", &BackwardSchedule::dw)
        .def_readonly("kernels", &BackwardSchedule::kernels)
        .def_readonly("displayed_kernels", &BackwardSchedule::displayed_kernels)
        .def_readonly("longest_us", &BackwardSchedule::longest_us)
        .def_readonly("longest_raw_us", &BackwardSchedule::longest_raw_us)
        .def_readonly("sum_us", &BackwardSchedule::sum_us)
        .def_readonly("explicit_zero", &BackwardSchedule::explicit_zero);
    py::class_<StepBounds>(m, "StepBounds")
        .def(
            py::init<bool, PhaseTotals, PhaseTotals, BackwardSchedule, bool, bool>(),
            py::arg("has_work"),
            py::arg("forward"),
            py::arg("step"),
            py::arg("backward"),
            py::arg("declared_unfused_time"),
            py::arg("declared_unfused_traffic")
        )
        .def_readonly("has_work", &StepBounds::has_work)
        .def_readonly("forward", &StepBounds::forward)
        .def_readonly("step", &StepBounds::step)
        .def_readonly("backward", &StepBounds::backward)
        .def_readonly("declared_unfused_time", &StepBounds::declared_unfused_time)
        .def_readonly("declared_unfused_traffic", &StepBounds::declared_unfused_traffic);
    py::class_<StepViolation>(m, "StepViolation")
        .def_readonly("code", &StepViolation::code)
        .def_readonly("actual", &StepViolation::actual)
        .def_readonly("required", &StepViolation::required);
    m.def("verify_step_bounds", &verify_step_bounds);
}
} // namespace proofline::bindings
