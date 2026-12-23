#include "proofline/monoids.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace proofline::bindings {
void
bind_monoids(py::module_& m) {
    using namespace monoids;
    py::class_<Traffic>(m, "Traffic")
        .def_readonly("input_bytes", &Traffic::input_bytes)
        .def_readonly("output_bytes", &Traffic::output_bytes)
        .def_readonly("extra_bytes", &Traffic::extra_bytes)
        .def_readonly("intermediate_bytes", &Traffic::intermediate_bytes);
    m.def(
        "traffic",
        [](std::vector<std::vector<Axes>> inputs,
           Axes output,
           std::vector<Axes> intermediates,
           std::vector<std::size_t> consumers,
           const std::vector<Shape>& shapes,
           double width) {
            return evaluate(
                {std::move(inputs),
                 std::move(output),
                 std::move(intermediates),
                 std::move(consumers)},
                shapes,
                width
            );
        },
        py::call_guard<py::gil_scoped_release>()
    );
    py::class_<Cut>(m, "Cut")
        .def_readonly("traffic", &Cut::traffic)
        .def_readonly("replay_work", &Cut::replay_work)
        .def_readonly("memory_seconds", &Cut::memory_seconds)
        .def_readonly("compute_seconds", &Cut::compute_seconds)
        .def_readonly("seconds", &Cut::seconds);
    py::class_<Boundary>(m, "Boundary")
        .def(
            py::init<double, double, double, double, double, double>(),
            py::arg("input_moves"),
            py::arg("output_moves"),
            py::arg("intermediate_moves"),
            py::arg("summary_moves"),
            py::arg("work_passes"),
            py::arg("replay_passes")
        );
    py::class_<Branch>(m, "Branch")
        .def(
            py::init<double, double, double>(),
            py::arg("rows"),
            py::arg("accumulators"),
            py::arg("score_work")
        );
    py::class_<Reduction>(m, "Reduction")
        .def(
            py::init<double, double, double, double, double, double, double, double, double>(),
            py::arg("length"),
            py::arg("input_bytes"),
            py::arg("output_bytes"),
            py::arg("materialized_bytes"),
            py::arg("element_bytes"),
            py::arg("summary_bytes_per_row"),
            py::arg("accumulator_bytes"),
            py::arg("work_per_cell"),
            py::arg("work_per_accumulation")
        );
    m.def(
        "checkpoint_costs",
        [](const Reduction& reduction,
           const std::vector<Branch>& branches,
           const std::vector<Boundary>& boundaries,
           double throughput,
           double bandwidth) {
            return checkpoint_costs(reduction, branches, boundaries, throughput, bandwidth);
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
