#include <proofline/calibration.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_calibration(py::module_& m) {
    using namespace proofline::calibration;
    py::class_<Fit>(m, "Fit")
        .def_readonly("scale", &Fit::scale)
        .def_readonly("offset", &Fit::offset)
        .def_readonly("train_mape", &Fit::train_mape)
        .def_readonly("loo_mape", &Fit::loo_mape);
    py::class_<Scores>(m, "Scores")
        .def_readonly("raw_mape", &Scores::raw_mape)
        .def_readonly("median", &Scores::median)
        .def_readonly("affine", &Scores::affine);
    m.def(
        "cross_validate",
        [](const std::vector<std::pair<double, double>>& values,
           double scale_min,
           double scale_max,
           double affine_min,
           double affine_max) {
            std::vector<Sample> samples;
            samples.reserve(values.size());
            for (const auto& [predicted, observed] : values) {
                samples.push_back({predicted, observed});
            }
            return cross_validate(samples, {scale_min, scale_max, affine_min, affine_max});
        },
        py::arg("samples"),
        py::arg("scale_min"),
        py::arg("scale_max"),
        py::arg("affine_min"),
        py::arg("affine_max"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "classify",
        [](const std::vector<std::tuple<std::size_t, double, std::optional<double>>>& values) {
            std::vector<Candidate> points;
            points.reserve(values.size());
            for (const auto& [domain, latency, memory] : values) {
                points.push_back({domain, latency, memory});
            }
            Frontier result = classify(points);
            return std::pair(std::move(result.optimal), std::move(result.dominated));
        },
        py::arg("points"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
