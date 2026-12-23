#include <proofline/evidence/residual.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_residual(py::module_& m) {
    using namespace proofline::evidence;
    py::class_<ResidualModel>(m, "ResidualModel")
        .def_readonly("fit", &ResidualModel::fit)
        .def_readonly("raw_mape", &ResidualModel::raw_mape)
        .def_readonly("sample_count", &ResidualModel::sample_count)
        .def_readonly("predicted_range_us", &ResidualModel::predicted_range_us)
        .def_property_readonly(
            "mode",
            [](const ResidualModel& model) {
                switch (model.mode) {
                case ResidualMode::Affine:
                    return "affine";
                case ResidualMode::MedianScale:
                    return "median_scale";
                default:
                    return "identity";
                }
            }
        )
        .def("predict_us", &ResidualModel::predict_us, py::arg("raw_us"));
    m.def(
        "fit_residual",
        [](const std::vector<std::pair<double, double>>& values,
           double scale_min,
           double scale_max,
           double affine_min,
           double affine_max,
           double min_fit_gain_pct,
           double min_loo_gain_pct) {
            std::vector<calibration::Sample> samples;
            samples.reserve(values.size());
            for (const auto& [predicted, observed] : values)
                samples.push_back({predicted, observed});
            return fit_residual(
                samples,
                {{scale_min, scale_max, affine_min, affine_max}, min_fit_gain_pct, min_loo_gain_pct}
            );
        },
        py::arg("samples"),
        py::arg("scale_min"),
        py::arg("scale_max"),
        py::arg("affine_min"),
        py::arg("affine_max"),
        py::arg("min_fit_gain_pct"),
        py::arg("min_loo_gain_pct"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
