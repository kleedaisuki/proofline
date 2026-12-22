#include "proofline/transformation/precision_noise.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_precision_noise(py::module_& m) {
    using namespace transformation;
    py::class_<PrecisionNoise>(m, "NoisePolicy")
        .def(
            py::init<
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >(),
            py::arg("reduction"),
            py::arg("accumulation_tile"),
            py::arg("outlier_ratio"),
            py::arg("crest"),
            py::arg("tensor_penalty"),
            py::arg("block_penalty"),
            py::arg("svd_tail_scale"),
            py::arg("svd_decay"),
            py::arg("envelope_min"),
            py::arg("envelope_max"),
            py::arg("envelope_scale")
        );
    py::class_<RecipeNoise>(m, "RecipeNoise")
        .def(
            py::init([](std::pair<double, bool> weight,
                        std::pair<double, bool> activation,
                        double block_size,
                        double scale_multiplier,
                        bool rotate,
                        double accumulator_roundoff,
                        double special_roundoff,
                        bool kv_only,
                        double amplification,
                        double sparse_rms,
                        std::optional<double> retained_rank_ratio,
                        std::optional<double> rounding_bound) {
                return RecipeNoise{
                    {weight.first, weight.second},
                    {activation.first, activation.second},
                    block_size,
                    scale_multiplier,
                    rotate,
                    accumulator_roundoff,
                    special_roundoff,
                    kv_only,
                    amplification,
                    sparse_rms,
                    retained_rank_ratio,
                    rounding_bound
                };
            }),
            py::arg("weight"),
            py::arg("activation"),
            py::arg("block_size"),
            py::arg("scale_multiplier"),
            py::arg("rotate"),
            py::arg("accumulator_roundoff"),
            py::arg("special_roundoff"),
            py::arg("kv_only"),
            py::arg("amplification"),
            py::arg("sparse_rms"),
            py::arg("retained_rank_ratio"),
            py::arg("rounding_bound")
        );
    py::class_<ErrorEstimate>(m, "ErrorEstimate")
        .def_readonly("rms", &ErrorEstimate::rms)
        .def_readonly("envelope", &ErrorEstimate::envelope);
    m.def(
        "estimate_noise",
        [](const PrecisionNoise& policy,
           const expression::Expression& variance,
           const std::vector<RecipeNoise>& recipes) {
            return estimate_noise(policy, variance, recipes);
        },
        py::arg("policy"),
        py::arg("variance"),
        py::arg("recipes"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
