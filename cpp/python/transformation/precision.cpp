#include "proofline/precision.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using NodeRow = std::tuple<double, double, double, double, double, double, bool, bool>;
using FormatRow = std::tuple<double, double, double, double, double, double, double, bool>;
using RecipeRow = std::tuple<std::vector<double>, double, double>;
using LayerRow = std::vector<std::pair<double, double>>;

precision::Solutions
allocate(
    const std::vector<LayerRow>& rows,
    const std::vector<double>& budgets,
    std::size_t buckets
) {
    std::vector<precision::Layer> layers;
    layers.reserve(rows.size());
    for (const LayerRow& row : rows) {
        precision::Layer& layer = layers.emplace_back();
        layer.reserve(row.size());
        for (const auto& [error, latency] : row) {
            layer.push_back({error, latency});
        }
    }
    return precision::allocate(layers, budgets, buckets);
}

std::vector<precision::Estimate>
sweep(
    const std::vector<NodeRow>& rows,
    const std::vector<FormatRow>& specs,
    double activation_io,
    double parameters,
    double bandwidth,
    double step
) {
    std::vector<precision::Node> nodes;
    nodes.reserve(rows.size());
    for (const NodeRow& row : rows) {
        nodes.push_back(std::make_from_tuple<precision::Node>(row));
    }
    std::vector<precision::Format> formats;
    formats.reserve(specs.size());
    for (const FormatRow& spec : specs) {
        formats.push_back(std::make_from_tuple<precision::Format>(spec));
    }
    return precision::sweep(nodes, formats, activation_io, parameters, bandwidth, step);
}
} // namespace

void
bind_precision(py::module_& m) {
    using expression::Expression;
    using precision::CostModel;
    using precision::Estimate;
    using precision::Prediction;
    py::class_<Prediction>(m, "Prediction")
        .def_readonly("work", &Prediction::work)
        .def_readonly("traffic", &Prediction::traffic)
        .def_readonly("compute", &Prediction::compute)
        .def_readonly("memory", &Prediction::memory)
        .def_readonly("sfu", &Prediction::sfu)
        .def_readonly("serial", &Prediction::serial)
        .def_readonly("overhead", &Prediction::overhead)
        .def_readonly("total", &Prediction::total);
    py::class_<CostModel>(m, "CostModel")
        .def(
            py::init<Expression, Expression, Expression, Expression, Expression>(),
            py::arg("work"),
            py::arg("traffic"),
            py::arg("special"),
            py::arg("steps"),
            py::arg("throughput")
        )
        .def(
            "predict",
            [](const CostModel& model,
               const std::vector<RecipeRow>& rows,
               double bandwidth,
               double step) {
                std::vector<Prediction> result;
                result.reserve(rows.size());
                for (const auto& [inputs, sfu_rate, tax] : rows) {
                    result.push_back(model.predict(inputs, bandwidth, step, sfu_rate, tax));
                }
                return result;
            },
            py::arg("rows"),
            py::arg("bandwidth"),
            py::arg("step"),
            py::call_guard<py::gil_scoped_release>()
        );
    py::class_<Estimate>(m, "Estimate")
        .def_readonly("seconds", &Estimate::seconds)
        .def_readonly("floor", &Estimate::floor)
        .def_readonly("work", &Estimate::work)
        .def_readonly("traffic", &Estimate::traffic)
        .def_readonly("compute", &Estimate::compute)
        .def_readonly("memory", &Estimate::memory)
        .def_readonly("serial", &Estimate::serial)
        .def_readonly("guarded", &Estimate::guarded)
        .def_readonly("quantized", &Estimate::quantized);
    m.def(
        "allocate",
        &allocate,
        py::arg("layers"),
        py::arg("budgets"),
        py::arg("buckets"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "sweep",
        &sweep,
        py::arg("nodes"),
        py::arg("formats"),
        py::arg("activation_io"),
        py::arg("parameters"),
        py::arg("bandwidth"),
        py::arg("step"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
