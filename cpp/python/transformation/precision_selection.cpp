#include "proofline/transformation/precision_selection.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace transformation;
using Rating = std::pair<std::optional<double>, double>;
using Recipe = std::tuple<std::size_t, double, double, double>;
using Layer = std::pair<double, std::vector<Recipe>>;

RecipeSelection
select(const std::vector<Rating>& input, const std::vector<double>& budgets) {
    std::vector<RecipeRating> recipes;
    recipes.reserve(input.size());
    for (const Rating& row : input)
        recipes.emplace_back(row.first, row.second);
    return select_recipes(recipes, budgets);
}

PrecisionSession
start(
    const std::vector<Layer>& input,
    std::size_t recipe_count,
    const std::vector<double>& budgets,
    std::size_t buckets,
    double bandwidth,
    double cast_traffic_ratio,
    bool verify,
    bool tighten
) {
    std::vector<PrecisionLayer> layers;
    layers.reserve(input.size());
    for (const auto& [elements, rows] : input) {
        PrecisionLayer& layer = layers.emplace_back();
        layer.output_elements = elements;
        layer.options.reserve(rows.size());
        for (const Recipe& row : rows)
            layer.options.push_back(std::make_from_tuple<CalibratedRecipe>(row));
    }
    return PrecisionSession(
        std::move(layers),
        recipe_count,
        budgets,
        {buckets, bandwidth, cast_traffic_ratio, verify, tighten}
    );
}
} // namespace

void
bind_precision_selection(py::module_& m) {
    using namespace transformation;
    py::class_<RecipeSelection>(m, "RecipeSelection")
        .def_readonly("frontier", &RecipeSelection::frontier)
        .def_readonly("recommendations", &RecipeSelection::recommendations);
    m.def(
        "select_recipes",
        &select,
        py::arg("recipes"),
        py::arg("budgets"),
        py::call_guard<py::gil_scoped_release>()
    );
    py::class_<UniformPrecision>(m, "UniformPrecision")
        .def_readonly("recipe", &UniformPrecision::recipe)
        .def_readonly("latency_us", &UniformPrecision::latency_us)
        .def_readonly("predicted_error", &UniformPrecision::predicted_error)
        .def_readonly("effective_error", &UniformPrecision::effective_error)
        .def_readonly("trial", &UniformPrecision::trial);
    py::class_<BudgetAllocation>(m, "BudgetAllocation")
        .def_readonly("budget", &BudgetAllocation::budget)
        .def_readonly("best_uniform", &BudgetAllocation::best_uniform)
        .def_readonly("assignment", &BudgetAllocation::assignment)
        .def_readonly("latency_us", &BudgetAllocation::latency_us)
        .def_readonly("cast_us", &BudgetAllocation::cast_us)
        .def_readonly("predicted_error", &BudgetAllocation::predicted_error)
        .def_readonly("tighten_steps", &BudgetAllocation::tighten_steps)
        .def_readonly("feasible", &BudgetAllocation::feasible)
        .def_readonly("trial", &BudgetAllocation::trial);
    py::class_<PrecisionTrial>(m, "PrecisionTrial")
        .def_readonly("id", &PrecisionTrial::id)
        .def_readonly("assignment", &PrecisionTrial::assignment);
    py::class_<PrecisionSession>(m, "PrecisionSession")
        .def("pending", &PrecisionSession::pending)
        .def("observe", &PrecisionSession::observe, py::arg("trial"), py::arg("rms"))
        .def_property_readonly("uniforms", &PrecisionSession::uniforms)
        .def_property_readonly("allocations", &PrecisionSession::allocations);
    m.def(
        "start",
        &start,
        py::arg("layers"),
        py::arg("recipe_count"),
        py::arg("budgets"),
        py::arg("buckets"),
        py::arg("bandwidth"),
        py::arg("cast_traffic_ratio"),
        py::arg("verify"),
        py::arg("tighten"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
