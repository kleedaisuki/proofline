#include "proofline/kernels/portfolio.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using CandidateRow = std::tuple<
    std::string,
    double,
    double,
    occupancy::Count,
    std::optional<occupancy::Count>,
    bool,
    bool,
    bool
>;
using RecipeRow = std::tuple<std::string, double, std::optional<double>, bool>;

template <typename Record, typename Row>
std::vector<Record>
decode(std::vector<Row>& rows) {
    std::vector<Record> records;
    records.reserve(rows.size());
    for (Row& row : rows)
        records.emplace_back(std::make_from_tuple<Record>(std::move(row)));
    return records;
}
} // namespace

void
bind_portfolio(py::module_& m) {
    using namespace kernels::portfolio;
    py::enum_<Rejection>(m, "Rejection")
        .value("SYNTAX", Rejection::Syntax)
        .value("SHARED_MEMORY", Rejection::SharedMemory)
        .value("REGISTERS", Rejection::Registers)
        .value("STABILITY", Rejection::Stability)
        .value("RESIDENCY", Rejection::Residency)
        .value("DUPLICATE", Rejection::Duplicate)
        .value("OUTSIDE_BUDGET", Rejection::OutsideBudget);
    m.def(
        "select",
        [](const occupancy::Limits& limits, std::vector<CandidateRow> rows, std::size_t budget) {
            Selection selection = select(limits, decode<Candidate>(rows), budget);
            std::vector<std::optional<double>> occupancy;
            std::vector<std::pair<std::size_t, std::vector<Rejection>>> rejected;
            occupancy.reserve(rows.size());
            rejected.reserve(selection.rejected.size());
            for (const Assessment& assessment : selection.assessments)
                occupancy.push_back(assessment.occupancy_pct);
            for (const std::size_t index : selection.rejected)
                rejected.emplace_back(index, std::move(selection.assessments[index].reasons));
            return std::make_tuple(
                std::move(selection.retained),
                std::move(rejected),
                std::move(occupancy)
            );
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "alternate",
        [](std::vector<RecipeRow> rows, const std::optional<std::string>& primary, double budget) {
            return alternate(decode<Recipe>(rows), primary, budget);
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
