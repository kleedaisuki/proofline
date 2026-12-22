#include "proofline/dependencies.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>
#include <utility>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using dependencies::Registers;
using Row = std::tuple<Registers, Registers, bool, bool, bool, std::optional<Registers>>;

py::tuple
analyze_block(const py::sequence& rows, std::size_t near_distance) {
    std::vector<dependencies::Instruction> block;
    block.reserve(py::len(rows));
    for (const py::handle row : rows) {
        auto [outputs, inputs, conditional, load, arithmetic, independent] = row.cast<Row>();
        block.push_back(
            {std::move(outputs),
             std::move(inputs),
             conditional,
             load,
             arithmetic,
             std::move(independent)}
        );
    }
    dependencies::BlockSummary result;
    {
        py::gil_scoped_release release;
        result = dependencies::analyze(block, near_distance);
    }
    return py::make_tuple(
        result.depth,
        result.arithmetic.length,
        result.arithmetic.last_register,
        result.reduction.length,
        result.reduction.last_register,
        std::move(result.near_loads),
        result.near_edges,
        result.closest_use
    );
}
} // namespace

void
bind_dependencies(py::module_& m) {
    m.def(
        "analyze",
        &analyze_block,
        py::arg("instructions"),
        py::arg("near_distance"),
        "Summarize one straight-line block of register definitions and uses."
    );
}
} // namespace proofline::bindings
