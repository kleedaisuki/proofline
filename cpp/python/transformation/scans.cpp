#include "proofline/transformation/scans.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation::scans;

Cost
formulas(py::handle row) {
    using expression::Expression;
    return {
        row.attr("work").cast<Expression>(),
        row.attr("traffic").cast<Expression>(),
        row.attr("scratch").cast<Expression>(),
        row.attr("overhead_us").cast<Expression>()
    };
}

Search
compile_scan(py::dict rules, py::handle sequential, py::handle blelloch, py::handle chunked) {
    return {
        formulas(sequential),
        formulas(blelloch),
        formulas(chunked),
        rules["chunks"].cast<std::vector<std::uint64_t>>(),
        rules["state_tile_cap"].cast<double>(),
        rules["chunk_launches"].cast<double>(),
        rules["chunk_overhead_us"].cast<double>(),
        rules["scan_min_sync_us"].cast<double>(),
        rules["scan_sync_factor"].cast<double>()
    };
}
} // namespace

void
bind_scans(py::module_& m) {
    using namespace proofline::transformation::scans;
    py::class_<Chunk>(m, "Chunk")
        .def_readonly("size", &Chunk::size)
        .def_readonly("blocks", &Chunk::blocks)
        .def_readonly("work", &Chunk::work)
        .def_readonly("traffic", &Chunk::traffic)
        .def_readonly("scratch", &Chunk::scratch)
        .def_readonly("wall_us", &Chunk::wall_us)
        .def_readonly("feasible", &Chunk::feasible);
    py::class_<Alternative>(m, "Alternative")
        .def_readonly("depth", &Alternative::depth)
        .def_readonly("wall_us", &Alternative::wall_us)
        .def_readonly("feasible", &Alternative::feasible)
        .def_property_readonly("scheme", [](const Alternative& a) {
            return static_cast<int>(a.scheme);
        });
    py::class_<Selection>(m, "Selection")
        .def_readonly("chunks", &Selection::chunks)
        .def_readonly("preferred_chunk", &Selection::preferred_chunk)
        .def_readonly("alternatives", &Selection::alternatives)
        .def_readonly("winner", &Selection::winner);
    py::class_<Search>(m, "Search")
        .def(py::init(&compile_scan))
        .def(
            "plan",
            [](const Search& search,
               std::uint64_t batch,
               std::uint64_t length,
               std::uint64_t hidden,
               std::uint64_t state,
               double item,
               double throughput,
               double bandwidth,
               double shared,
               const kernels::LaunchTarget& target,
               const kernels::LaunchPolicy& policy) {
                return plan(
                    {batch, length, hidden, state, item},
                    {throughput, bandwidth, shared, target, policy},
                    search
                );
            },
            py::call_guard<py::gil_scoped_release>()
        );
    py::class_<CheckpointPlan>(m, "CheckpointPlan")
        .def_readonly("cuts", &CheckpointPlan::cuts)
        .def_readonly("winner", &CheckpointPlan::winner)
        .def_readonly("traffic_ratio", &CheckpointPlan::traffic_ratio)
        .def_readonly("time_ratio", &CheckpointPlan::time_ratio);
    m.def(
        "choose_checkpoint",
        [](const monoids::Reduction& reduction,
           const std::vector<monoids::Branch>& branches,
           const std::vector<monoids::Boundary>& boundaries,
           double throughput,
           double bandwidth,
           std::size_t reference) {
            return choose_checkpoint(
                reduction,
                branches,
                boundaries,
                throughput,
                bandwidth,
                reference
            );
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
