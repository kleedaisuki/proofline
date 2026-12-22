#include "proofline/fusion.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace proofline::bindings {
void
bind_fusion(py::module_& m) {
    using namespace proofline::fusion;
    py::class_<Graph>(m, "Graph")
        .def(
            py::init<const Group&, const std::vector<Group>&>(),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "convex",
            [](const Graph& graph, const Group& group) { return graph.convex(group); },
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "quotient",
            [](const Graph& graph, const std::vector<Group>& groups) {
                return graph.quotient(groups);
            },
            py::call_guard<py::gil_scoped_release>()
        );
    py::class_<TileSpace>(m, "TileSpace")
        .def(py::init([](const std::vector<std::array<std::uint32_t, 3>>& rows) {
            std::vector<Tile> candidates;
            candidates.reserve(rows.size());
            for (const auto& [r, c, t] : rows)
                candidates.push_back({r, c, t});
            return TileSpace(std::move(candidates));
        }))
        .def(
            "allocate",
            [](const TileSpace& space,
               const std::array<double, 8>& params,
               double max_rows,
               const std::vector<double>& budgets,
               double file,
               double limit) {
                const auto& [r, c, a, rl, cl, w, o, min] = params;
                const auto [tile, smem, regs, feasible] =
                    space.allocate({r, c, a, rl, cl, w, o, min}, max_rows, budgets, file, limit);
                return std::make_tuple(tile.rows, tile.columns, tile.threads, smem, regs, feasible);
            },
            py::call_guard<py::gil_scoped_release>()
        );

    py::class_<Timing>(m, "Timing")
        .def_readonly("serialized", &Timing::serialized)
        .def_readonly("parallel", &Timing::parallel)
        .def_readonly("traffic", &Timing::traffic)
        .def_readonly("makespan", &Timing::makespan);
    using Cost = std::array<double, 5>;
    m.def(
        "timeline",
        [](const std::vector<std::tuple<Cost, Cost, bool>>& rows,
           const std::vector<Edge>& edges,
           const Work& rates) {
            const auto job = [](const Cost& c) { return Job{c[0], {c[1], c[2], c[3], c[4]}}; };
            std::vector<Comparison> jobs;
            jobs.reserve(rows.size());
            for (const auto& [base, candidate, serial] : rows)
                jobs.push_back({job(base), job(candidate), serial});
            const auto result = timeline(jobs, edges, rates);
            return std::pair{result[0], result[1]};
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
