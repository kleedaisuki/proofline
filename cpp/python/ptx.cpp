#include "proofline/ptx.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_ptx(py::module_& m) {
    using namespace proofline::ptx;
    py::class_<ControlFlow>(m, "ControlFlow")
        .def_readonly("immediate", &ControlFlow::immediate)
        .def_readonly("post_immediate", &ControlFlow::post_immediate)
        .def_readonly("preorder", &ControlFlow::preorder)
        .def("dominates", &ControlFlow::dominates, py::arg("ancestor"), py::arg("vertex"))
        .def(
            "guarded_by",
            [](const ControlFlow& flow, Block u, Block v) {
                const auto children = flow.guarded_by(u, v);
                return Blocks(children.begin(), children.end());
            },
            py::arg("source"),
            py::arg("target")
        )
        .def_property_readonly("loops", [](const ControlFlow& flow) {
            py::list loops;
            for (const Loop& loop : flow.loops) {
                py::dict item;
                item["header"] = loop.headers.front();
                item["headers"] = loop.headers;
                item["blocks"] = loop.blocks;
                item["latches"] = loop.latches;
                item["is_irreducible"] = loop.irreducible;
                loops.append(item);
            }
            return loops;
        });
    m.def(
        "analyze_cfg",
        &analyze_cfg,
        py::arg("successors"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "event_ranks",
        [](std::size_t count, const std::vector<Edge>& edges) {
            Ranks ranks = event_ranks(count, edges);
            return std::pair{std::move(ranks.levels), ranks.cycle_node};
        },
        py::arg("count"),
        py::arg("edges"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
