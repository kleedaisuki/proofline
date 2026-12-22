#include <proofline/liveness.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_liveness(py::module_& m) {
    using namespace proofline::liveness;
    using Row = std::tuple<graph::Id, std::vector<graph::Id>, double, bool, bool>;
    m.def(
        "peak_live",
        [](std::vector<Row>& rows, double inputs, double parameters, double outputs) {
            std::vector<Allocation> nodes;
            nodes.reserve(rows.size());
            for (auto& [id, parents, bytes, consumes, retained] : rows) {
                nodes.push_back({id, std::move(parents), bytes, consumes, retained});
            }
            const Peak peak = peak_live(nodes, {inputs, parameters, outputs});
            return std::pair{peak.bytes, peak.node};
        },
        py::arg("nodes"),
        py::arg("inputs"),
        py::arg("parameters"),
        py::arg("outputs"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
