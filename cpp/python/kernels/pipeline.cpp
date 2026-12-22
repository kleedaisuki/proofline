#include "proofline/pipeline.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_pipeline(py::module_& m) {
    m.def("max_intersections", &pipeline::max_intersections);
    m.def("stable_order", &pipeline::stable_order, py::call_guard<py::gil_scoped_release>());
    m.def(
        "allocate_bytes",
        &pipeline::allocate<std::uint64_t>,
        py::call_guard<py::gil_scoped_release>()
    );
    // Fraction and unbounded-int operators require the interpreter lock.
    m.def("allocate_exact", &pipeline::allocate<py::object>);
    m.def(
        "wave_cost",
        [](std::uint64_t rows,
           std::uint64_t columns,
           std::uint64_t batch,
           std::uint64_t tile_rows,
           std::uint64_t tile_columns,
           std::uint64_t units,
           double ideal_seconds,
           double efficiency_floor) {
            const pipeline::Wave result = pipeline::wave_cost(
                rows,
                columns,
                batch,
                tile_rows,
                tile_columns,
                units,
                ideal_seconds,
                efficiency_floor
            );
            return std::tuple(result.penalty, result.blocks, result.utilization);
        }
    );
}
} // namespace proofline::bindings
