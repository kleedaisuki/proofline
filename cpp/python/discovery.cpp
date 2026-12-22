#include "proofline/discovery.hpp"
#include "proofline/projection_lp.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
struct WideArithmetic {
    using Int = py::int_;

    static Int
    determinant(const Int& a, const Int& b, const Int& c, const Int& d) {
        return Int(a * b - c * d);
    }

    static Int
    divide(const Int& a, const Int& b) {
        PyObject* result = PyNumber_FloorDivide(a.ptr(), b.ptr());
        if (!result) {
            throw py::error_already_set();
        }
        return py::reinterpret_steal<Int>(result);
    }
};

py::object
solve_projection(
    std::size_t axes,
    const std::vector<std::vector<std::size_t>>& projections,
    const std::vector<std::int64_t>& capacities,
    std::size_t limit
) {
    try {
        auto result = [&] {
            py::gil_scoped_release release;
            return discovery::projection_lp(axes, projections, capacities, limit);
        }();
        return py::cast(std::move(result));
    } catch (const std::overflow_error&) {
        return py::cast(
            discovery::projection_lp<WideArithmetic>(axes, projections, capacities, limit)
        );
    }
}
} // namespace

void
bind_discovery(py::module_& m) {
    using namespace proofline::discovery;
    m.def(
        "projection_lp",
        &solve_projection,
        py::arg("axes"),
        py::arg("projections"),
        py::arg("capacities"),
        py::arg("limit")
    );
    py::class_<Machine>(m, "Machine")
        .def(
            py::init<double, double, double, double>(),
            py::arg("element_bytes"),
            py::arg("throughput"),
            py::arg("bandwidth"),
            py::arg("step_seconds")
        );
    py::class_<Cost>(m, "Cost")
        .def_readonly("work", &Cost::work)
        .def_readonly("traffic", &Cost::traffic)
        .def_readonly("wall_us", &Cost::wall_us);
    py::class_<Step>(m, "Step")
        .def_readonly("lhs", &Step::lhs)
        .def_readonly("rhs", &Step::rhs)
        .def_readonly("output", &Step::output)
        .def_readonly("cost", &Step::cost);
    py::class_<Path>(m, "Path")
        .def_readonly("steps", &Path::steps)
        .def_readonly("total", &Path::total)
        .def_readonly("intermediate_bytes", &Path::intermediate_bytes)
        .def_readonly("width", &Path::width);
    m.def(
        "contract",
        &contract,
        py::arg("operands"),
        py::arg("output"),
        py::arg("dimensions"),
        py::arg("machine"),
        py::arg("exact"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "balance_tiles",
        &balance_tiles,
        py::arg("tiles"),
        py::arg("limits"),
        py::arg("projections"),
        py::arg("budgets"),
        py::arg("fill_rounds"),
        py::arg("balance_rounds"),
        py::arg("tolerance"),
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
