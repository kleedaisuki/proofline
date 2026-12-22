#include "proofline/pareto.hpp"
#include <algorithm>
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

namespace proofline::bindings {
namespace py = pybind11;

namespace {

struct Matrix {
    std::vector<double> data;
    std::size_t width = 0;
};

Matrix
unpack(const py::sequence& rows, std::size_t tolerance_size) {
    Matrix matrix;
    // Take one contiguous snapshot before releasing the GIL, including for
    // mutable exporters. NumPy itself is not a dependency.
    if (py::isinstance<py::buffer>(rows)) {
        const py::buffer_info info = py::reinterpret_borrow<py::buffer>(rows).request();
        if (info.ndim != 2)
            throw py::value_error("Pareto rows must be two-dimensional");
        if (info.item_type_is_equivalent_to<double>()
            && info.strides[1] == info.itemsize
            && info.strides[0] == info.itemsize * info.shape[1]) {
            matrix.width = static_cast<std::size_t>(info.shape[1]);
            matrix.data.resize(static_cast<std::size_t>(info.size));
            if (!matrix.data.empty())
                std::memcpy(matrix.data.data(), info.ptr, matrix.data.size() * sizeof(double));
            return matrix;
        }
    }
    const std::size_t count = rows.size();
    if (count == 0) {
        matrix.width = std::max<std::size_t>(1, tolerance_size);
        return matrix;
    }
    for (const py::handle row : rows) {
        if (!py::isinstance<py::sequence>(row) || py::isinstance<py::str>(row))
            throw py::value_error("Pareto rows must be numeric sequences");
        const py::sequence values = py::reinterpret_borrow<py::sequence>(row);
        if (values.empty())
            throw py::value_error("Pareto rows must have positive width");
        if (matrix.width == 0) {
            matrix.width = values.size();
            matrix.data.reserve(count * matrix.width);
        }
        if (matrix.width != values.size())
            throw py::value_error("Pareto rows must have the same number of columns");
        for (const py::handle item : values) {
            try {
                matrix.data.push_back(py::cast<double>(item));
            } catch (const py::cast_error&) {
                throw py::type_error(
                    "Expected number in Pareto row "
                    + std::to_string(matrix.data.size() / matrix.width)
                    + ", column "
                    + std::to_string(matrix.data.size() % matrix.width)
                );
            }
        }
    }
    return matrix;
}

} // namespace

void
bind_pareto(py::module_& m) {
    m.def(
        "frontier",
        [](const py::sequence& rows, const std::vector<double>& tolerance) {
            const Matrix matrix = unpack(rows, tolerance.size());
            py::gil_scoped_release release;
            return pareto::frontier(matrix.data, matrix.width, tolerance);
        },
        py::arg("rows"),
        py::arg("tolerance") = py::tuple(),
        "Indices of undominated rows in input order. Minimize each column with optional absolute "
        "tolerances."
    );
}
} // namespace proofline::bindings
