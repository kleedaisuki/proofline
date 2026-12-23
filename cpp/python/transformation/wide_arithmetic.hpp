#pragma once
#include <pybind11/pybind11.h>

namespace proofline::bindings {
namespace py = pybind11;

struct WideArithmetic {
    static double
    ratio(const py::int_& a, const py::int_& b) {
        PyObject* result = PyNumber_TrueDivide(a.ptr(), b.ptr());
        if (!result)
            throw py::error_already_set();
        return py::reinterpret_steal<py::float_>(result);
    }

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
} // namespace proofline::bindings
