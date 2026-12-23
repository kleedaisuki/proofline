#pragma once

#include <cstdint>
#include <pybind11/pybind11.h>

namespace proofline::bindings {

// Raw traces carry (root, range, layout) and canonical traces carry
// (root, value number). Intern full signatures, never just their hash.
class ProjectionViews {
    using pyobject = pybind11::object;
    pybind11::dict entries_;
    pybind11::str key_{"input_root_sig"};

    static pyobject
    freeze(pybind11::handle value) {
        namespace py = pybind11;
        if (!py::isinstance<py::list>(value) && !py::isinstance<py::tuple>(value))
            return py::reinterpret_borrow<py::object>(value);
        const py::sequence parts = py::reinterpret_borrow<py::sequence>(value);
        py::tuple frozen(parts.size());
        for (std::size_t i = 0; i < parts.size(); ++i)
            frozen[i] = freeze(parts[i]);
        return frozen;
    }

public:
    std::uint64_t
    identify(const pybind11::dict& attrs) {
        if (!attrs.contains(key_) || attrs[key_].is_none())
            return 0;
        const pyobject signature = attrs[key_];
        try {
            return entries_.attr("setdefault")(signature, entries_.size() + 1)
                .cast<std::uint64_t>();
        } catch (pybind11::error_already_set& error) {
            if (!error.matches(PyExc_TypeError))
                throw;
            // JSON round trips replace tuple-valued layout fields with lists.
            return entries_.attr("setdefault")(freeze(signature), entries_.size() + 1)
                .cast<std::uint64_t>();
        }
    }
};
} // namespace proofline::bindings
