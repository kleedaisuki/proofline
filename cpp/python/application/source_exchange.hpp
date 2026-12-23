#pragma once

#include "application/source_locations.hpp"
#include "proofline/semantics/semantic_program.hpp"

namespace proofline::bindings::source {

namespace py = pybind11;

// Report rows have fixed, distinct keys. Insert them directly rather than
// preparing a Python call and checking all earlier keyword names for each
// field. PyDict_SetItemString also shares the key objects between rows.
template <class... Fields>
[[nodiscard]] py::dict
record(const Fields&... fields) {
    py::dict result;
    const auto put = [&](const py::arg_v& field) {
        if (!field.value)
            throw py::cast_error(field.name);
        if (PyDict_SetItemString(result.ptr(), field.name, field.value.ptr()) < 0)
            throw py::error_already_set();
    };
    (put(fields), ...);
    return result;
}

py::dict value_type(const semantics::ValueType&);
semantics::ValueType read_type(py::handle);
py::dict block(const semantics::Block&, const Locations&);
py::dict term(const semantics::Term&, const Locations&);
py::dict program(const semantics::Program&, const Locations&);
semantics::Program read_program(py::dict);
semantics::Program read_spec(py::dict);
semantics::Program read_trace(py::object);

} // namespace proofline::bindings::source
