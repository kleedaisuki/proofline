#include "proofline/parity.hpp"
#include "contiguous_doubles.hpp"

namespace proofline::bindings {
namespace py = pybind11;

void
bind_parity(py::module_& m) {
    using parity::Result;
    py::class_<Result>(m, "Result")
        .def_readonly("finite_inputs", &Result::finite_inputs)
        .def_readonly("close", &Result::close)
        .def_readonly("max_absolute", &Result::max_absolute)
        .def_readonly("max_relative", &Result::max_relative)
        .def_readonly("max_normalized", &Result::max_normalized);
    m.def(
        "compare",
        [](const py::buffer& reference,
           const py::buffer& candidate,
           double rtol,
           double atol,
           double relative_floor) {
            const py::buffer_info ref = reference.request();
            const py::buffer_info cand = candidate.request();
            const std::span<const double> r = contiguous_doubles(ref);
            const std::span<const double> c = contiguous_doubles(cand);
            const py::gil_scoped_release release;
            return parity::compare(r, c, {rtol, atol, relative_floor});
        },
        py::arg("reference"),
        py::arg("candidate"),
        py::arg("rtol"),
        py::arg("atol"),
        py::arg("relative_floor")
    );
}
} // namespace proofline::bindings
