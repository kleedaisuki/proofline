#include "proofline/witness.hpp"
#include "contiguous_doubles.hpp"
#include "proofline/matching.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
witness::Result
compare(
    const py::buffer& reference,
    const py::buffer& candidate,
    bool complex_values,
    double rtol,
    double atol,
    double min_normal,
    std::size_t tail_rank,
    const py::function& refine
) {
    const py::buffer_info ref = reference.request();
    const py::buffer_info cand = candidate.request();
    const std::span<const double> a = contiguous_doubles(ref);
    const std::span<const double> b = contiguous_doubles(cand);
    const witness::Refine exact = [&refine](double r, double ri, double c, double ci) {
        const py::gil_scoped_acquire acquire;
        const auto [failed, absolute, relative, violation] =
            refine(r, ri, c, ci).cast<std::tuple<bool, double, double, double>>();
        return witness::Metrics{failed, absolute, relative, violation};
    };
    const py::gil_scoped_release release;
    return witness::compare(a, b, complex_values, {rtol, atol, min_normal}, tail_rank, exact);
}
} // namespace

void
bind_witness(py::module_& m) {
    using witness::Result;
    m.def(
        "match",
        &witness::match,
        py::arg("preferred"),
        py::arg("relaxed") = witness::Adjacency{},
        py::arg("left_first") = false,
        py::call_guard<py::gil_scoped_release>()
    );
    py::class_<Result>(m, "Result")
        .def_readonly("nan_count", &Result::nan_count)
        .def_readonly("inf_count", &Result::inf_count)
        .def_readonly("ref_nan_count", &Result::ref_nan_count)
        .def_readonly("ref_inf_count", &Result::ref_inf_count)
        .def_readonly("ref_finite_cand_nonfinite_count", &Result::ref_finite_cand_nonfinite_count)
        .def_readonly("nonfinite_mismatch_count", &Result::nonfinite_mismatch_count)
        .def_readonly("n_fail_finite", &Result::n_fail_finite)
        .def_readonly("underflow_flush_count", &Result::underflow_flush_count)
        .def_readonly("worst_index", &Result::worst_index)
        .def_readonly("max_abs_index", &Result::max_abs_index)
        .def_readonly("max_abs_diff", &Result::max_abs_diff)
        .def_readonly("max_rel_diff", &Result::max_rel_diff)
        .def_readonly("max_norm_violation", &Result::max_norm_violation)
        .def_readonly("median_abs_diff", &Result::median_abs_diff)
        .def_readonly("tail_abs_diff", &Result::tail_abs_diff)
        .def_readonly("worst_abs_diff", &Result::worst_abs_diff);
    m.def(
        "compare",
        &compare,
        py::arg("reference"),
        py::arg("candidate"),
        py::arg("complex_values"),
        py::arg("rtol"),
        py::arg("atol"),
        py::arg("min_normal"),
        py::arg("tail_rank"),
        py::arg("refine")
    );
}
} // namespace proofline::bindings
