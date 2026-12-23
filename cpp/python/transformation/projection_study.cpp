#include "proofline/transformation/projection_study.hpp"
#include "wide_arithmetic.hpp"

#include <pybind11/stl.h>

namespace proofline::bindings {
namespace {
using namespace transformation::projection;

template <class Integer>
py::tuple
expose(Result<Integer> result) {
    py::list certificates;
    for (auto& witness : result.certificates)
        certificates.append(
            py::make_tuple(witness.primal, witness.dual, witness.objective, witness.denominator)
        );
    return py::make_tuple(std::move(result.study), certificates);
}

py::tuple
solve(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    const std::string& atomic,
    const discovery::Machine& machine,
    const std::array<double, 3>& capacities,
    std::size_t pivots,
    std::size_t fill,
    std::size_t balance,
    double tolerance,
    std::optional<std::size_t> exact_operand_limit
) {
    const Problem input{operands, output, dimensions, atomic};
    const Target target{machine, capacities};
    const Search policy{pivots, fill, balance, tolerance, exact_operand_limit};
    try {
        return expose([&] {
            py::gil_scoped_release release;
            return analyze(input, target, policy);
        }());
    } catch (const std::overflow_error&) {
        return expose(analyze<WideArithmetic>(input, target, policy));
    }
}
} // namespace

void
bind_projection_study(py::module_& m) {
    using namespace transformation::projection;
    py::class_<Level>(m, "Level")
        .def_readonly("bytes", &Level::bytes)
        .def_readonly("words", &Level::words)
        .def_readonly("minimum_io", &Level::minimum_io)
        .def_readonly("objective", &Level::objective)
        .def_readonly("atomic_exceeds", &Level::atomic_exceeds)
        .def_readonly("tiles", &Level::tiles);
    py::class_<Study>(m, "Study")
        .def_readonly("free_axes", &Study::free_axes)
        .def_readonly("levels", &Study::levels)
        .def_readonly("projections", &Study::projections)
        .def_readonly("compulsory", &Study::compulsory)
        .def_readonly("work", &Study::work)
        .def_readonly("compute_seconds", &Study::compute_seconds)
        .def_readonly("memory_seconds", &Study::memory_seconds)
        .def_readonly("floor_seconds", &Study::floor_seconds)
        .def_readonly("paths", &Study::paths)
        .def_property_readonly("binding", [](const Study& result) {
            switch (result.binding) {
            case Binding::Launch:
                return "launch_floor";
            case Binding::Memory:
                return "l2_to_hbm";
            default:
                return "compute";
            }
        });
    m.def("analyze", &solve);
}
} // namespace proofline::bindings
