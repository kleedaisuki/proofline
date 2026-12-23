#include "proofline/kernels/resource_wall.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;
using Stage = std::pair<py::object, py::object>;
using Claim =
    std::tuple<std::optional<py::object>, std::optional<py::object>, fusion::Group, bool, bool>;
using Wall = ResourceWall<py::object>;

Wall
assess(
    const std::vector<fusion::Group>& parents,
    const std::vector<Stage>& stages,
    const std::vector<Claim>& claims,
    bool substitute,
    bool infeasible,
    bool supported,
    py::object scheduler,
    py::object tax,
    py::object bytes,
    py::object registers
) {
    // All host quantities are Fraction bytes or unbounded integer registers.
    // Object arithmetic must retain the GIL, as in exact pipeline allocation.
    ResourceRequest<py::object> request{
        parents,
        {},
        {},
        substitute,
        infeasible,
        supported,
        scheduler,
        tax,
        bytes,
        registers
    };
    request.stages.reserve(stages.size());
    for (const auto& [size, regs] : stages)
        request.stages.push_back({size, regs});
    request.claims.reserve(claims.size());
    for (const auto& [size, regs, ids, bad, invalid] : claims)
        request.claims.push_back({size, regs, ids, bad, invalid});
    return assess_wall(request, py::object(py::int_(0)));
}
} // namespace

void
bind_resource_wall(py::module_& m) {
    py::class_<Wall>(m, "Wall")
        .def_readonly("bytes", &Wall::bytes)
        .def_readonly("registers", &Wall::registers)
        .def_readonly("stage_registers", &Wall::stage_registers)
        .def_readonly("dual_bytes", &Wall::dual_bytes)
        .def_readonly("dual_fits", &Wall::dual_fits)
        .def_readonly("memory_fits", &Wall::memory_fits)
        .def_readonly("registers_fit", &Wall::registers_fit)
        .def_readonly("infeasible_claim", &Wall::infeasible_claim)
        .def_readonly("verified", &Wall::verified)
        .def(
            "admit",
            [](const Wall& wall,
               const occupancy::Limits& limits,
               occupancy::Count threads,
               int gain_sign) {
                const auto admitted =
                    admit_wall(wall, limits, threads, gain_sign, [](const py::object& x) {
                        return x.attr("__ceil__")().cast<occupancy::Count>();
                    });
                return std::tuple{
                    admitted.resident_ctas,
                    admitted.occupancy_pct,
                    admitted.feasible
                };
            }
        )
        .def_property_readonly("basis", [](const Wall& result) {
            switch (result.basis) {
            case MemoryBasis::fused:
                return "unavailable_single_fused_blueprint_kernel";
            case MemoryBasis::verified:
                return "blueprint_top2_kernels";
            case MemoryBasis::supplemented:
                return "blueprint_plus_uncovered_heuristic";
            case MemoryBasis::partial:
                return "conservative_partial_blueprint_upper_bound";
            case MemoryBasis::heuristic:
                return "heuristic_top2_stages";
            }
            throw std::logic_error("unexpected resource basis");
        });
    m.def("assess", &assess);
}
} // namespace proofline::bindings
