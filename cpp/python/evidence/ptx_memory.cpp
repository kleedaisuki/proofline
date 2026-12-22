#include <proofline/evidence/ptx_memory.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_ptx_memory(py::module_& module) {
    using namespace proofline::ptx;
    using OptionalId = std::optional<std::size_t>;
    py::enum_<MemoryOp>(module, "MemoryOp")
        .value("Load", MemoryOp::Load)
        .value("Store", MemoryOp::Store)
        .value("Atomic", MemoryOp::Atomic)
        .value("Barrier", MemoryOp::Barrier);
    py::enum_<MemoryEvent>(module, "MemoryEvent")
        .value("SameValue", MemoryEvent::SameValue)
        .value("Reduction", MemoryEvent::Reduction)
        .value("ThreadConflict", MemoryEvent::ThreadConflict)
        .value("RAW", MemoryEvent::Raw)
        .value("WAR", MemoryEvent::War)
        .value("WAW", MemoryEvent::Waw);
    py::class_<LaneFootprint>(module, "LaneFootprint")
        .def(py::init<const registers::LaneBits&, std::uint32_t, std::int32_t>());
    py::class_<MemoryTarget>(module, "MemoryTarget")
        .def(
            py::init<SharedAccess, std::optional<std::int64_t>, std::optional<LaneFootprint>>(),
            py::arg("region"),
            py::arg("stride"),
            py::arg("footprint") = py::none()
        );
    py::class_<MemorySite>(module, "MemorySite")
        .def(
            py::init<
                std::size_t,
                MemoryOp,
                std::vector<MemoryTarget>,
                std::size_t,
                bool,
                OptionalId,
                OptionalId,
                std::optional<std::string>,
                std::vector<std::pair<Block, bool>>
            >(),
            py::arg("instruction"),
            py::arg("op"),
            py::arg("targets"),
            py::arg("width"),
            py::arg("single_thread"),
            py::arg("issuer"),
            py::arg("stored_value"),
            py::arg("commutative_op"),
            py::arg("divergent_arms")
        );
    py::class_<LaneCollision>(module, "LaneCollision")
        .def_readonly("first_thread", &LaneCollision::first_thread)
        .def_readonly("second_thread", &LaneCollision::second_thread)
        .def_readonly("begin", &LaneCollision::begin)
        .def_readonly("end", &LaneCollision::end);
    py::class_<MemoryFinding>(module, "MemoryFinding")
        .def_readonly("event", &MemoryFinding::event)
        .def_readonly("instruction", &MemoryFinding::instruction)
        .def_readonly("previous", &MemoryFinding::previous)
        .def_readonly("phase", &MemoryFinding::phase)
        .def_readonly("collision", &MemoryFinding::collision);
    py::class_<MemoryReport>(module, "MemoryReport")
        .def_readonly("findings", &MemoryReport::findings)
        .def_readonly("steps", &MemoryReport::steps)
        .def_readonly("converged", &MemoryReport::converged);
    module.def(
        "check_shared_memory",
        [](const SiteProgram& program, const std::vector<MemorySite>& sites, std::size_t budget) {
            return check_shared_memory(program, sites, budget);
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
