#include <proofline/evidence/ptx_program.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_ptx_program(py::module_& module) {
    using namespace proofline::ptx;
    py::enum_<PollKind>(module, "PollKind")
        .value("OTHER", PollKind::Other)
        .value("WAIT", PollKind::Wait)
        .value("COPY", PollKind::Copy)
        .value("BRANCH", PollKind::Branch)
        .value("EXCLUDED", PollKind::Excluded);
    py::class_<PollSite>(module, "PollSite")
        .def(
            py::init<PollKind, std::string, std::string, bool, std::optional<Block>>(),
            py::arg("kind"),
            py::arg("destination") = "",
            py::arg("predicate") = "",
            py::arg("negated") = false,
            py::arg("target") = py::none()
        );
    py::class_<SiteProgram>(module, "SiteProgram")
        .def(
            py::init([](Adjacency successors, Blocks offsets) {
                py::gil_scoped_release release;
                return SiteProgram(std::move(successors), std::move(offsets));
            }),
            py::arg("successors"),
            py::arg("offsets")
        )
        .def_property_readonly(
            "flow",
            &SiteProgram::flow,
            py::return_value_policy::reference_internal
        )
        .def_property_readonly("exit", &SiteProgram::exit)
        .def_property_readonly("size", &SiteProgram::size)
        .def("block", &SiteProgram::block, py::arg("site"))
        .def(
            "wait_spins",
            [](const SiteProgram& program, const std::vector<PollSite>& code) {
                py::gil_scoped_release release;
                return program.wait_spins(code);
            },
            py::arg("code")
        );
}
} // namespace proofline::bindings
