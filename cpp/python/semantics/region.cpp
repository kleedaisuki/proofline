#include "semantics/capture.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>
#include <utility>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_region(py::module_& m) {
    using namespace proofline::semantics;
    py::enum_<Effect>(m, "Effect")
        .value("PURE", Effect::Pure)
        .value("WRITE", Effect::Write)
        .value("RANDOM", Effect::Random)
        .value("STATE", Effect::State)
        .value("HOST", Effect::Host)
        .value("OPAQUE", Effect::Opaque);
    using Row = std::tuple<
        Id,
        std::string,
        std::vector<Id>,
        Effect,
        std::optional<Id>,
        std::optional<Id>,
        std::string,
        std::optional<std::vector<Id>>,
        std::string,
        std::vector<Id>
    >;
    py::class_<Operation>(m, "Operation")
        .def_readonly("id", &Operation::id)
        .def_readonly("name", &Operation::name)
        .def_readonly("inputs", &Operation::inputs)
        .def_readonly("input_versions", &Operation::input_versions)
        .def_readonly("parents", &Operation::parents)
        .def_readonly("users", &Operation::users)
        .def_readonly("uses", &Operation::uses)
        .def_readonly("observable", &Operation::observable)
        .def_readonly("barrier", &Operation::barrier)
        .def_readonly("effect", &Operation::effect)
        .def_readonly("storage", &Operation::storage)
        .def_readonly("version", &Operation::version)
        .def_readonly("shape", &Operation::shape)
        .def_readonly("dtype", &Operation::dtype)
        .def_readonly("origin", &Operation::origin);
    py::class_<Region>(m, "Region")
        .def(
            py::init([](py::sequence rows,
                        std::vector<Id> outputs,
                        std::vector<std::string> assumptions) {
                // Capture all typed FX records in one crossing. Avoid constructing
                // one bound C++ object per instruction only to copy it back.
                std::vector<Instruction> instructions;
                instructions.reserve(rows.size());
                for (const py::handle row : rows)
                    instructions.push_back(std::make_from_tuple<Instruction>(py::cast<Row>(row)));
                py::gil_scoped_release release;
                return Region(std::move(instructions), std::move(outputs), std::move(assumptions));
            }),
            py::arg("instructions"),
            py::arg("outputs"),
            py::arg("assumptions") = std::vector<std::string>{}
        )
        .def("at", &Region::at, py::return_value_policy::reference_internal)
        .def("live", &Region::live, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly(
            "operations",
            [](const Region& region) {
                const auto operations = region.operations();
                return std::vector<Operation>(operations.begin(), operations.end());
            }
        )
        .def_property_readonly(
            "outputs",
            [](const Region& region) {
                const auto outputs = region.outputs();
                return std::vector<Id>(outputs.begin(), outputs.end());
            }
        )
        .def_property_readonly("assumptions", [](const Region& region) {
            const auto assumptions = region.assumptions();
            return std::vector<std::string>(assumptions.begin(), assumptions.end());
        });
    m.def(
        "capture_nodes",
        [fields = CaptureFields{}](
            py::sequence nodes,
            std::optional<std::vector<Id>> outputs,
            std::vector<Id> mutations,
            std::vector<std::string> assumptions,
            bool slice
        ) {
            std::vector<Instruction> instructions;
            instructions.reserve(nodes.size());
            for (const py::handle node : nodes)
                instructions.push_back(
                    fields.read(node, node.attr(fields.attrs).cast<py::dict>(), outputs)
                );
            py::gil_scoped_release release;
            return prepare_region(
                {std::move(instructions),
                 std::move(outputs),
                 std::move(mutations),
                 std::move(assumptions),
                 slice}
            );
        },
        py::arg("nodes"),
        py::arg("outputs"),
        py::arg("mutations") = std::vector<Id>{},
        py::arg("assumptions") = std::vector<std::string>{},
        py::arg("slice") = true
    );
}
} // namespace proofline::bindings
