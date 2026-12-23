#include "proofline/semantics/access.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_access(py::module_& m) {
    using semantics::TraceAccess;
    using Key = TraceAccess::Key;
    using Keys = std::vector<Key>;

    py::class_<TraceAccess>(m, "TraceAccess")
        .def(py::init<>())
        .def(
            "register_external",
            [](TraceAccess& access, const Keys& roots) { access.register_external(roots); }
        )
        .def(
            "resolve",
            [](const TraceAccess& access, const py::list& views) {
                // Assemble existing TensorInfo records in one crossing. Byte
                // counts stay as Python objects, including symbolic large sizes.
                py::list results;
                for (const py::handle view : views) {
                    const auto row = py::cast<py::tuple>(view);
                    if (row.size() != 4)
                        throw py::value_error("A view needs a root, byte count and two role flags");
                    const auto w = access.latest(row[0].cast<Key>());
                    results.append(
                        py::make_tuple(
                            row[0],
                            w ? py::cast(w->node) : py::none(),
                            w ? py::cast(w->stage) : py::none(),
                            row[1],
                            row[2],
                            row[3]
                        )
                    );
                }
                return results;
            }
        )
        .def(
            "record",
            [](TraceAccess& access, Key node, Key stage, const Keys& reads, const Keys& writes) {
                return access.record({node, stage}, reads, writes);
            }
        )
        .def("external_mutations", &TraceAccess::external_mutations);
}
} // namespace proofline::bindings
