#include "proofline/evidence.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using Row = std::tuple<double, double, std::size_t, bool>;

evidence::Timeline
summarize(const py::sequence& rows, evidence::Intervals windows) {
    std::vector<evidence::Event> events;
    events.reserve(rows.size());
    for (const py::handle row : rows) {
        const auto [start, end, label, selected] = row.cast<Row>();
        events.push_back({{start, end}, label, selected});
    }
    py::gil_scoped_release release;
    return evidence::summarize(events, std::move(windows));
}
} // namespace

void
bind_evidence(py::module_& module) {
    using evidence::Attribution;
    using evidence::Timeline;
    using Unlock = py::call_guard<py::gil_scoped_release>;

    module.def("merge_intervals", &evidence::merge_intervals, py::arg("intervals"), Unlock{});
    module.def("union_duration", &evidence::union_duration, py::arg("intervals"), Unlock{});
    module.def(
        "overlap_duration",
        &evidence::overlap_duration,
        py::arg("left"),
        py::arg("right"),
        Unlock{}
    );

    py::class_<Timeline>(module, "Timeline")
        .def_readonly("wall", &Timeline::wall)
        .def_readonly("busy", &Timeline::busy)
        .def_readonly("selected", &Timeline::selected)
        .def_readonly("overlap", &Timeline::overlap)
        .def_readonly("clipped", &Timeline::clipped)
        .def_readonly("windowed", &Timeline::windowed)
        .def_readonly("selected_indices", &Timeline::selected_indices)
        .def_property_readonly("groups", [](const Timeline& result) {
            py::list rows;
            for (const evidence::Group& group : result.groups) {
                rows.append(py::make_tuple(group.label, group.count, group.duration));
            }
            return rows;
        });
    module.def("summarize", &summarize, py::arg("events"), py::arg("windows"));

    py::class_<Attribution>(module, "Attribution")
        .def_readonly("floor", &Attribution::floor)
        .def_readonly("redundancy", &Attribution::redundancy)
        .def_readonly("residual", &Attribution::residual)
        .def_readonly("excess", &Attribution::excess);
    module.def(
        "attribute",
        &evidence::attribute,
        py::arg("measured"),
        py::arg("staged"),
        py::arg("canonical")
    );
}
} // namespace proofline::bindings
