#include "proofline/transformation/layout_study.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace transformation::layouts;
using Footprint = std::tuple<Bytes, Bytes, double, double>;

Footprint
pack(const layout::Footprint& item) {
    return {item.sectors, item.ideal, item.utilization, item.amplification};
}

struct Snapshot {
    const Target& target;
    const py::function& wide;

    // Host keys retain exact equality across symbolic and machine-sized
    // operands. Only out-of-range views need the host's arbitrary precision.
    Operand
    describe(const py::tuple& row, Access* access = nullptr) const {
        if (row.size() != 8)
            throw py::value_error("Expected a complete layout operand");
        Operand result;
        result.shape = row[0].cast<std::optional<std::size_t>>();
        result.strides = row[1].cast<std::optional<std::size_t>>();
        if (!row[2].is_none())
            result.rank = py::len(row[2]);
        result.element = row[4].cast<std::optional<std::int64_t>>();
        using Dims = std::optional<std::vector<std::int64_t>>;
        layout::View view;
        try {
            view = {
                row[2].cast<Dims>(),
                row[3].cast<Dims>(),
                result.element,
                row[5].cast<std::optional<std::int64_t>>(),
                row[6].cast<bool>(),
                row[7].cast<bool>()
            };
            result.order = layout::classify(view);
        } catch (const py::cast_error&) {
            const py::tuple reduced = wide(row);
            result.order = reduced[0].cast<std::string>();
            view = {
                reduced[1].cast<Dims>(),
                reduced[2].cast<Dims>(),
                result.element,
                reduced[3].cast<std::optional<std::int64_t>>()
            };
        }
        if (access)
            *access = inspect(view, result, target);
        return result;
    }

    Node
    read(const py::tuple& row) const {
        if (row.size() != 15)
            throw py::value_error("Expected a complete layout operation");
        Node node{};
        node.id = row[0].cast<Id>();
        node.name = row[1].cast<std::string>();
        node.kind = row[2].cast<std::string>();
        node.parents = row[3].cast<Ids>();
        node.traffic = row[4].cast<double>();
        node.input = describe(row[5].cast<py::tuple>(), &node.access);
        if (!row[6].is_none())
            node.second = describe(row[6].cast<py::tuple>());
        node.output = describe(row[7].cast<py::tuple>());
        node.groups = row[8].cast<std::optional<std::int64_t>>();
        node.depthwise = row[9].cast<std::optional<bool>>();
        node.bhsd = row[10].cast<bool>();
        node.input_bytes = row[11].cast<std::optional<double>>();
        node.output_bytes = row[12].cast<std::optional<double>>();
        node.qkv = row[13].cast<Ids>();
        node.operands = row[14].cast<decltype(node.operands)>();
        return node;
    }
};

Study
study(const py::list& rows, const Target& target, const py::function& wide) {
    const Snapshot snapshot{target, wide};
    std::vector<Node> graph;
    graph.reserve(rows.size());
    for (const py::handle row : rows)
        graph.push_back(snapshot.read(row.cast<py::tuple>()));
    py::gil_scoped_release release;
    return analyze(graph, target);
}
} // namespace

void
bind_layout_study(py::module_& module) {
    using namespace transformation::layouts;
    py::class_<Target>(module, "Target")
        .def(py::init<double, double, Bytes, Bytes, Bytes, double, double>());
    py::enum_<Cause>(module, "Cause")
        .value("CONVERSION", Cause::Conversion)
        .value("CLONE_PRESERVED", Cause::ClonePreserved)
        .value("CLONE_UNKNOWN", Cause::CloneUnknown)
        .value("MATERIALIZATION", Cause::Materialization)
        .value("CHANNELS_FIRST", Cause::ChannelsFirst)
        .value("CLONE", Cause::Clone)
        .value("COPY", Cause::Copy);
    py::class_<Candidates>(module, "Candidates")
        .def_readonly("copies", &Candidates::copies)
        .def_readonly("bytes", &Candidates::bytes)
        .def_readonly("microseconds", &Candidates::microseconds);
    py::class_<ChannelsLast>(module, "ChannelsLast")
        .def_readonly("affected", &ChannelsLast::affected)
        .def_readonly("dense", &ChannelsLast::dense)
        .def_readonly("activation_bytes", &ChannelsLast::activation_bytes)
        .def_readonly("savings", &ChannelsLast::savings);
    py::class_<Attention>(module, "Attention")
        .def_readonly("affected", &Attention::affected)
        .def_readonly("unverified", &Attention::unverified)
        .def_readonly("savings", &Attention::savings);
    py::class_<Study>(module, "Study")
        .def_readonly("copy_bytes", &Study::copy_bytes)
        .def_readonly("copy_us", &Study::copy_us)
        .def_readonly("padding", &Study::padding)
        .def_readonly("channels_last", &Study::channels_last)
        .def_readonly("attention", &Study::attention)
        .def_property_readonly(
            "risks",
            [](const Study& s) {
                py::list result;
                for (const Risk& risk : s.risks)
                    result.append(py::make_tuple(risk.id, risk.producers, risk.consumers));
                return result;
            }
        )
        .def_property_readonly(
            "transfers",
            [](const Study& s) {
                py::list result;
                for (const Transfer& item : s.transfers)
                    result.append(
                        py::make_tuple(
                            item.id,
                            item.producers,
                            item.consumers,
                            item.cause,
                            item.source_order,
                            item.destination_order,
                            item.bytes,
                            item.microseconds
                        )
                    );
                return result;
            }
        )
        .def_property_readonly(
            "alignment",
            [](const Study& s) {
                py::list result;
                for (const VectorIssue& item : s.alignment)
                    result.append(
                        py::make_tuple(
                            item.id,
                            item.axis,
                            item.order,
                            item.vector.width,
                            item.vector.ideal,
                            item.vector.padding,
                            item.vector.tma
                        )
                    );
                return result;
            }
        )
        .def_property_readonly("hotspots", [](const Study& s) {
            py::list result;
            for (const Hotspot& item : s.hotspots)
                result.append(
                    py::make_tuple(
                        item.id,
                        item.order,
                        pack(item.current),
                        item.channels_last ? py::cast(pack(*item.channels_last)) : py::none()
                    )
                );
            return result;
        });
    module.def("analyze", &study);
}
} // namespace proofline::bindings
