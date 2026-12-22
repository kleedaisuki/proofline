#pragma once

#include "graph_adapter.hpp"
#include "proofline/performance/silicon.hpp"

namespace proofline::bindings::operation_adapter {
namespace py = pybind11;
using performance::Operation;
using performance::SiliconPolicy;
using performance::StagePolicy;
using performance::UnitMix;

struct Policy {
    StagePolicy fusion;
    SiliconPolicy hardware;
};

// Python allocates a fresh Unicode key for each char* lookup. A single
// binding-local key table lets every operation in the graph reuse it.
struct Fields {
    graph_adapter::Fields graph;
    py::str name{"name"}, kind{"kind"}, attrs{"attrs"};
    py::str units{"unit_flops"}, tensor{"tensor"}, alu{"alu"}, sfu{"sfu"};
    py::str complex{"is_complex"}, activations{"act_in_bytes"}, output{"out_bytes"},
        parameters{"param_bytes"};
    py::str rows{"m"}, columns{"n"}, depth{"k"}, batch{"batch"}, heads{"b_heads"};
    py::str height{"h_out"}, width{"w_out"}, channels{"c_out"};
    py::str external{"has_fused_ext_merge"}, nonlinear{"has_fused_nonlinearity"},
        operators{"fused_ops"};
};

// Own the lookup result across numeric conversion: a user Number can
// implement __float__ in Python and mutate its containing dictionary.
inline py::object
lookup(const py::dict& attrs, const py::str& key) {
#if PY_VERSION_HEX >= 0x030d0000
    PyObject* item = nullptr;
    if (PyDict_GetItemRef(attrs.ptr(), key.ptr(), &item) < 0)
        throw py::error_already_set();
    return py::reinterpret_steal<py::object>(item);
#else
    PyObject* item = PyDict_GetItemWithError(attrs.ptr(), key.ptr());
    if (!item && PyErr_Occurred())
        throw py::error_already_set();
    return py::reinterpret_borrow<py::object>(item);
#endif
}

inline double
number(const py::dict& attrs, const py::str& key, double fallback = 0.) {
    const py::object value = lookup(attrs, key);
    return value && !value.is_none() ? value.cast<double>() : fallback;
}

inline Operation
describe(py::handle op, const Fields& fields) {
    Operation result{};
    result.node = fields.graph.lower(op);
    const py::object name = op.attr(fields.name);
    result.name = name.cast<std::string>();
    if (!PyUnicode_Check(name.ptr())
        || !PyUnicode_IS_ASCII(name.ptr())
        || result.name.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") != std::string::npos)
        result.name = name.attr("lower")().cast<std::string>();
    result.kind = op.attr(fields.kind).cast<std::string>();
    const py::dict attrs = op.attr(fields.attrs).cast<py::dict>();
    if (const py::object value = lookup(attrs, fields.units)) {
        const auto units = value.cast<py::dict>();
        result.units = UnitMix{
            number(units, fields.tensor),
            number(units, fields.alu),
            number(units, fields.sfu)
        };
    }
    const py::object complex = lookup(attrs, fields.complex);
    result.complex = complex && complex.cast<bool>();
    result.activation_input = number(attrs, fields.activations);
    result.output = number(attrs, fields.output);
    result.parameters = number(attrs, fields.parameters);
    if (result.kind == "gemm") {
        result.depth = number(attrs, fields.depth);
        if (attrs.contains(fields.rows) && attrs.contains(fields.columns)) {
            result.rows = number(attrs, fields.rows);
            result.columns = number(attrs, fields.columns);
            result.batch = number(attrs, fields.batch, 1.);
            result.heads = number(attrs, fields.heads, 1.);
        }
    } else if (result.kind == "conv") {
        result.rows = number(attrs, fields.batch)
                      * number(attrs, fields.height)
                      * number(attrs, fields.width);
        result.columns = number(attrs, fields.channels);
    }
    return result;
}

inline py::list
materialize(
    const performance::FusedStages& fused,
    const py::list& nodes,
    const py::object& node_type,
    const Fields& fields
) {
    py::list out;
    // Keep host-only annotations and original spelling on the boundary.
    for (const auto& stage : fused.stages) {
        const py::handle root = nodes[stage.members.front()];
        py::dict attrs = root.attr(fields.attrs).attr("copy")();
        py::dict units;
        units[fields.tensor] = stage.units[0];
        units[fields.alu] = stage.units[1];
        units[fields.sfu] = stage.units[2];
        attrs[fields.units] = units;
        attrs[fields.activations] = stage.activation_input;
        attrs[fields.output] = stage.output;
        if (stage.external_merge)
            attrs[fields.external] = true;
        if (stage.nonlinear)
            attrs[fields.nonlinear] = true;
        py::tuple names(stage.members.size());
        for (std::size_t i = 0; i < stage.members.size(); ++i)
            names[i] = nodes[stage.members[i]].attr(fields.name);
        attrs[fields.operators] = names;
        const auto& c = stage.node.costs;
        out.append(node_type(
            stage.node.id,
            root.attr(fields.name),
            root.attr(fields.kind),
            c.work,
            c.dx,
            c.dw,
            c.traffic,
            c.store_traffic,
            c.remat_traffic,
            c.tiled_traffic,
            c.tiled_backward,
            c.saved_bytes,
            c.recompute_work,
            c.steps,
            c.gradient_steps,
            py::tuple(py::cast(stage.node.parents)),
            c.gradient_input,
            c.gradient_parameter,
            attrs
        ));
    }

    return out;
}
} // namespace proofline::bindings::operation_adapter
