#include "proofline/transformation/attention_pattern.hpp"
#include "performance/operations.hpp"
#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation::attention;

struct Fields {
    py::str attrs{"attrs"}, kind{"kind"}, traffic{"Q_fwd"}, trainable{"requires_grad_param"};
    py::str output{"out_bytes"}, causal{"is_verified_causal_mask_op"}, last_dim{"is_last_dim"};
    py::str scalar{"scalar_val"}, heads{"inferred_h_kv"}, expansions{"gqa_expand_node_ids"};
    py::str parents{"input_parents"}, grads{"operand_carries_grad"},
        parameters{"operand_trainable_param"};
    py::str views{"operand_view_mutated"}, shapes{"in_shapes"}, parameter_bytes{"param_bytes"};
    py::str external{"external_inputs"}, bytes{"bytes"};
};

template <class T>
T
get(const py::dict& d, const py::str& key) {
    const py::object value = operation_adapter::lookup(d, key);
    if (!value || value.is_none())
        return {};
    return value.cast<T>();
}

Facts
read(const semantics::Operation& op, py::handle n, const Fields& fields) {
    Facts out;
    const py::dict d = n.attr(fields.attrs).cast<py::dict>();
    out.output_bytes = get<double>(d, fields.output);
    out.traffic = n.attr(fields.traffic).cast<double>();
    const Role label = role(op.name);
    if (label == Role::Other)
        return out;
    out.gemm = label == Role::Product && n.attr(fields.kind).cast<std::string>() == "gemm";
    out.trainable = n.attr(fields.trainable).cast<bool>();
    out.causal = get<bool>(d, fields.causal);
    out.last_dim = operation_adapter::lookup(d, fields.last_dim).ptr() == Py_True;
    if (label == Role::Scale)
        out.scalar = get<std::optional<double>>(d, fields.scalar);
    if (out.gemm) {
        out.inferred_heads = get<std::optional<Id>>(d, fields.heads);
        out.expansions = get<Ids>(d, fields.expansions);
    }
    const auto producers = get<std::vector<std::optional<Id>>>(d, fields.parents);
    out.has_operand_map = producers.size() >= 2;
    const auto grads = get<std::vector<bool>>(d, fields.grads);
    const auto trainable = get<std::vector<bool>>(d, fields.parameters);
    const auto views = get<std::vector<bool>>(d, fields.views);
    auto shapes = get<std::vector<Shape>>(d, fields.shapes);
    out.operands.resize(std::max({shapes.size(), producers.size(), views.size()}));
    for (std::size_t i = 0; i < out.operands.size(); ++i) {
        Operand& operand = out.operands[i];
        if (i < producers.size())
            operand.producer = producers[i];
        if (i < shapes.size())
            operand.shape = std::move(shapes[i]);
        if (i < grads.size())
            operand.gradient = grads[i];
        if (i < trainable.size())
            operand.parameter = trainable[i];
        if (i < views.size())
            operand.view_changed = views[i];
    }
    if (label == Role::Mask || label == Role::Bias) {
        out.parameter_bytes = get<double>(d, fields.parameter_bytes);
        if (const py::object external = operation_adapter::lookup(d, fields.external);
            external && !external.is_none())
            for (const auto item : external)
                out.external_bytes.push_back(get<double>(item.cast<py::dict>(), fields.bytes));
    }
    return out;
}

py::tuple
shape(const Shape& dimensions) {
    return py::tuple(py::cast(dimensions));
}

py::dict
report(const Pattern& m) {
    py::dict d;
    const Id nq = m.query[m.query.size() - 2], dv = m.value.back();
    Shape out = m.query;
    out.back() = dv;
    d["op_ids"] = m.members;
    d["anchor_id"] = m.anchor;
    d["batch"] = m.batch;
    d["b_heads"] = m.heads;
    d["kv_heads_total"] = m.kv_heads;
    d["k_heads_total"] = m.key_heads;
    d["v_heads_total"] = m.value_heads;
    d["h_q"] = m.queries_per_batch;
    d["h_k"] = m.keys_per_batch;
    d["h_v"] = m.values_per_batch;
    d["h_kv"] = m.kv_per_batch;
    d["n_q"] = nq;
    d["n_kv"] = m.key[m.key.size() - 2];
    d["d_qk"] = m.query.back();
    d["d_v"] = dv;
    d["is_causal"] = m.causal;
    d["causal_alignment"] = "top_left";
    d["has_bias"] = m.bias;
    d["has_attn_mask"] = m.mask;
    d["attn_mask_bytes"] = m.mask_bytes;
    d["attn_mask_is_float"] = m.bias;
    d["attn_mask_is_bool"] = false;
    d["attn_mask_carries_grad"] = m.mask_gradient;
    d["attn_mask_shape"] = shape(m.bias_shape);
    d["q_carries_grad"] = m.query_gradient;
    d["k_carries_grad"] = m.key_gradient;
    d["v_carries_grad"] = m.value_gradient;
    d["q_parent_ids"] = m.query_inputs;
    d["k_parent_ids"] = m.key_inputs;
    d["v_parent_ids"] = m.value_inputs;
    d["mask_parent_ids"] = m.mask_inputs;
    d["has_softcap"] = m.softcap;
    d["softcap"] = m.cap;
    d["score_ops"] = py::make_tuple(m.prescale, m.score);
    d["dropout_p"] = 0.;
    d["scale"] = m.scale;
    d["layout"] = "bhsd";
    d["q_shape"] = shape(m.query);
    d["k_shape"] = shape(m.key);
    d["v_shape"] = shape(m.value);
    d["out_shape"] = shape(out);
    d["aliased_qk"] = m.alias_qk;
    d["score_matrix_bytes"] = m.score_bytes;
    d["eliminated_hbm_bytes"] = m.eliminated_bytes;
    d["source"] = "manual_unfused_attention";
    return d;
}

py::list
patterns(const semantics::Region& region, const Ids& active, const py::dict& by_id, double bytes) {
    py::list matches;
    if (std::ranges::none_of(region.operations(), [](const auto& op) {
            return role(op.name) == Role::Probability;
        }))
        return matches;
    const Fields fields;
    std::unordered_map<Id, Facts> facts;
    facts.reserve(region.operations().size());
    for (const semantics::Operation& op : region.operations())
        facts.emplace(op.id, read(op, by_id[py::int_(op.id)], fields));
    std::vector<Pattern> results;
    {
        py::gil_scoped_release release;
        results = recognize(region, facts, active, bytes);
    }
    for (const Pattern& m : results)
        matches.append(report(m));
    return matches;
}
} // namespace

void
bind_attention_pattern(py::module_& module) {
    module.def(
        "recognize",
        &patterns,
        py::arg("region"),
        py::arg("active"),
        py::arg("by_id"),
        py::arg("element_bytes")
    );
}
} // namespace proofline::bindings
