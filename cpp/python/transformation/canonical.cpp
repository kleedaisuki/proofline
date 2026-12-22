#include "proofline/transformation/canonical.hpp"
#include "projection_views.hpp"
#include "proofline/transformation/attention_pattern.hpp"

#include "performance/operations.hpp"
#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <unordered_set>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation;

struct Fields : operation_adapter::Fields {
    py::str roots{"in_base_vns"}, operands{"in_vns"}, results{"out_vns"}, shapes{"in_shapes"};
    py::str root{"input_root_id"}, sparse{"sparse_param_vn_bytes"}, linear{"is_linear"};
    py::str chain{"is_canonical_chain"}, bias{"has_bias"};
};

// Translate framework packet names and sparse legacy attribute maps here.
// Canonicalization decisions have no knowledge of torch or Python objects.
CanonicalFacts
facts(
    py::handle op,
    const performance::Operation& demand,
    const CanonicalPolicy& policy,
    bool captured,
    ProjectionViews& views,
    const Fields& fields
) {
    const py::dict attrs = op.attr(fields.attrs).cast<py::dict>();
    const std::string& kind = demand.kind;
    const std::string& name = demand.name;
    const auto flag = [&](const py::str& key) -> bool {
        const py::object value = operation_adapter::lookup(attrs, key);
        return value && py::bool_(value);
    };
    const auto dim = [&](const char* key) { return py::int_(attrs[key]).cast<Extent>(); };
    const auto has = [&](std::initializer_list<const char*> keys) {
        return std::all_of(keys.begin(), keys.end(), [&](const char* k) {
            return attrs.contains(k) && !attrs[k].is_none();
        });
    };
    const auto values = [&](const py::str& key) {
        const py::object value = operation_adapter::lookup(attrs, key);
        return value ? value.cast<std::vector<ValueNumber>>() : std::vector<ValueNumber>{};
    };
    CanonicalFacts f;
    if (captured) {
        f.bases = values(fields.roots);
        if (const py::object sparse = operation_adapter::lookup(attrs, fields.sparse);
            sparse && !sparse.is_none())
            f.gather = sparse.cast<std::pair<ValueNumber, double>>();
    }
    const bool linear = kind == "gemm" && flag(fields.linear);
    f.linear_or_convolution = linear || kind == "conv";
    f.bias = (kind == "gemm" || kind == "conv") && flag(fields.bias);
    if (policy.fold_batch_norm && name.find("batch_norm") != std::string::npos) {
        f.normalization = true;
        f.parameter_bytes = demand.parameters;
    }
    if (policy.attention) {
        f.parameter_gradient = demand.node.costs.gradient_parameter;
        const attention::Role role = attention::role(name);
        f.attention_product = kind == "gemm" && role == attention::Role::Product;
        f.scale = role == attention::Role::Scale;
        f.mask = name == "masked_fill";
        f.softmax = role == attention::Role::Probability;
        if ((f.attention_product || f.scale) && attrs.contains(fields.shapes))
            f.shapes = attrs[fields.shapes].cast<std::vector<TensorShape>>();
    }
    if (kind == "gemm"
        && ((linear && policy.group_projections) || (!f.bias && policy.reassociate))
        && attrs.contains(fields.batch)
        && attrs.contains(fields.rows)
        && attrs.contains(fields.depth)
        && attrs.contains(fields.columns)) {
        if (policy.reassociate
            && !f.bias
            && !flag(fields.nonlinear)
            && !demand.complex
            && (name == "mm" || name == "matmul" || name == "bmm" || name == "linear")) {
            f.product = MatrixProduct{dim("batch"), dim("m"), dim("k"), dim("n"), name == "linear"};
            f.operands = values(fields.operands);
            f.results = values(fields.results);
        }
        if (policy.group_projections
            && linear
            && !flag(fields.chain)
            && attrs.contains(fields.root)
            && !attrs[fields.root].is_none())
            f.projection = ProjectionKey{
                attrs[fields.root].cast<ValueNumber>(),
                {},
                dim("batch"),
                LinearProjection{dim("m"), dim("k")}
            };
    } else if (
        policy.group_projections
        && kind == "conv"
        && has(
            {"batch",
             "input_root_id",
             "kh",
             "kw",
             "stride_h",
             "stride_w",
             "c_in",
             "c_out",
             "h_out",
             "w_out"}
        )
        && dim("kh") == 1
        && dim("kw") == 1
        && dim("stride_h") == 1
        && dim("stride_w") == 1
        && (!attrs.contains("groups") || dim("groups") == 1)
    ) {
        f.projection = ProjectionKey{
            attrs[fields.root].cast<ValueNumber>(),
            {},
            dim("batch"),
            PointProjection{dim("h_out"), dim("w_out"), dim("c_in")}
        };
    }
    if (f.projection)
        f.projection->view = views.identify(attrs);
    return f;
}

// Reuse source annotations for surviving nodes. Only replacements need new
// labels; output arithmetic and scheduling are complete before reacquiring the GIL.
py::list
labels(
    const CanonicalAnalysis& result,
    const py::list& nodes,
    std::span<const CanonicalFacts> traits,
    const semantics::Region& region,
    const py::object& label
) {
    if (result.plan.steps.size() == nodes.size())
        return nodes;
    using Id = semantics::Id;
    std::unordered_map<Id, std::size_t> index;
    index.reserve(nodes.size());
    std::size_t pos = 0;
    for (const auto& op : region.operations())
        index.emplace(op.id, pos++);
    std::unordered_set<Id> folded;
    for (const auto& fold : result.plan.folds)
        folded.insert(fold.producer);
    py::list rendered;
    for (const CanonicalStep& step : result.plan.steps) {
        const auto& op = result.operations[rendered.size()];
        const py::handle anchor = nodes[index.at(step.anchor)];
        if (step.members.size() == 1 && !folded.contains(step.anchor)) {
            rendered.append(anchor);
            continue;
        }
        py::dict attrs;
        if (const auto* tree = std::get_if<ProductPattern>(&step.replacement)) {
            attrs["batch"] = py::int_(py::float_(op.batch));
            attrs["m"] = tree->dimensions.front();
            attrs["k"] = tree->dimensions[1];
            attrs["n"] = tree->dimensions.back();
            attrs["chain_dims"] = py::tuple(py::cast(tree->dimensions));
            attrs["chain_steps"] = py::tuple(py::cast(tree->plan.steps));
            attrs["is_canonical_chain"] = true;
        } else if (const auto* attn = std::get_if<AttentionPattern>(&step.replacement)) {
            const CanonicalFacts& score = traits[index.at(attn->score)];
            const CanonicalFacts& apply = traits[index.at(step.anchor)];
            attrs["b_heads"] = py::int_(py::float_(op.heads));
            attrs["m"] = score.shapes[0][score.shapes[0].size() - 2];
            attrs["n"] = score.shapes[1].back();
            attrs["d"] = score.shapes[0].back();
            attrs["is_causal"] = attn->causal;
            auto roots = score.bases;
            if (apply.bases.size() > 1)
                roots.insert(roots.end(), apply.bases.begin() + 1, apply.bases.end());
            attrs["qkv_roots"] = py::tuple(py::cast(roots));
        } else {
            attrs = anchor.attr("attrs").attr("copy")();
            if (std::holds_alternative<ProjectionPattern>(step.replacement))
                attrs[op.kind == "gemm" ? "n" : "c_out"] = py::int_(py::float_(op.columns));
            attrs["has_bias"] = std::ranges::any_of(step.members, [&](Id id) {
                return folded.contains(id) || traits[index.at(id)].bias;
            });
        }
        attrs["param_bytes"] = op.parameters;
        rendered.append(label(op.name, op.kind, attrs));
    }
    return rendered;
}

py::tuple
project(
    const semantics::Region& region,
    const py::list& nodes,
    py::handle profile,
    py::handle request,
    py::object inputs,
    py::object parameters,
    const py::object& label,
    const py::object& node_type,
    const Fields& fields
) {
    std::optional<CapturedBoundary> boundary;
    if (!inputs.is_none()) {
        using Table = std::unordered_map<ValueNumber, double>;
        boundary = CapturedBoundary{inputs.cast<Table>(), parameters.cast<Table>()};
    }
    const py::frozenset enabled = profile.attr("enabled").cast<py::frozenset>();
    const CanonicalPolicy policy{
        boundary && enabled.contains("manual_sdpa"),
        boundary && request.attr("eval_mode").cast<bool>() && enabled.contains("eval_batch_norm"),
        enabled.contains("matrix_chain"),
        enabled.contains("shared_input"),
        profile.attr("projection_min_count").cast<std::size_t>(),
        profile.attr("write_cost").cast<double>()
    };
    const CanonicalModel model{
        request.attr("hardware").cast<const operation_adapter::Policy&>().fusion,
        request.attr("attention").cast<const performance::AttentionAccounting&>(),
        profile.attr("contraction").cast<const expression::Expression&>(),
        request.attr("element_bytes").cast<double>(),
        request.attr("fast_bytes").cast<double>(),
        request.attr("gradient_ratio").cast<double>(),
        request.attr("already_fused").cast<bool>()
    };
    std::vector<performance::Operation> operations;
    std::vector<CanonicalFacts> traits;
    operations.reserve(nodes.size());
    traits.reserve(nodes.size());
    ProjectionViews views;
    for (py::handle op : nodes) {
        operations.push_back(operation_adapter::describe(op, fields));
        traits.push_back(facts(op, operations.back(), policy, boundary.has_value(), views, fields));
    }
    CanonicalAnalysis result;
    {
        py::gil_scoped_release release;
        result = analyze_canonical(
            region,
            traits,
            std::move(operations),
            policy,
            model,
            boundary ? &*boundary : nullptr
        );
    }
    const CanonicalMetrics& metrics = result.metrics;
    py::dict stats;
    stats["assoc_chains_canonicalized"] = metrics.chains;
    stats["assoc_saved_GFLOP"] = metrics.saved_work / 1e9;
    stats["shared_input_groups_fused"] = metrics.projections;
    stats["shared_input_saved_MB"] = metrics.projection_bytes / 1e6;
    if (boundary) {
        stats["dce_pruned_ops"] = result.plan.pruned;
        stats["manual_sdpa_collapsed"] = metrics.attention;
        stats["manual_sdpa_saved_MB"] = metrics.attention_bytes / 1e6;
        stats["eval_bn_folded"] = result.plan.folds.size();
        stats["eval_bn_saved_GFLOP"] = metrics.normalization_work / 1e9;
    }
    py::list output = operation_adapter::materialize(
        result.stages,
        labels(result, nodes, traits, region, label),
        node_type,
        fields
    );
    for (auto& [id, step] : result.plan.source_to_step)
        step = result.stages.stage_of.at(step);
    return py::make_tuple(
        output,
        stats,
        result.plan.source_to_step,
        result.stages.stage_of,
        result.plan.input_bytes,
        result.plan.parameter_bytes
    );
}
} // namespace

void
bind_canonical(py::module_& m) {
    m.def(
        "project",
        [fields = Fields{}](
            const semantics::Region& region,
            const py::list& nodes,
            py::handle profile,
            py::handle request,
            py::object inputs,
            py::object parameters,
            const py::object& label,
            const py::object& node_type
        ) {
            return project(
                region,
                nodes,
                profile,
                request,
                inputs,
                parameters,
                label,
                node_type,
                fields
            );
        }
    );
}
} // namespace proofline::bindings
