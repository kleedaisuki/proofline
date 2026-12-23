#include "proofline/transformation/canonical.hpp"

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace proofline::transformation {
namespace {
using performance::Operation;

double
volume(std::span<const Extent> shape) {
    return std::accumulate(shape.begin(), shape.end(), 1., std::multiplies<double>{});
}

struct Totals {
    double work{}, traffic{}, parameters{}, outputs{}, columns{};
    bool gradient_input{}, gradient_parameter{};

    void
    include(const Operation& op) {
        const graph::Costs& costs = op.node.costs;
        work += costs.work;
        traffic += costs.traffic;
        parameters += op.parameters;
        outputs += op.output;
        columns += op.columns;
        gradient_input |= costs.gradient_input;
        gradient_parameter |= costs.gradient_parameter;
    }
};

void
charge_product(
    Operation& op,
    const ProductPattern& tree,
    const Totals& sum,
    const CanonicalModel& model,
    CanonicalMetrics& metrics
) {
    const auto& dims = tree.dimensions;
    const double m = static_cast<double>(dims.front());
    const double k = static_cast<double>(dims[1]);
    const double n = static_cast<double>(dims.back());
    const double x = op.batch * m * k * model.element_bytes;
    double inputs = x + sum.parameters;
    if (sum.parameters == 0) {
        inputs = 0;
        for (std::size_t i = 1; i < dims.size(); ++i)
            inputs += op.batch * dims[i - 1] * dims[i] * model.element_bytes;
    }
    const double y = op.batch * m * n * model.element_bytes;
    const double q = inputs + y;
    const double hk = graph::gemm_io(
        m,
        n,
        *std::min_element(dims.begin() + 1, dims.end() - 1),
        op.batch,
        model.element_bytes,
        q,
        model.fast_bytes
    );
    const double work = tree.plan.work;
    const bool dx = sum.gradient_input, dw = sum.gradient_parameter;
    const double steps = static_cast<double>(tree.plan.steps.size());
    const double tiled = hk * (int(dx) + int(dw));
    op.node.costs = graph::Costs{
        .work = work,
        .dx = dx ? (dw ? work : 2 * work) : 0.,
        .dw = dw ? work : 0.,
        .traffic = q,
        .store_traffic = q + y,
        .remat_traffic = q,
        .tiled_traffic = hk,
        .tiled_backward = tiled > 0 ? tiled : q,
        .saved_bytes = x,
        .recompute_work = work,
        .steps = steps,
        .gradient_steps = dx || dw ? steps : 0.,
        .gradient_input = dx,
        .gradient_parameter = dw
    };
    op.name = "matmul_chain_" + std::to_string(dims.size() - 1);
    op.rows = m;
    op.columns = n;
    op.depth = k;
    op.activation_input = sum.parameters > 0 ? x : inputs;
    op.output = y;
    op.parameters = sum.parameters;
    op.units.reset();
    ++metrics.chains;
    if (sum.work - work > 1.)
        metrics.saved_work += sum.work - work;
}

void
charge_projection(
    Operation& op,
    const Totals& sum,
    const CanonicalModel& model,
    CanonicalMetrics& metrics
) {
    const double x = op.activation_input, y = sum.outputs, w = sum.work;
    const double q = x + y + sum.parameters;
    const bool dx = sum.gradient_input, dw = sum.gradient_parameter;
    const double backward = y * (dx ? 2. : 1.) + (dw ? sum.parameters : 0.);
    const bool linear = op.kind == "gemm";
    const double hk = linear ? graph::gemm_io(
                                   op.rows,
                                   sum.columns,
                                   op.depth,
                                   op.batch,
                                   model.element_bytes,
                                   q,
                                   model.fast_bytes
                               )
                             : q;
    const double tiled = hk * (int(dx) + int(dw));
    op.node.costs = graph::Costs{
        .work = w,
        .dx = dx ? w : 0.,
        .dw = dw ? w : 0.,
        .traffic = q,
        .store_traffic = backward + x,
        .remat_traffic = backward,
        .tiled_traffic = hk,
        .tiled_backward = tiled > 0 ? tiled : q,
        .saved_bytes = x,
        .recompute_work = w,
        .steps = 1.,
        .gradient_steps = dx || dw ? 1. : 0.,
        .gradient_input = dx,
        .gradient_parameter = dw
    };
    op.name = linear ? "linear" : "convolution";
    op.columns = sum.columns;
    op.output = y;
    op.parameters = sum.parameters;
    op.units.reset();
    ++metrics.projections;
    metrics.projection_bytes += std::max(0., sum.traffic - q);
}

void
charge_attention(
    Operation& op,
    const CanonicalFacts& scores,
    const CanonicalFacts& apply,
    bool causal,
    const Totals& sum,
    const CanonicalModel& model,
    CanonicalMetrics& metrics
) {
    const auto& q = scores.shapes[0];
    const auto& kt = scores.shapes[1];
    const auto& v = apply.shapes[1];
    const double heads = volume(std::span(q).first(q.size() - 2));
    const double queries = static_cast<double>(q[q.size() - 2]);
    const double keys = static_cast<double>(kt.back());
    const double width = static_cast<double>(q.back());
    const double value_width = static_cast<double>(v.back());
    const auto work = model.attention.evaluate(
        heads * queries * keys * (causal ? .5 : 1.),
        width,
        value_width,
        false,
        false,
        false
    );
    const double w = work.tensor + work.scalar;
    const double x = (volume(q) + volume(kt) + volume(v)) * model.element_bytes;
    const double y = heads * queries * value_width * model.element_bytes;
    const double traffic = x + y;
    const double hk = graph::sdpa_io(
        heads,
        queries,
        keys,
        width,
        model.element_bytes,
        traffic,
        model.fast_bytes,
        causal
    );
    const bool dx = sum.gradient_input;
    const double backward = y * (dx ? 2. : 1.);
    const double ratio = model.attention_gradient_ratio;
    op.node.costs = graph::Costs{
        .work = w,
        .dx = dx ? ratio * w : 0.,
        .dw = 0.,
        .traffic = traffic,
        .store_traffic = backward + x,
        .remat_traffic = backward,
        .tiled_traffic = hk,
        .tiled_backward = dx ? ratio * hk : traffic,
        .saved_bytes = x,
        .recompute_work = w,
        .steps = 1.,
        .gradient_steps = dx ? 1. : 0.,
        .gradient_input = dx,
        .gradient_parameter = false
    };
    op.kind = "sdpa";
    op.name = "scaled_dot_product_attention";
    op.units = performance::UnitMix{work.tensor, work.scalar - work.sfu, work.sfu};
    op.activation_input = x;
    op.output = y;
    op.parameters = 0.;
    op.heads = heads;
    op.rows = queries;
    op.columns = keys;
    op.depth = width;
    op.batch = 1.;
    ++metrics.attention;
    metrics.attention_bytes += std::max(0., sum.traffic - traffic);
}
} // namespace

CanonicalAnalysis
analyze_canonical(
    const semantics::Region& region,
    std::span<const CanonicalFacts> facts,
    std::vector<Operation> operations,
    const CanonicalPolicy& policy,
    const CanonicalModel& model,
    const CapturedBoundary* boundary
) {
    if (operations.size() != facts.size())
        throw std::invalid_argument("Canonical operation count differs from cost input");
    CanonicalAnalysis result;
    result.plan = plan_canonical(region, facts, policy, model.contraction, boundary);
    std::unordered_map<semantics::Id, std::size_t> index;
    index.reserve(operations.size());
    for (std::size_t i = 0; i < operations.size(); ++i) {
        if (region.operations()[i].id != operations[i].node.id)
            throw std::invalid_argument("Canonical cost inputs must follow their source region");
        index.emplace(operations[i].node.id, i);
    }
    for (const NormalizationFold& fold : result.plan.folds) {
        Operation& producer = operations[index.at(fold.producer)];
        producer.parameters += fold.added_bias_bytes;
        graph::Costs& c = producer.node.costs;
        c.traffic += fold.added_bias_bytes;
        c.tiled_traffic = std::max(c.tiled_traffic, c.traffic);
        result.metrics.normalization_work +=
            operations[index.at(fold.normalization)].node.costs.work;
    }
    result.operations.reserve(result.plan.steps.size());
    for (const CanonicalStep& step : result.plan.steps) {
        Operation& op = operations[index.at(step.anchor)];
        if (step.members.size() > 1) {
            Totals sum;
            for (const auto id : step.members)
                sum.include(operations[index.at(id)]);
            if (const auto* tree = std::get_if<ProductPattern>(&step.replacement))
                charge_product(op, *tree, sum, model, result.metrics);
            else if (const auto* attn = std::get_if<AttentionPattern>(&step.replacement))
                charge_attention(
                    op,
                    facts[index.at(attn->score)],
                    facts[index.at(step.anchor)],
                    attn->causal,
                    sum,
                    model,
                    result.metrics
                );
            else
                charge_projection(op, sum, model, result.metrics);
        }
        op.node.id = static_cast<graph::Id>(result.operations.size());
        op.node.parents.assign(step.parents.begin(), step.parents.end());
        result.operations.push_back(std::move(op));
    }
    result.stages = performance::model_stages(result.operations, model.stages, model.already_fused);
    return result;
}
} // namespace proofline::transformation
