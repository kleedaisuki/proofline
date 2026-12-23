#include "proofline/performance/stage_fusion.hpp"

#include <algorithm>
#include <stdexcept>

namespace proofline::performance {
namespace {

bool
mentions(const std::string& name, const Tokens& tokens) {
    return std::ranges::any_of(tokens, [&name](const std::string& token) {
        return name.find(token) != std::string::npos;
    });
}

void
deduplicate(std::vector<graph::Id>& ids) {
    std::ranges::sort(ids);
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}

microarch::Stage
demand(const ModeledStage& stage, const Operation& root, const StagePolicy& policy) {
    const auto& c = stage.node.costs;
    const double working = stage.activation_input + stage.output + root.parameters;
    const bool matrix = root.kind == "gemm" || root.kind == "conv";
    const bool local = root.kind == "reduce"
                       && stage.output >= policy.local_output_fraction * stage.activation_input
                       && mentions(root.name, policy.local_reductions);
    const auto [tensor, alu, sfu] = stage.units;
    const bool grid = matrix && root.rows > 0 && root.columns > 0;
    return {
        tensor,
        alu,
        sfu,
        root.parameters,
        working > 0 ? working : std::max(c.traffic, c.tiled_traffic),
        c.saved_bytes,
        std::max(1., root.batch),
        grid ? root.rows : 0.,
        grid ? root.columns : 0.,
        root.depth,
        matrix,
        policy.barriers.contains(root.kind) && !local
    };
}

void
merge(
    ModeledStage& stage,
    const Operation& op,
    UnitMix units,
    std::span<const graph::Id> other_inputs
) {
    auto& costs = stage.node.costs;
    const auto& increment = op.node.costs;
    costs.work += increment.work;
    costs.dx += increment.dx;
    costs.dw += increment.dw;
    costs.recompute_work += increment.recompute_work;
    costs.gradient_input |= increment.gradient_input;
    costs.gradient_parameter |= increment.gradient_parameter;
    for (std::size_t i = 0; i < units.size(); ++i)
        stage.units[i] += units[i];
    if (!other_inputs.empty()) {
        auto& edges = stage.node.parents;
        edges.insert(edges.end(), other_inputs.begin(), other_inputs.end());
        deduplicate(edges);
        stage.external_merge = true;
        const double extra = std::max(0., op.activation_input - stage.output);
        costs.traffic += extra;
        costs.store_traffic += extra;
        costs.remat_traffic += extra;
        stage.activation_input += extra;
    }
    if (op.output > 0) {
        stage.output = op.output;
        costs.saved_bytes = std::max(costs.saved_bytes, increment.saved_bytes);
    }
}
} // namespace

UnitMix
classify(const Operation& op, const StagePolicy& policy) {
    if (op.units)
        return *op.units;
    const double work = op.node.costs.work;
    if (work <= 0)
        return {};
    UnitMix mix;
    if (const auto it = policy.kind_mix.find(op.kind); it != policy.kind_mix.end()) {
        mix = it->second;
    } else if (op.complex) {
        if (op.name != "polar" && op.name != "angle" && !mentions(op.name, policy.pure_sfu))
            return {0, work, 0};
        mix = policy.complex_sfu;
    } else if (op.kind == "gemm" || op.kind == "conv") {
        if (op.name.find("sdpa") == std::string::npos
            && op.name.find("scaled_dot") == std::string::npos)
            return {work, 0, 0};
        if (op.rows > 0 && op.columns > 0) {
            const double softmax = std::min(
                work * policy.attention_softmax_cap,
                policy.attention_softmax_flops * op.heads * op.rows * op.columns
            );
            const auto [tc, alu, sfu] = policy.softmax;
            return {work - softmax + tc * softmax, alu * softmax, sfu * softmax};
        }
        mix = policy.attention;
    } else if (op.name.find("softmax") != std::string::npos)
        mix = policy.softmax;
    else if (mentions(op.name, policy.pure_sfu))
        return {0, 0, work};
    else if (mentions(op.name, policy.mixed_sfu))
        mix = policy.mixed;
    else if (op.kind == "reduce" && op.name.find("norm") != std::string::npos)
        mix = policy.norm;
    else
        return {0, work, 0};
    for (double& item : mix)
        item *= work;
    return mix;
}

FusedStages
model_stages(std::span<const Operation> operations, const StagePolicy& policy, bool already_fused) {
    FusedStages result;
    result.stages.reserve(operations.size());
    result.stage_of.reserve(operations.size());
    for (std::size_t i = 0; i < operations.size(); ++i) {
        const Operation& op = operations[i];
        const graph::Id id = op.node.id;
        if (result.stage_of.contains(id))
            throw std::invalid_argument("Duplicate DAG node " + std::to_string(id));
        std::vector<graph::Id> parents;
        parents.reserve(op.node.parents.size());
        for (const graph::Id parent : op.node.parents) {
            const auto found = result.stage_of.find(parent);
            if (found == result.stage_of.end())
                throw std::invalid_argument(
                    "Node "
                    + std::to_string(id)
                    + " has missing or forward dependency "
                    + std::to_string(parent)
                );
            parents.push_back(found->second);
        }
        deduplicate(parents);
        const bool pointwise = op.kind == "pointwise"
                               || (op.kind != "gemm"
                                   && op.kind != "conv"
                                   && op.kind != "reduce"
                                   && policy.pointwise.contains(op.name));
        const UnitMix units = classify(op, policy);
        graph::Id target = static_cast<graph::Id>(result.stages.size());
        if (!already_fused && pointwise && !parents.empty()) {
            target = parents.back();
            parents.pop_back();
            merge(result.stages[target], op, units, parents);
        } else {
            result.stages.push_back(
                {{target, op.node.costs, std::move(parents)},
                 units,
                 op.activation_input,
                 op.output,
                 false,
                 false,
                 {}}
            );
        }
        ModeledStage& stage = result.stages[target];
        stage.nonlinear |= policy.nonlinear.contains(op.name);
        stage.members.push_back(i);
        result.stage_of.emplace(id, target);
    }
    result.demand.reserve(result.stages.size());
    for (const auto& stage : result.stages)
        result.demand.push_back(demand(stage, operations[stage.members.front()], policy));
    return result;
}
} // namespace proofline::performance
