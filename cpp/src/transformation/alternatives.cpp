#include "proofline/transformation/alternatives.hpp"
#include "proofline/graph.hpp"
#include "proofline/transformation/projections.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace proofline::transformation {
namespace {
using compiler::Dimension;
using compiler::Index;
using semantics::Id;

struct Problem {
    std::span<const semantics::Operation> operations;
    std::span<const StageFacts> stages;
    double bytes, sram;
    const AlternativePolicy& policy;
    const expression::Expression& contraction;

    [[nodiscard]] StageCost
    total(std::span<const Index> members) const {
        StageCost result{};
        for (const Index i : members) {
            const StageCost& cost = stages[i].baseline;
            result.work += cost.work;
            result.traffic += cost.traffic;
            result.steps += cost.steps;
        }
        return result;
    }

    [[nodiscard]] AlternativeGroup
    chain(std::span<const Index> members) const {
        const MatrixStage& first = std::get<MatrixStage>(stages[members.front()].operation);
        const MatrixStage& last = std::get<MatrixStage>(stages[members.back()].operation);
        std::vector<Dimension> dims{first.m, first.k};
        std::vector<Id> ids;
        double weights = 0, written = 0;
        for (const Index i : members) {
            const MatrixStage& stage = std::get<MatrixStage>(stages[i].operation);
            ids.push_back(operations[i].id);
            dims.push_back(stage.n);
            weights += stage.parameter_bytes.value_or(0);
            written += static_cast<double>(first.batch) * first.m * stage.n;
        }
        const StageCost direct = total(members);
        const compiler::ChainPlan plan =
            compiler::matrix_chain(dims, policy.write_cost, contraction, first.batch);
        const double before = direct.work + policy.write_cost * written;
        const double after = plan.work + policy.write_cost * plan.written_elements;
        Association result{std::move(dims), before, after, {}};
        if (after < before * (1. - policy.minimum_gain)) {
            const double compulsory = first.input_bytes.value_or(bytes * first.m * first.k)
                                      + weights
                                      + last.output_bytes.value_or(bytes * first.m * last.n);
            const double tiled =
                graph::gemm_io(first.m, last.n, first.k, first.batch, bytes, compulsory, sram);
            result.improvement = StageCost{
                plan.work,
                std::max(compulsory, tiled),
                static_cast<double>(plan.steps.size())
            };
        }
        return {std::move(ids), direct, std::move(result)};
    }

    [[nodiscard]] AlternativeGroup
    pack(std::span<const Index> members) const {
        const MatrixStage& first = std::get<MatrixStage>(stages[members.front()].operation);
        const double x = first.input_bytes.value_or(bytes * first.m * first.k);
        double weights = 0, outputs = 0;
        Dimension width = 0;
        std::vector<Id> ids;
        for (const Index i : members) {
            const MatrixStage& op = std::get<MatrixStage>(stages[i].operation);
            ids.push_back(operations[i].id);
            width += op.n;
            weights += op.parameter_bytes.value_or(bytes * op.k * op.n);
            outputs += op.output_bytes.value_or(bytes * op.m * op.n);
        }
        const StageCost separate = total(members);
        const double traffic =
            std::max(x + weights + outputs, separate.traffic - (members.size() - 1) * x);
        return {
            std::move(ids),
            separate,
            PackedColumns{*first.projection_root, width, {separate.work, traffic, 1}}
        };
    }

    [[nodiscard]] std::optional<ConvolutionMethods>
    convolution(const ConvolutionStage& op) const {
        const bool wino = policy.winograd && op.kh == 3 && op.kw == 3;
        const bool fft = policy.fft && std::min(op.kh, op.kw) >= policy.fft_min_kernel;
        if (!op.unit_stride || !(wino || fft))
            return {};
        const compiler::ConvolutionCost costs = compiler::convolution_cost(
            op.batch,
            op.input_channels,
            op.output_channels,
            op.height,
            op.width,
            bytes,
            policy.winograd_channel_tile,
            policy.fft_butterfly_cost,
            policy.complex_multiply_cost
        );
        ConvolutionMethods result{op.kh, op.kw, {}, {}, costs.tile_bytes};
        if (wino && (sram <= 0 || costs.tile_bytes <= sram))
            result.winograd_work = costs.winograd_work;
        if (fft)
            result.fft_work = costs.fft_work;
        if (!result.winograd_work && !result.fft_work)
            return {};
        return result;
    }
};
} // namespace

std::vector<AlternativeGroup>
enumerate_alternatives(
    const semantics::Region& region,
    std::span<const StageFacts> stages,
    double element_bytes,
    double sm_sram_bytes,
    bool training,
    const AlternativePolicy& policy,
    const expression::Expression& contraction
) {
    const std::span<const semantics::Operation> ops = region.operations();
    if (ops.size() != stages.size())
        throw std::invalid_argument("Expected one cost row per stage");
    const Problem problem{ops, stages, element_bytes, sm_sram_bytes, policy, contraction};
    std::vector<AlternativeGroup> result;
    std::vector<bool> claimed(ops.size());
    std::vector<std::uint64_t> epochs;
    epochs.reserve(ops.size());
    std::uint64_t epoch = 0;
    for (const semantics::Operation& op : ops) {
        if (op.barrier)
            ++epoch;
        epochs.push_back(epoch);
    }
    if (policy.matrix_chain) {
        std::unordered_map<Id, Index> positions;
        for (Index i = 0; i < ops.size(); ++i)
            positions.emplace(ops[i].id, i);
        std::vector<Index> chain;
        for (Index i = 0; i < ops.size(); ++i) {
            const MatrixStage* matrix = std::get_if<MatrixStage>(&stages[i].operation);
            if (claimed[i]
                || !matrix
                || !matrix->reassociable
                || matrix->nonlinear
                || ops[i].barrier)
                continue;
            chain.assign(1, i);
            const semantics::Operation* current = &ops[i];
            while (!matrix->nonlinear && current->uses == 1 && !current->observable) {
                const Index next = positions.at(current->users.front());
                const MatrixStage* child = std::get_if<MatrixStage>(&stages[next].operation);
                if (!child
                    || !child->reassociable
                    || child->external_merge
                    || ops[next].barrier
                    || epochs[i] != epochs[next]
                    || ops[next].parents.size() != 1
                    || matrix->m != child->m
                    || matrix->n != child->k
                    || matrix->batch != child->batch)
                    break;
                chain.push_back(next);
                matrix = child;
                current = &ops[next];
            }
            if (chain.size() < 2)
                continue;
            result.push_back(problem.chain(chain));
            for (const Index member : chain)
                claimed[member] = true;
        }
    }
    if (policy.shared_input) {
        ProjectionGroups<Index> projections;
        for (Index i = 0; i < ops.size(); ++i) {
            const MatrixStage* stage = std::get_if<MatrixStage>(&stages[i].operation);
            if (claimed[i] || !stage || !stage->projection_root || ops[i].barrier)
                continue;
            // Stage parents include fused downstream residuals. The input
            // root, not those downstream edges, identifies the original X.
            projections.append(
                {*stage->projection_root,
                 {},
                 stage->batch,
                 LinearProjection{stage->m, stage->k},
                 epochs[i],
                 0,
                 stage->projection_view},
                i
            );
        }
        for (const std::vector<Index>& members : projections.groups()) {
            if (members.size() >= policy.projection_min_count)
                result.push_back(problem.pack(members));
        }
    }
    if (policy.winograd || policy.fft) {
        for (Index i = 0; i < ops.size(); ++i) {
            if (ops[i].barrier)
                continue;
            if (const ConvolutionStage* op = std::get_if<ConvolutionStage>(&stages[i].operation)) {
                if (const auto methods = problem.convolution(*op)) {
                    result.push_back({{ops[i].id}, stages[i].baseline, *methods});
                }
            }
        }
    }
    if (training && policy.rematerialization) {
        for (Index i = 0; i < ops.size(); ++i) {
            const StageFacts& stage = stages[i];
            if (stage.needs_gradient
                && stage.activation_bytes > 0
                && stage.recompute_work > 0
                && !ops[i].barrier) {
                result.push_back(
                    {{ops[i].id},
                     {0, 2 * stage.activation_bytes, 0},
                     Recompute{stage.recompute_work}}
                );
            }
        }
    }
    return result;
}
} // namespace proofline::transformation
