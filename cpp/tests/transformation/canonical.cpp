#include "proofline/transformation/canonical.hpp"

#include <cassert>

int
main() {
    using namespace proofline;
    using namespace transformation;
    const std::vector<expression::Instruction> tape{{"literal", 2}, {"load", 0}, {"*", 0}};
    const expression::Expression work("2 * macs", {"macs"}, tape);
    const CanonicalPolicy policy{true, true, true, true};
    const CapturedBoundary boundary{{{42, 100}}, {{8, 20}, {9, 256}}};

    // A dead consumer must not prevent reassociation. IDs need not be dense.
    const std::vector<semantics::Instruction>
        nodes{{42, "mm", {}}, {8, "mm", {42}}, {9, "unused", {42}}, {23, "read", {8}}};
    const semantics::Region region(nodes, {23});
    std::vector<CanonicalFacts> facts(4);
    facts[0].product = MatrixProduct{1, 32, 8, 64};
    facts[0].bases = {42, 8};
    facts[0].results = {2};
    facts[1].product = MatrixProduct{1, 32, 64, 2};
    facts[1].operands = {2, 9};
    facts[2].bases = {9};
    facts[3].bases = {42, 9};
    facts[3].gather = {{9, 32}};
    const CanonicalPlan chain = plan_canonical(region, facts, policy, work, &boundary);
    assert(chain.steps.size() == 2 && chain.steps[0].anchor == 8);
    assert(chain.steps[1].parents == std::vector<std::size_t>{0});
    assert(chain.input_bytes == 100 && chain.parameter_bytes == 52 && chain.pruned == 1);
    const auto& pattern = std::get<ProductPattern>(chain.steps[0].replacement);
    assert(pattern.plan.work == 3072);
    assert(
        plan_canonical(semantics::Region(nodes, {23, 42}), facts, policy, work, &boundary)
            .steps.size()
        == 3
    );
    facts[1].operands = {2, 2};
    assert(plan_canonical(region, facts, policy, work, &boundary).steps.size() == 3);

    // Normalization folding precedes packing; downstream dependencies must
    // survive both contractions, including parallel paths through a fork.
    const semantics::Region projections(
        {{0, "input", {}},
         {3, "linear", {0}},
         {4, "linear", {0}},
         {5, "batch_norm", {4}},
         {8, "add", {3, 5}}},
        {8}
    );
    facts.assign(5, {});
    facts[1].linear_or_convolution = true;
    facts[1].projection = ProjectionKey{9, {}, 1, LinearProjection{32, 64}};
    facts[2] = facts[1];
    facts[3].normalization = true;
    facts[3].parameter_bytes = 16;
    facts[3].bases = {8};
    const CanonicalPlan packed = plan_canonical(projections, facts, policy, work, &boundary);
    assert(packed.source_to_step.at(5) == 1);
    assert(packed.steps.size() == 3 && packed.steps[2].parents == std::vector<std::size_t>{1});
    assert(packed.parameter_bytes == 12 && packed.folds[0].added_bias_bytes == 8);
    assert(std::holds_alternative<ProjectionPattern>(packed.steps[1].replacement));

    const semantics::Region attention(
        {{2, "bmm", {}}, {8, "scale", {2}}, {3, "softmax", {8}}, {5, "bmm", {3}}},
        {5}
    );
    facts.assign(4, {});
    facts[0].attention_product = true;
    facts[0].shapes = {{4, 6, 3}, {4, 3, 7}};
    facts[1].scale = true;
    facts[2].softmax = true;
    facts[3].attention_product = true;
    facts[3].shapes = {{4, 6, 7}, {4, 7, 2}};
    const CanonicalPlan fused = plan_canonical(attention, facts, policy, work, &boundary);
    assert(
        fused.steps.size() == 1 && std::get<AttentionPattern>(fused.steps[0].replacement).score == 2
    );

    // Charge a full attention capture, including masked work and unequal
    // value width, without PyTorch or any framework representation.
    const std::vector<expression::Instruction> input{{"load", 0}};
    const expression::Expression pairs("pairs", {"pairs"}, input);
    const expression::Expression norm("softmax", {"softmax"}, input);
    const performance::AttentionAccounting pricing(pairs, pairs, pairs, pairs, norm);
    const performance::StagePolicy stages{};
    const CanonicalModel model{stages, pricing, work, 2., 65536., 2.5};
    std::vector<performance::Operation> operations(4);
    for (std::size_t i = 0; i < operations.size(); ++i)
        operations[i].node.id = attention.operations()[i].id;
    const auto report = analyze_canonical(attention, facts, operations, policy, model, &boundary);
    assert(report.stages.stages.size() == 1 && report.metrics.attention == 1);
    const graph::Costs& costs = report.stages.stages.front().node.costs;
    assert(costs.work == 2 * 4 * 6 * 7);
    assert(costs.dx == 2.5 * costs.work);
    assert(costs.traffic == 2 * 4 * (6 * 3 + 3 * 7 + 7 * 2 + 6 * 2));
}
