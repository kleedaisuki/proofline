#include "proofline/transformation/alternatives.hpp"

#include <cassert>

int
main() {
    using namespace proofline;
    using namespace proofline::transformation;
    const std::vector<expression::Instruction> tape{{"literal", 2}, {"load", 0}, {"*", 0}};
    const expression::Expression cost("2 * macs", {"macs"}, tape);
    AlternativePolicy rules{true, true, true, true, true, 0, 0, 2, 16, 5, 5, 6};
    // Sparse IDs and a shared input. A consumed intermediate cannot
    // simultaneously participate in projection packing and reassociation.
    const std::vector<semantics::Instruction> ops =
        {{50, "up", {}}, {60, "down", {50}}, {2, "query", {}}, {4, "key", {}}, {7, "conv", {}}};
    const semantics::Region region(ops, {60, 2, 4, 7});
    const MatrixStage expand{1, 256, 16, 256, 10, true, false, false, {}, {}, {}};
    const MatrixStage contract{1, 256, 256, 16, {}, true, false, false, {}, {}, {}};
    const ConvolutionStage conv{1, 64, 64, 32, 32, 3, 3, true};
    const StageCost mm{2097152, 1000000, 1};
    const std::vector<StageFacts>
        facts{{mm, expand, 4096, 32, true}, {mm, contract}, {mm, expand}, {mm, expand}, {mm, conv}};
    const auto choices = enumerate_alternatives(region, facts, 4, 262144, true, rules, cost);
    assert(choices.size() == 4);
    const Association& assoc = std::get<Association>(choices[0].choice);
    assert(assoc.improvement && assoc.improvement->work == 262144);
    assert(std::get<PackedColumns>(choices[1].choice).width == 512);
    assert(std::get<ConvolutionMethods>(choices[2].choice).winograd_work.has_value());
    assert(std::get<Recompute>(choices[3].choice).work == 32);
    rules.minimum_gain = 1;
    const auto constrained = enumerate_alternatives(region, facts, 4, 1, false, rules, cost);
    assert(constrained.size() == 2);
    assert(!std::get<Association>(constrained[0].choice).improvement);
    const semantics::Region exported(ops, {50, 60, 2, 4, 7});
    const auto observed = enumerate_alternatives(exported, facts, 4, 1, false, rules, cost);
    assert(observed.size() == 1);
    assert(std::get<PackedColumns>(observed.front().choice).width == 768);
}
