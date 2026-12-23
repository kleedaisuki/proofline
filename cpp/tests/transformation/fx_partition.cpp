#include "proofline/transformation/fx_partition.hpp"
#include <cassert>

int
main() {
    using namespace proofline::transformation;
    using proofline::semantics::Effect;
    using proofline::semantics::Region;

    // A surviving second consumer must read the pre-normalization value.
    const Region residual(
        {{0, "x", {}}, {1, "add", {0, 0}}, {2, "softmax", {1}}, {3, "mul", {2, 1}}},
        {3}
    );
    const std::vector<FxCapability> facts{
        {1, FxRole::Add},
        {2, FxRole::Reduction, {2}, 1},
        {3, FxRole::Pointwise}
    };
    const auto plan = partition_fx(residual, facts);
    assert(plan.size() == 2);
    assert(plan[0].role == FxRole::Reduction && plan[0].residual == 1);
    assert(plan[0].outputs == (std::vector<proofline::semantics::Id>{2, 1}));
    assert(plan[0].epilogue.empty());
    assert(plan[1].role == FxRole::Pointwise);

    // Independent writes fence regions even without a direct edge.
    const Region effect(
        {{0, "x", {}}, {1, "mm", {0}}, {2, "write", {0}, Effect::Write}, {3, "relu", {1}}},
        {3}
    );
    const auto guarded = partition_fx(
        effect,
        std::vector<FxCapability>{
            {1, FxRole::Product},
            {2, FxRole::Pointwise},
            {3, FxRole::Pointwise}
        }
    );
    assert(guarded.size() == 3 && guarded[0].epilogue.empty());
    assert(guarded[1].role == FxRole::Reference);
}
