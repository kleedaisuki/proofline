#include "proofline/transformation/blueprint.hpp"

#include <cassert>

int
main() {
    using namespace proofline::transformation;
    using proofline::fusion::Group;
    using proofline::semantics::Region;
    using Role = BlueprintRole;
    using Kind = BlueprintKind;
    proofline::schedule::Machine machine{};
    machine.limits.warp_size = 32;
    machine.limits.max_warps = 64;
    proofline::kernels::SpatialPolicy policy{};
    policy.threads = 128;
    policy.element_bytes = 2;
    const proofline::kernels::SpatialModel model({}, policy, machine);
    const PartitionLimits limits{1e6, 48, 96, 25, {}};

    // Both projections have the same input view. The third is a consumer,
    // which must stay outside the sibling group even with a matching key.
    const ProjectionKey key{1, {}, 1, LinearProjection{32, 128}};
    const Region region(
        {{5, "weight", {}}, {6, "cast", {5}}, {7, "q", {6}}, {8, "k", {6}}, {9, "out", {8}}},
        {7, 9}
    );
    const std::vector<BlueprintFacts> facts{
        {.id = 5,
         .role = Role::Pointwise,
         .pure_internal = true,
         .invariant_source = true,
         .trainable = true},
        {.id = 6, .role = Role::Pointwise, .pure_internal = true},
        {.id = 7, .role = Role::Gemm, .projection = key},
        {.id = 8, .role = Role::Gemm, .projection = key},
        {.id = 9, .role = Role::Gemm, .projection = key}
    };
    const Blueprint inference(region, facts, true, false);
    assert(inference.active().size() == 3);
    const auto plan = inference.partition({}, model, limits);
    assert(plan.size() == 2 && plan[0].kind == Kind::Cublas && plan[0].members == Group({7, 8}));
    assert(plan[1].members == Group{9});
    assert(Blueprint(region, facts, true, true).active().size() == 5);

    // K/V expansions that escape are observable even when used only once.
    const std::vector<proofline::semantics::Instruction> input{
        {1, "repeat_interleave", {}},
        {2, "attention", {1}},
        {3, "clone", {2}}
    };
    const std::vector<BlueprintFacts> ops{
        {.id = 1, .role = Role::Pointwise},
        {.id = 2, .role = Role::Attention, .expansions = {1}},
        {.id = 3, .role = Role::Pointwise, .layout_copy = true}
    };
    const auto folded =
        Blueprint(Region(input, {3}), ops, false, false).partition({}, model, limits);
    assert(folded.size() == 1 && folded.front().kind == Kind::Attention);
    assert(folded.front().members == Group({2, 1, 3}));
    assert(folded.front().expansions == Group{1});
    const auto live =
        Blueprint(Region(input, {1, 2, 3}), ops, false, false).partition({}, model, limits);
    assert(live.size() == 3 && live[1].expansions.empty());

    const std::vector<Group> patterns{{7, 9}, {7, 8}};
    const auto manual = inference.partition(patterns, model, limits);
    assert(manual.size() == 2 && manual.back().manual_attention == 0);
    assert(manual.front().members == Group{8});
}
