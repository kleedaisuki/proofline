#include "proofline/transformation/rewrites.hpp"

#include <cassert>

int
main() {
    using namespace proofline::transformation::rewrites;
    using proofline::expression::Expression;
    using proofline::expression::Instruction;
    using proofline::semantics::Effect;
    using proofline::semantics::Region;
    const std::vector<Instruction> work{{"literal", 2}, {"load", 0}, {"*", 0}};
    RewritePolicy policy{Expression("2 * macs", {"macs"}, work)};
    const std::vector<Traits>
        traits{{}, {OperationKind::Other, 1}, {}, {OperationKind::Other, 1}, {}};
    const Region pure(
        {{3, "x", {}}, {4, "sin", {3}}, {5, "other", {3}}, {6, "sin", {3}}, {7, "add", {4, 6}}},
        {7}
    );
    const RewritePlan result = plan_rewrites(pure, traits, policy);
    assert(result.edits.size() == 1 && result.edits[0].action == Action::Reuse);
    assert(result.edits[0].members.at(0) == 6 && result.edits[0].operands.at(0) == 4);
    const Region mutation(
        {{3, "x", {}},
         {4, "sin", {3}},
         {5, "add_", {3}, Effect::Write, 3},
         {6, "sin", {3}},
         {7, "add", {4, 6}}},
        {7}
    );
    const RewritePlan kept = plan_rewrites(mutation, traits, policy);
    assert(kept.edits.empty() && kept.effects.size() == 1 && kept.effects.front() == 5);
    const Region observable(
        {{3, "x", {}}, {4, "sin", {3}}, {5, "other", {3}}, {6, "sin", {3}}, {7, "add", {4, 6}}},
        {6, 7}
    );
    assert(plan_rewrites(observable, traits, policy).edits.empty());

    const std::vector<proofline::semantics::Instruction> input{
        {10, "x", {}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
        {20, "b", {}, Effect::Pure, {}, {}, "", {{16, 256}}, "float32"},
        {30, "xb", {10, 20}, Effect::Pure, {}, {}, "", {{256, 256}}, "float32"},
        {40, "c", {}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
        {50, "result", {30, 40}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
    };
    const std::vector<Traits>
        products{{}, {}, {OperationKind::Product}, {}, {OperationKind::Product}};
    const Region chain(input, {50});
    assert(plan_rewrites(chain, products, policy).edits.empty());
    policy.numerics = Numerics::Algebraic;
    const RewritePlan optimized = plan_rewrites(chain, products, policy);
    assert(optimized.edits.size() == 1 && optimized.edits[0].action == Action::Reassociate);
    assert(optimized.edits[0].replacement_work == 262144);
    assert(optimized.edits[0].operands == std::vector<proofline::semantics::Id>({10, 20, 40}));
    assert(plan_rewrites(Region(input, {30, 50}), products, policy).edits.empty());
}
