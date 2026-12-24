#include "proofline/transformation/equality.hpp"

#include <cassert>
#include <stdexcept>

namespace eq = proofline::transformation::equality;
using proofline::expression::Instruction;

int
main() {
    const eq::Formula one("one", {}, std::vector<Instruction>{{"literal", 1}});
    const eq::Formula ten("ten", {}, std::vector<Instruction>{{"literal", 10}});
    const eq::Formula volume(
        "m*k*n",
        {"m", "k", "n"},
        std::vector<Instruction>{{"load", 0}, {"load", 1}, {"*", 0}, {"load", 2}, {"*", 0}}
    );
    const eq::Amplification stable{one, one, {}, false};
    eq::SearchPolicy policy{
        {{"matmul_reassociate"}, 8, 512, 5, 256, 1e-4, 1.01},
        {{"matmul", {"direct", {"m", "k", "n"}, {}, volume, one, one}}},
        {{"direct", stable}, {"generic", stable}}
    };
    const eq::Target target{
        1e9,
        1e10,
        2,
        {3., 1., 0.3, 96, 255, true, false},
        {4., 1., 0.5, 0.5, 0.1, 0.5, 0.1, 1., 20., 10., 1.}
    };
    const eq::ErrorBudget budget{1e-2, 1e-7, 65504, 0.05, 16, 1, 1, "fp16"};
    const eq::TensorExpression chain{
        {{{"var", {}, "X"}, {256, 16}, false},
         {{"param", {}, "A"}, {16, 256}, true},
         {{"param", {}, "B"}, {256, 16}, true},
         {{"matmul", {0, 1}}, {256, 256}, false},
         {{"matmul", {3, 2}}, {256, 16}, false}},
        4
    };

    const eq::Discovery result = eq::discover(chain, policy, target, budget, true, 200);
    assert(result.baseline.work == 2 * 256 * 256 * 16);
    assert(result.candidate.work == 256 * 16 * 16);
    assert(result.candidate.kernels == 1);
    assert(result.selected.values[3].constant);
    assert(result.selected.values[result.selected.root].term.algorithm == "mla_weight_absorption");
    const eq::Discovery training = eq::discover(chain, policy, target, budget, false, 200);
    assert(training.candidate.work == 2 * 256 * 16 * 16);
    assert(training.candidate.kernels == 2);

    // A strict storage-sensitive budget rejects the cheaper parameter fold.
    policy.amplification.emplace("mla_weight_absorption", eq::Amplification{ten, one, {}, true});
    const eq::Discovery restricted = eq::discover(chain, policy, target, budget, true, 200);
    assert(restricted.candidate.work == restricted.baseline.work);
    assert(!restricted.rejected.empty());
    assert(restricted.rejected.front().reason == eq::Rejection::Unstable);

    const eq::Discovery capped = eq::discover(chain, policy, target, budget, true, 5);
    assert(capped.applications == 0 && capped.nodes == 5 && capped.classes == 5);

    // Transpose exchanges the final axes of a batched value. The involution
    // needs just a union even when input construction used the full budget.
    const eq::TensorExpression twice{
        {{{"var", {}, "tokens"}, {4, 3, 32, 7}, false},
         {{"transpose", {0}}, {4, 3, 7, 32}, false},
         {{"transpose", {1}}, {4, 3, 32, 7}, false}},
        2
    };
    const eq::Discovery unchanged = eq::discover(twice, policy, target, budget, false, 3);
    assert(unchanged.selected.values.size() == 3);
    policy.rewrites.rules.insert("transpose_matmul");
    const eq::Discovery cancelled = eq::discover(twice, policy, target, budget, false, 3);
    assert(cancelled.selected.values.size() == 1);
    assert(cancelled.selected.values.front().term.symbol == "tokens");
    assert(cancelled.selected.values.front().shape == twice.values.front().shape);
    assert(cancelled.classes == 2 && cancelled.applications == 1);

    eq::TensorExpression invalid = chain;
    invalid.values.front().term.inputs = {0};
    try {
        (void)eq::discover(invalid, policy, target, budget, true, 20);
        assert(false);
    } catch (const std::invalid_argument&) {}
}
