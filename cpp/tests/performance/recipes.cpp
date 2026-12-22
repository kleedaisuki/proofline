#include "proofline/performance/recipes.hpp"

#include <cassert>
#include <stdexcept>

using namespace proofline::performance;
using proofline::expression::Instruction;

namespace {
Formula
literal(double number) {
    return Formula("constant", {}, std::array{Instruction{"literal", number}});
}

Formula
read(const std::string& key) {
    return Formula(key, {key}, std::array{Instruction{"load", 0.}});
}
} // namespace

int
main() {
    // When the recurrent stage is skipped, both branches still reach finish;
    // a duplicate dependency via the left branch contributes only one edge.
    const RecipeStage left{"left", {}, literal(1), literal(3), literal(5), literal(0)};
    const RecipeStage right{"right", {}, literal(1), literal(2), literal(4), literal(0)};
    const RecipeStage body{
        "body",
        {0, 1},
        read("trips"),
        read("i"),
        read("element_bytes"),
        read("Q_fwd"),
        read("W_fwd")
    };
    const RecipeStage finish{"finish", {2, 0}, literal(1), literal(1), literal(1), literal(0)};
    const OperatorRecipe recipe("test", {{"trips", literal(0)}}, {left, right, body, finish});
    const RecipeGraph skip = recipe.instantiate({2, 0, 2});
    assert(skip.nodes.size() == 3);
    assert((skip.nodes.back().parents == std::vector<proofline::graph::Id>{0, 1}));
    const RecipeGraph run = recipe.instantiate({2, 0, 2, {{"trips", 3}}});
    assert(run.nodes.size() == 6);
    assert((run.nodes.back().parents == std::vector<proofline::graph::Id>{4, 0}));
    assert(run.nodes[4].costs.dx == 2 && run.nodes[4].costs.gradient_input);
    assert(!run.nodes[2].costs.gradient_input);
    assert(run.nodes[4].costs.tiled_traffic == 2);
    assert(run.compile().evaluate({4, 2, 1, 1}, proofline::graph::Phase::Forward).work == 9);
    bool rejected = false;
    try {
        (void)recipe.instantiate({2, 0, 2, {{"trips", 1.5}}});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    const OperatorRecipe standalone("single", {}, {left});
    assert(standalone.instantiate({4, 0, 2}).boundary.inputs == 5);
    const OperatorRecipe explicit_zero("zero", {{"output_bytes", literal(0)}}, {left});
    assert(explicit_zero.instantiate({4, 0, 2}).boundary.inputs == 0);
    const AttentionAccounting
        weights(read("value"), read("masked"), read("pairs"), literal(3), read("softcap"));
    const AttentionWork all = weights.evaluate(8, 3, 7, true, true, true);
    assert(all.tensor == 7 && all.scalar == 12 && all.sfu == 8);
}
