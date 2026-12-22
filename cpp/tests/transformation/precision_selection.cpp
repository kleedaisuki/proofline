#include "proofline/transformation/precision_selection.hpp"
#include <array>
#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::transformation;
    using proofline::precision::Assignment;
    const std::array<RecipeRating, 5> rows{
        {{0.01, 4}, {std::nullopt, 1}, {0.01, 4}, {0.03, 2}, {0.02, 4}}
    };
    const RecipeSelection ranking = select_recipes(rows, std::array{0.03, 0.001, 0.02});
    assert((ranking.frontier == Assignment{0, 3}));
    assert(ranking.recommendations[0] == 3 && !ranking.recommendations[1]);
    assert(ranking.recommendations[2] == 0);

    // Options arrive in different orders; the public indices stay local to
    // each layer. Under .15 only the first layer can use the cheaper recipe.
    const std::vector<PrecisionLayer> layers{
        {{{1, 0.1, 2, 2}, {0, 0, 10, 4}}, 100},
        {{{0, 0, 10, 4}, {1, 0.2, 3, 2}}, 25}
    };
    const std::array budgets{0.15};
    const PrecisionSession fast(layers, 2, budgets, {100, 4e8, 1, false, true});
    assert(!fast.pending());
    const BudgetAllocation& mix = fast.allocations().front();
    assert(mix.feasible && mix.assignment == Assignment({0, 0}));
    assert(mix.latency_us == 13 && mix.cast_us == 1 && !mix.trial);
    const PrecisionSession expensive(layers, 2, budgets, {100, 4e7, 1, false, true});
    const BudgetAllocation& fallback = expensive.allocations().front();
    assert(fallback.assignment == Assignment({1, 0}));
    assert(fallback.latency_us == 20 && fallback.cast_us == 0);

    PrecisionSession checked(layers, 2, budgets, {100, 4e8, 1, true, true});
    assert(checked.pending()->assignment == Assignment({1, 0}));
    checked.observe(0, 0.);
    assert(checked.pending()->assignment == Assignment({0, 1}));
    checked.observe(1, std::nullopt); // Overflow disqualifies this uniform baseline.
    try {
        checked.observe(1, 0.0);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(checked.pending()->assignment == Assignment({0, 0}));
    checked.observe(2, 0.5); // Extra coupling prompts a local upgrade.
    assert(checked.pending()->assignment == Assignment({1, 0}));
    checked.observe(3, 0.0);
    assert(!checked.pending() && checked.uniforms().size() == 1);
    assert(checked.allocations()[0].tighten_steps == 1);
    assert(checked.allocations()[0].trial == 3 && checked.allocations()[0].feasible);

    PrecisionSession replay(layers, 2, budgets, {100, 4e7, 1, true, true});
    replay.observe(0, 0.0);
    replay.observe(1, 0.25);
    replay.observe(2, 0.1);
    // Actual latency including casts loses to uniform; recheck the returned assignment.
    assert(replay.pending()->assignment == Assignment({1, 0}));
    replay.observe(3, std::nullopt);
    assert(!replay.allocations()[0].feasible && replay.allocations()[0].trial == 3);
}
