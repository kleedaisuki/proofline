#include "proofline/transformation/checkpoints.hpp"
#include <cassert>
#include <limits>
#include <random>

using namespace proofline::transformation::checkpoints;

int
main() {
    // All blocks retain some live inputs. Greedily picking the greatest
    // release-per-second option first would cost 10 rather than 6 seconds.
    const std::vector<Block> layers{{12, 6, 4., true}, {14, 6, 6., true}, {30, 0, 1., false}};
    const auto exact = plan(layers, 49, false, 1);
    assert(exact.indices == std::vector<std::size_t>{1});
    assert(exact.baseline_bytes == 57 && exact.selected_bytes == 49);
    assert(exact.feasible() && exact.recompute_seconds == 6.);
    assert(plan(layers, 57, false, 1).indices.empty());
    const auto infeasible = plan(layers, 42, false, 1);
    assert(!infeasible.feasible() && infeasible.selected_bytes == 43);
    assert(plan(layers, {}, true, 1).selected_bytes == 43);
    const std::vector<Block> stack(1024, {4096, 1024, 1., true});
    const auto uniform = plan(stack, 2048 * 1024, false);
    assert(
        uniform.indices.size() == 683
        && uniform.indices.front() == 0
        && uniform.indices.back() == 682
    );

    std::mt19937 rng(37);
    for (std::size_t trial = 0; trial < 120; ++trial) {
        std::vector<Block> blocks;
        for (std::size_t i = 0; i < 9; ++i)
            blocks.push_back(
                {rng() % 64, rng() % 32, static_cast<double>(rng() % 8), rng() % 7 != 0}
            );
        const std::uint64_t budget = rng() % 384;
        double best = std::numeric_limits<double>::infinity();
        std::uint64_t minimum = std::numeric_limits<std::uint64_t>::max();
        for (unsigned mask = 0; mask < (1u << blocks.size()); ++mask) {
            double cost = 0;
            std::uint64_t bytes = 0;
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                const auto& b = blocks[i];
                const bool take = b.eligible && (mask & (1u << i));
                cost += take ? b.recompute_seconds : 0.;
                bytes += take ? b.checkpoint_bytes : b.saved_bytes;
            }
            if (bytes <= budget && cost < best)
                best = cost;
            if (bytes < minimum)
                minimum = bytes;
        }
        const auto result = plan(blocks, budget, false);
        assert(result.feasible() == (minimum <= budget));
        if (result.feasible())
            assert(result.selected_bytes <= budget && result.recompute_seconds == best);
        else
            assert(result.selected_bytes == minimum);
    }
}
