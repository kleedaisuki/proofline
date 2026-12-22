#include "proofline/ptx.hpp"

#include <array>
#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::ptx;
    // Unreachable block 3 points to EXIT; the live branch through 2 never exits.
    const ControlFlow split = analyze_cfg({{1, 2}, {4}, {2}, {4}, {}});
    assert(split.immediate == Parents({0, 0, 0, std::nullopt, 1}));
    assert(split.post_immediate == Parents({1, 4, std::nullopt, std::nullopt, 4}));
    assert(split.loops.size() == 1);
    assert(split.loops.front().headers == Blocks{2});
    assert(split.loops.front().latches == Blocks{2});

    assert(split.dominates(1, 4));
    assert(!split.dominates(1, 3));
    assert(split.guarded_by(0, 2).size() == 1);
    assert(split.guarded_by(2, 2).empty());

    const ControlFlow multiple = analyze_cfg({{1, 2}, {2, 3}, {1, 3}, {}});
    assert(multiple.guarded_by(0, 1).empty());
    assert(multiple.loops.size() == 1);
    assert(multiple.loops.front().irreducible);
    assert(multiple.loops.front().headers == Blocks({1, 2}));
    assert(multiple.loops.front().latches == Blocks({1, 2}));

    // The dependency graph is reversed in input order. Vertex 4 is independent.
    constexpr std::array<Edge, 4> deps{{{2, 3}, {1, 2}, {0, 1}, {0, 3}}};
    const Ranks ranks = event_ranks(5, deps);
    assert(!ranks.cycle_node);
    assert(ranks.levels == Blocks({0, 1, 2, 3, 0}));
    // 0 is stalled, but only 1 and 2 form a cycle.
    constexpr std::array<Edge, 3> ring{{{1, 0}, {1, 2}, {2, 1}}};
    const Ranks cyclic = event_ranks(3, ring);
    assert(cyclic.cycle_node == 1 || cyclic.cycle_node == 2);
    assert(cyclic.levels.empty());

    Adjacency deep(50001);
    for (Block b = 1; b < deep.size(); ++b)
        deep[b - 1].push_back(b);
    const ControlFlow graph = analyze_cfg(deep);
    assert(graph.immediate.back() == deep.size() - 2);
    assert(graph.post_immediate.front() == 1);
    assert(graph.loops.empty());
    try {
        deep[5].push_back(deep.size());
        (void)analyze_cfg(deep);
        assert(false);
    } catch (const std::invalid_argument&) {}
}
