#include "proofline/fusion.hpp"
#include <stdexcept>

namespace {
void
require(bool ok) {
    if (!ok)
        throw std::runtime_error("fusion contract failed");
}
} // namespace

int
main() {
    using namespace proofline::fusion;
    // Even individually convex groups can form a cycle in the quotient.
    const Graph graph({4, 9, 13, 16}, {{}, {}, {4}, {9}});
    require(graph.convex(Group{4, 16}));
    require(graph.convex(Group{9, 13}));
    require(!graph.quotient(std::vector<Group>{{4, 16}, {9, 13}}));
    require(graph.quotient(std::vector<Group>{{16}, {9}, {13}}) == Order{1, 2, 0});
    const Graph chain({20, 9, 2}, {{3}, {20}, {9}});
    require(!chain.convex(Group{20, 2}));
    require(chain.convex(Group{20, 9, 2}));

    const TileSpace domain({{32, 32, 256}, {16, 16, 128}});
    const Footprint cost{1, 1, 1, 0, 1, 1, 16, 32};
    constexpr std::array<double, 2> budgets{512, 2048};
    const Allocation plan = domain.allocate(cost, 32, budgets, 10240, 255);
    require(plan.feasible && plan.tile.rows == 16 && plan.shared_bytes == 288);
    require(!domain.allocate(cost, 32, budgets, 1024, 255).feasible);

    const std::array jobs{
        Comparison{{4, {0, 0, 0, 2}}, {1, {}}, true},
        Comparison{{2, {0, 0, 0, 8}}, {3, {}}, false},
        Comparison{{1, {}}, {2, {}}, true}
    };
    const std::array edges{Edge{0, 2}, Edge{1, 2}};
    const auto [base, candidate] = timeline(jobs, edges, {1, 1, 1, 1});
    require(base.makespan == 10 && candidate.makespan == 5);
    require(candidate.serialized == 3 && candidate.parallel == 3);
}
