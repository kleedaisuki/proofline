#include "machine_memory.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace proofline::transformation::machine {
namespace {
using compiler::Index;

// Each interval has one output size for every parenthesization. Its states
// occupy a contiguous range in the arena; the first n states are the leaves.
struct Interval {
    Index begin{}, end{};
    double output{};
};

struct State {
    double peak{}, score{};
    Index left{}, right{};
};

// Increasing peak, strictly decreasing score. Ties keep the earlier split.
void
offer(std::vector<State>& frontier, State candidate) {
    const auto at = std::lower_bound(
        frontier.begin(),
        frontier.end(),
        candidate.peak,
        [](const State& state, double peak) { return state.peak < peak; }
    );
    if (at != frontier.begin() && (at - 1)->score <= candidate.score)
        return;
    if (at != frontier.end() && at->peak == candidate.peak && at->score <= candidate.score)
        return;
    if (at == frontier.end() || at->score < candidate.score) {
        frontier.insert(at, candidate);
        return;
    }
    *at = candidate;
    auto next = at + 1;
    while (next != frontier.end() && next->score >= candidate.score)
        ++next;
    frontier.erase(at + 1, next);
}

void
join(
    std::vector<State>& frontier,
    const std::vector<State>& arena,
    Interval left,
    Interval right,
    double output,
    std::pair<double, double> price
) {
    const auto [score, workspace] = price;
    Index l = left.begin, r = right.begin;
    double peak = std::max(
        {arena[l].peak,
         left.output + arena[r].peak,
         left.output + right.output + output + workspace}
    );
    // At a fixed parent budget each child independently chooses its fastest
    // affordable state. Keep the left result alive throughout the right child.
    // Sweep their breakpoints once instead of enumerating all pairs.
    for (;;) {
        while (l + 1 < left.end && arena[l + 1].peak <= peak)
            ++l;
        while (r + 1 < right.end && left.output + arena[r + 1].peak <= peak)
            ++r;
        offer(frontier, {peak, arena[l].score + arena[r].score + score, l, r});
        if (l + 1 == left.end && r + 1 == right.end)
            return;
        constexpr double infinity = std::numeric_limits<double>::infinity();
        peak = std::min(
            l + 1 < left.end ? arena[l + 1].peak : infinity,
            r + 1 < right.end ? left.output + arena[r + 1].peak : infinity
        );
    }
}

MemoryOrder
materialize(const std::vector<State>& arena, Index factors, Index root) {
    MemoryOrder order{{}, arena[root].peak, arena[root].score};
    order.steps.reserve(factors - 1);

    struct Visit {
        Index node;
        bool emit;
    };

    std::vector<Visit> pending{{root, false}};
    std::vector<Index> slots;
    while (!pending.empty()) {
        const auto [node, emit] = pending.back();
        pending.pop_back();
        if (node < factors) {
            slots.push_back(node);
        } else if (emit) {
            const Index right = slots.back();
            slots.pop_back();
            order.steps.emplace_back(slots.back(), right);
            slots.back() = factors + order.steps.size() - 1;
        } else {
            pending.push_back({node, true});
            pending.push_back({arena[node].right, false});
            pending.push_back({arena[node].left, false});
        }
    }
    return order;
}
} // namespace

std::vector<MemoryOrder>
memory_orders(Index factors, const Storage& bytes, const Price& price) {
    if (factors == 0)
        return {};
    if (factors > std::vector<Interval>().max_size() / factors)
        throw std::length_error("matrix product interval table exceeds addressable size");
    std::vector<Interval> table(factors * factors);
    const auto interval = [&](Index i, Index j) -> Interval& { return table[i * factors + j - 1]; };
    std::vector<State> arena(factors);
    std::vector<State> frontier;
    for (Index i = 0; i < factors; ++i)
        interval(i, i + 1) = {i, i + 1, 0};
    for (Index length = 2; length <= factors; ++length) {
        for (Index i = 0; i + length <= factors; ++i) {
            const Index j = i + length;
            const double output = length == factors ? 0 : bytes(i, j);
            frontier.clear();
            for (Index k = i + 1; k < j; ++k)
                join(frontier, arena, interval(i, k), interval(k, j), output, price(i, k, j));
            interval(i, j) = {arena.size(), arena.size() + frontier.size(), output};
            arena.insert(arena.end(), frontier.begin(), frontier.end());
        }
    }
    const Interval root = interval(0, factors);
    std::vector<MemoryOrder> orders;
    orders.reserve(root.end - root.begin);
    for (Index index = root.begin; index < root.end; ++index)
        orders.push_back(materialize(arena, factors, index));
    return orders;
}
} // namespace proofline::transformation::machine
