#pragma once

#include "../../src/transformation/machine_memory.hpp"

#include <algorithm>
#include <array>
#include <cassert>

inline void
test_machine_memory() {
    using namespace proofline::transformation::machine;
    using proofline::compiler::Index;
    using Steps = std::vector<proofline::compiler::Edge>;

    // Neither leaf storage nor the common result consumes temporary bytes.
    const auto one = memory_orders(1, {}, {});
    assert(one.size() == 1 && one.front().steps.empty() && one.front().peak_bytes == 0);
    const auto two = memory_orders(2, {}, [](Index, Index, Index) { return std::pair{2., 64.}; });
    assert(two.size() == 1 && two.front().peak_bytes == 64 && two.front().score == 2);

    // The left output (24 bytes) remains live while the right product
    // allocates both its 12-byte result and its 100-byte workspace.
    const auto balanced = memory_orders(
        4,
        [](Index i, Index) { return i == 0 ? 24. : 12.; },
        [](Index i, Index, Index j) {
            return std::pair{j - i == 3 ? 100. : 1., i == 2 ? 100. : 5.};
        }
    );
    assert((balanced.back().steps == Steps{{0, 1}, {2, 3}, {4, 5}}));
    assert(balanced.back().peak_bytes == 136 && balanced.back().score == 3);

    // Exhaustive optima over all 42 trees. Interior budgets require plans
    // distinct from both the least-work and the least-storage trees.
    constexpr std::array<double, 7> dims{128, 8, 64, 2, 4, 128, 8};
    constexpr Index n = dims.size() - 1;
    constexpr std::array<double, 4> peaks{384, 1152, 1216, 2112};
    constexpr std::array<double, 4> work{27008, 24832, 18560, 16384};
    Index prices = 0;
    const auto orders = memory_orders(
        n,
        [&](Index i, Index j) { return 4 * dims[i] * dims[j]; },
        [&](Index i, Index k, Index j) {
            ++prices;
            return std::pair{2 * dims[i] * dims[k] * dims[j], 0.};
        }
    );
    assert(prices == n * (n - 1) * (n + 1) / 6);
    assert(orders.size() == peaks.size());
    for (Index p = 0; p < orders.size(); ++p) {
        const MemoryOrder& order = orders[p];
        assert(order.peak_bytes == peaks[p] && order.score == work[p]);
        assert(order.steps.size() == n - 1);

        // Replay the actual SSA slots, releasing inputs after their consumer.
        struct Slot {
            Index first, last;
            double bytes;
        };

        std::vector<Slot> slots;
        for (Index i = 0; i < n; ++i)
            slots.push_back({i, i + 1, 0});
        double live = 0, peak = 0, score = 0;
        for (const auto& [a, b] : order.steps) {
            const Slot left = slots.at(a), right = slots.at(b);
            assert(left.last == right.first);
            const double elements = dims[left.first] * dims[right.last];
            score += 2 * elements * dims[left.last];
            const double output = slots.size() == 2 * n - 2 ? 0 : 4 * elements;
            live += output;
            peak = std::max(peak, live);
            live -= left.bytes + right.bytes;
            slots.push_back({left.first, right.last, output});
        }
        assert(live == 0 && peak == order.peak_bytes && score == order.score);
    }
}
