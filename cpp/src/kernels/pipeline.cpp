#include "proofline/pipeline.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <queue>

namespace proofline::pipeline {
std::uint64_t
max_intersections(std::uint64_t count, std::uint64_t slice, std::uint64_t tile) {
    if (tile == 0) {
        throw std::invalid_argument("consumer tile width must be positive");
    }
    if (count == 0) {
        return 0;
    }
    const std::uint64_t full = slice / tile;
    const std::uint64_t extra = slice % tile;
    if (extra == 0) {
        return full;
    }
    // Slice k starts at offset k*extra mod tile. The first strict crossing
    // occurs at k=floor(tile/extra), unless the slices always line up exactly.
    const bool crosses = tile % extra != 0 && count > tile / extra;
    return full + 1 + crosses;
}

std::vector<Stage>
stable_order(const Edges& children) {
    const Stage n = children.size();
    std::vector<Stage> remaining(n, 0);
    for (const std::vector<Stage>& consumers : children) {
        for (const Stage consumer : consumers) {
            if (consumer >= n) {
                throw std::invalid_argument("pipeline child outside graph");
            }
            ++remaining[consumer];
        }
    }
    std::priority_queue<Stage, std::vector<Stage>, std::greater<Stage>> ready;
    for (Stage i = 0; i < n; ++i) {
        if (remaining[i] == 0) {
            ready.push(i);
        }
    }
    std::vector<Stage> order;
    order.reserve(n);
    while (!ready.empty()) {
        const Stage current = ready.top();
        ready.pop();
        order.push_back(current);
        for (const Stage child : children[current]) {
            if (--remaining[child] == 0) {
                ready.push(child);
            }
        }
    }
    if (order.size() != n) {
        throw std::invalid_argument("ComputeDAG contains a dependency cycle; acyclic DAG required");
    }
    return order;
}

namespace {
std::uint64_t
blocks_for(std::uint64_t count, std::uint64_t tile) {
    return count / tile + (count % tile != 0);
}

std::uint64_t
product(std::uint64_t x, std::uint64_t y) {
    if (y != 0 && x > std::numeric_limits<std::uint64_t>::max() / y) {
        throw std::overflow_error("CTA grid exceeds 64-bit capacity");
    }
    return x * y;
}
} // namespace

Wave
wave_cost(
    std::uint64_t rows,
    std::uint64_t columns,
    std::uint64_t batch,
    std::uint64_t tile_rows,
    std::uint64_t tile_columns,
    std::uint64_t units,
    double ideal_seconds,
    double efficiency_floor
) {
    if (tile_rows == 0
        || tile_columns == 0
        || units == 0
        || !std::isfinite(ideal_seconds)
        || ideal_seconds < 0
        || !(efficiency_floor > 0 && efficiency_floor <= 1)) {
        throw std::invalid_argument("invalid wave capacity, efficiency or duration");
    }
    if (units == 1 || ideal_seconds == 0) {
        return {0, 1, 1};
    }
    const std::uint64_t grid = std::max<std::uint64_t>(
        1,
        product(
            batch,
            product(
                blocks_for(std::max<std::uint64_t>(1, rows), tile_rows),
                blocks_for(std::max<std::uint64_t>(1, columns), tile_columns)
            )
        )
    );
    const double active = static_cast<double>(grid);
    const double width = static_cast<double>(units);
    const double efficiency = active / (static_cast<double>(blocks_for(grid, units)) * width);
    return {
        std::max(0., ideal_seconds / std::max(efficiency, efficiency_floor) - ideal_seconds),
        grid,
        std::min(1., active / width)
    };
}
} // namespace proofline::pipeline
