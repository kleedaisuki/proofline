#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace proofline::pipeline {
using Stage = std::size_t;
using Edges = std::vector<std::vector<Stage>>;

// The frontend maps arbitrary operation identifiers to dense input positions.
std::vector<Stage> stable_order(const Edges& children);

// Maximum number of consumer tiles intersected by one of the first count
// contiguous producer slices when the two layouts share a common origin.
std::uint64_t max_intersections(std::uint64_t count, std::uint64_t slice, std::uint64_t tile);

struct Wave {
    double penalty;
    std::uint64_t blocks;
    double utilization;
};

Wave wave_cost(
    std::uint64_t rows,
    std::uint64_t columns,
    std::uint64_t batch,
    std::uint64_t tile_rows,
    std::uint64_t tile_columns,
    std::uint64_t units,
    double ideal_seconds,
    double efficiency_floor
);

namespace detail {
// A producer's prefix can satisfy several consumers. Charge only the
// pointwise maximum of their demands across each intervening boundary.
template <typename Quantity>
class Peak {
    struct Node {
        Quantity high, lazy;
    };

    std::vector<Node> nodes_;
    Stage count_;
    Quantity zero_;

    void
    add(Node& node, const Quantity& increment) {
        node.high = node.high + increment;
        node.lazy = node.lazy + increment;
    }

    Quantity
    update(Stage index, Stage lo, Stage hi, Stage begin, Stage end, const Quantity& increment) {
        Node& node = nodes_[index];
        if (begin <= lo && hi <= end) {
            if (zero_ < increment) {
                add(node, increment);
            }
            return node.high;
        }
        Node& left = nodes_[2 * index];
        Node& right = nodes_[2 * index + 1];
        if (zero_ < node.lazy) {
            add(left, node.lazy);
            add(right, node.lazy);
            node.lazy = zero_;
        }
        const Stage mid = lo + (hi - lo) / 2;
        Quantity peak = zero_;
        if (begin < mid) {
            peak = update(2 * index, lo, mid, begin, end, increment);
        }
        if (mid < end) {
            peak = std::max(peak, update(2 * index + 1, mid, hi, begin, end, increment));
        }
        node.high = std::max(left.high, right.high);
        return peak;
    }

public:
    Peak(Stage count, const Quantity& zero)
        : nodes_(4 * count, Node{zero, zero}),
          count_(count),
          zero_(zero) {}

    Quantity
    maximum(Stage begin, Stage end) {
        return update(1, 0, count_, begin, end, zero_);
    }

    void
    reserve(Stage begin, Stage end, const Quantity& amount) {
        update(1, 0, count_, begin, end, amount);
    }
};
} // namespace detail

// Use the same allocation algorithm for integral bytes and for arbitrary
// precision ledgers. Quantities need only exact addition, subtraction and <.
template <typename Quantity>
using Grants = std::vector<std::tuple<Stage, Stage, Quantity>>;

template <typename Quantity>
Grants<Quantity>
allocate(
    const Edges& parents,
    const std::vector<Quantity>& outputs,
    std::vector<Quantity> reads,
    const Quantity& capacity,
    Quantity budget
) {
    const Stage count = parents.size();
    if (outputs.size() != count || reads.size() != count) {
        throw std::invalid_argument("pipeline stage counts differ");
    }
    const Quantity zero = capacity - capacity;
    if (capacity < zero || budget < zero) {
        throw std::invalid_argument("pipeline capacity and budget must be nonnegative");
    }

    struct Segment {
        Stage begin, end;
        Quantity amount;
    };

    std::vector<std::vector<Segment>> tracks(count);
    std::vector<Stage> last(count, count);
    detail::Peak<Quantity> used(count, zero);
    Grants<Quantity> grants;
    for (Stage i = 0; i < count; ++i) {
        if (outputs[i] < zero || reads[i] < zero) {
            throw std::invalid_argument("pipeline traffic must be nonnegative");
        }
        for (const Stage p : parents[i]) {
            if (p >= i || last[p] == i) {
                throw std::invalid_argument("expected distinct predecessors in topological order");
            }
            last[p] = i;
            if (capacity < outputs[p]) {
                continue;
            }
            Quantity grant = std::min({outputs[p], reads[i], budget});
            if (!(zero < grant)) {
                continue;
            }
            std::vector<Segment>& segments = tracks[p];
            const Stage tail = segments.empty() ? p : segments.back().end;
            grant = std::min(grant, capacity - used.maximum(tail, i));
            // Earlier segments already account for part of this producer.
            for (auto seg = segments.rbegin(); seg != segments.rend() && seg->amount < grant;
                 ++seg) {
                const Quantity slack = capacity - used.maximum(seg->begin, seg->end);
                grant = std::min(grant, slack + seg->amount);
            }
            if (!(zero < grant)) {
                continue;
            }
            Stage begin = tail;
            used.reserve(tail, i, grant);
            while (!segments.empty() && !(grant < segments.back().amount)) {
                const Segment& prior = segments.back();
                if (prior.amount < grant) {
                    used.reserve(prior.begin, prior.end, grant - prior.amount);
                }
                begin = prior.begin;
                segments.pop_back();
            }
            segments.push_back({begin, i, grant});
            reads[i] = reads[i] - grant;
            budget = budget - grant;
            grants.emplace_back(p, i, grant);
        }
    }
    return grants;
}
} // namespace proofline::pipeline
