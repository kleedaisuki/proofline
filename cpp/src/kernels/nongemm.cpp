#include "proofline/nongemm.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace proofline::nongemm {
namespace {
Count
divide_up(Count n, Count d) {
    return n / d + (n % d != 0);
}

// A resource gets credit only for stages where it was the bottleneck.
// Resolving ties by first win preserves the report's stable ordering.
template <std::size_t N>
class Attribution {
    std::array<double, N> totals{};
    std::array<std::size_t, N> first{};
    std::size_t ordinal{};

public:
    template <std::size_t Width>
    double
    add(const std::array<double, Width>& terms, std::size_t offset = 0) {
        const auto best = std::max_element(terms.begin(), terms.end());
        const std::size_t index = static_cast<std::size_t>(best - terms.begin()) + offset;
        if (first[index] == 0)
            first[index] = ++ordinal;
        totals[index] += *best;
        return *best;
    }

    [[nodiscard]] std::size_t
    winner() const {
        std::size_t best = 0;
        for (std::size_t j = 1; j < N; ++j) {
            if (totals[j] > totals[best]
                || (totals[j] == totals[best]
                    && first[j] != 0
                    && (first[best] == 0 || first[j] < first[best])))
                best = j;
        }
        return best;
    }
};
} // namespace

Capacity
capacity(
    const occupancy::Limits& limits,
    occupancy::Count threads,
    occupancy::Count register_limit,
    occupancy::Count reserve,
    occupancy::Count shared_registers,
    double scratch,
    double bytes_per_element
) {
    using Size = occupancy::Count;
    constexpr Size maximum = std::numeric_limits<Size>::max();
    if (threads <= 0
        || register_limit < 0
        || reserve < 0
        || shared_registers <= 0
        || !(bytes_per_element > 0)
        || !(scratch >= 0))
        throw std::invalid_argument("invalid row capacity inputs");
    const auto largest = [](Size hi, const auto& admitted) {
        Size lo = 0;
        while (lo < hi) {
            const Size mid = std::midpoint(hi, lo);
            if (admitted(mid))
                lo = mid;
            else
                hi = mid - 1;
        }
        return lo;
    };
    const Size per_thread = largest(register_limit - reserve, [&](Size n) {
        return !occupancy::evaluate(limits, {reserve + n, threads, scratch}).infeasible;
    });
    if (per_thread > maximum / threads)
        throw std::overflow_error("row register capacity exceeds 64-bit count");
    const double available =
        std::max(0., std::floor(limits.smem_per_cta) - scratch) / bytes_per_element;
    if (available >= static_cast<double>(maximum))
        throw std::overflow_error("row shared capacity exceeds 64-bit count");
    // All legal vector widths include scalar loads. The minimum register
    // request dominates the others for this capacity question.
    const Size shared =
        shared_registers > register_limit ? 0 : largest(static_cast<Size>(available), [&](Size n) {
            return !occupancy::evaluate(
                        limits,
                        {shared_registers,
                         threads,
                         scratch + std::ceil(static_cast<double>(n) * bytes_per_element)}
            )
                        .infeasible;
        });
    return {per_thread * threads, shared};
}

std::optional<LowerBound>
causal_floor(
    Count query,
    Count keys,
    Count rows,
    Count columns,
    Count splits,
    Count groups,
    Count processors
) {
    if (!query || !keys || !rows || !columns || !splits || !groups || !processors)
        throw std::invalid_argument("attention geometry must be positive");
    const Count blocks = divide_up(query, rows);
    const Count tiles = divide_up(keys, columns);
    // Compare the conservative product bound without ever computing an overflowing product.
    Count room = std::numeric_limits<Count>::max();
    if (columns == room)
        return std::nullopt;
    for (const Count factor :
         {blocks, splits, groups, divide_up(tiles, splits), rows, columns + 1}) {
        if (factor > room)
            return std::nullopt;
        room /= factor;
    }
    LowerBound best{};
    // A shard has >= t tiles iff it includes its (t-1)-th round-robin key.
    // Invert the causal mask per key threshold, rather than scan the query blocks.
    Count level = 0;
    Count shards = 0;
    for (Count col = 0; col < tiles; ++col) {
        const Count remaining = keys - col * columns;
        const Count masked = query > remaining ? (query - remaining) / rows : 0;
        shards += blocks - masked;
        if ((col + 1) % splits == 0 || col + 1 == tiles) {
            ++level;
            const Count waves = divide_up(shards * groups, processors);
            best.tiles = std::max(best.tiles, waves * level);
            best.scalar_ops =
                std::max(best.scalar_ops, waves * rows * (level * columns + level - 1));
            shards = 0;
        }
    }
    return best;
}

Overlap
overlap(const Machine& machine, const WorkOrder& order) {
    const double mma = std::max(
        order.tensor_work / machine.tensor_rate / order.efficiency * order.imbalance,
        order.per_processor_tensor / (machine.tensor_rate / machine.processors)
    );
    const double scalar = std::max(
        order.scalar_work / machine.scalar_rate / order.efficiency * order.imbalance,
        order.per_processor_scalar / (machine.scalar_rate / machine.processors)
    );
    return {std::max(mma, scalar) + order.exposed_fraction * std::min(mma, scalar), mma, scalar};
}

Sequence
grouped(
    const Machine& machine,
    std::span<const Projection> projections,
    std::span<const std::size_t> order,
    double up_weight_bytes,
    double down_weight_bytes
) {
    Attribution<3> attribution;
    Sequence result{};
    result.durations.reserve(2 * order.size());
    double issued = 0.0;
    double slots = 0.0;
    for (const std::size_t id : order) {
        if (id >= projections.size())
            throw std::invalid_argument("expert index outside work table");
        const Projection& p = projections[id];
        const double up = attribution.add(
            std::array{
                (up_weight_bytes + p.activation_bytes) / machine.bandwidth,
                p.up_slot_flops / machine.tensor_rate,
                machine.launch
            }
        );
        const double down = attribution.add(
            std::array{
                (down_weight_bytes + p.activation_bytes) / machine.bandwidth,
                p.down_slot_flops / machine.tensor_rate,
                machine.launch
            }
        );
        result.durations.push_back(up);
        result.durations.push_back(down);
        issued += p.up_flops + p.down_flops;
        slots += p.up_slot_flops + p.down_slot_flops;
    }
    result.efficiency = slots > 0 ? issued / slots : 0;
    result.binding = attribution.winner();
    return result;
}

double
WaveShape::floor(double per_element, double per_block) const {
    const double long_work = long_waves * (long_width * per_element + per_block);
    const double tail_work =
        tail_width > 0 ? active_waves * (tail_width * per_element + per_block) : 0;
    return std::max({long_work, tail_work, all_waves * per_block});
}

Duration
reduction(
    const Machine& machine,
    const WaveShape& geometry,
    const Work& local,
    const std::optional<Work>& merge,
    bool scalar_output
) {
    Attribution<8> attribution;
    const auto charge = [&](const Work& work, bool independent) {
        const double mem = work.bytes / machine.bandwidth / work.memory_efficiency;
        const double alu = std::max(
            work.alu / machine.alu_rate / work.compute_efficiency,
            geometry.floor(work.alu_per_element, work.alu_per_block)
                / (machine.alu_rate / machine.processors)
        );
        const double sfu = std::max(
            work.scalar / machine.scalar_rate / work.compute_efficiency,
            geometry.floor(work.scalar_per_element, work.scalar_per_block)
                / (machine.scalar_rate / machine.processors)
        );
        if (independent)
            return attribution.add(std::array{mem, alu, sfu, machine.launch}, 4);
        return attribution.add(std::array{mem, sfu, alu, machine.launch});
    };
    double duration = charge(local, false);
    if (merge)
        duration += charge(*merge, scalar_output);
    return {duration, attribution.winner()};
}
} // namespace proofline::nongemm
