#include "proofline/kernels/reduction_search.hpp"
#include "proofline/decimal.hpp"
#include "proofline/layout.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::kernels {
namespace {
using nongemm::Count;
using nongemm::Work;
using Size = occupancy::Count;

Count
divide_up(Count n, Count d) {
    return n / d + (n % d != 0);
}

Count
vector_elements(Count rows, Count width, Count bytes) {
    // A single row needs only base alignment. For many rows, the low
    // bits of the stride determine alignment even when its byte count wraps.
    const Count limit =
        bytes > 16 || width > 16 / bytes ? std::max<Count>(16, bytes) : width * bytes;
    return layout::vector_width(bytes, limit, rows > 1 ? width * bytes : 0) / bytes;
}

using Shard = ReductionShard;

double
waves(Count rows, Count pieces, Count sms) {
    if (!pieces)
        return 0.;
    if (rows <= std::numeric_limits<Count>::max() / pieces)
        return static_cast<double>(divide_up(rows * pieces, sms));
    return std::ceil(static_cast<double>(rows) * pieces / sms);
}

double
efficiency(Count rows, Count pieces, Count sms) {
    return std::max(1e-6, static_cast<double>(rows) * pieces / (waves(rows, pieces, sms) * sms));
}

std::optional<Shard>
shard(const ReductionRequest& r, Count rows, Count width, Count split, Count vector, Count bytes) {
    const bool paired = r.operation.pattern == RowPattern::paired_residual;
    const Count align = paired ? std::max<Count>(2, vector) : vector;
    Count chunk = divide_up(width, split);
    if (split > 1 && chunk % align) {
        const Count rounded = divide_up(chunk, align) * align;
        if (rounded < width)
            chunk = rounded;
        else if (paired) {
            chunk = divide_up(chunk, 2) * 2;
            if (chunk >= width)
                return {};
        }
    }
    const Count full = std::min(split, width / chunk);
    const Count tail = width - full * chunk;
    const Count active = full + (tail > 0 && full < split);
    const Count sms = static_cast<Count>(r.machine.processors);
    return Shard{
        split,
        chunk,
        std::min(vector, vector_elements(split, chunk, bytes)),
        {waves(rows, full, sms),
         static_cast<double>(chunk),
         waves(rows, active, sms),
         static_cast<double>(tail),
         waves(rows, split, sms)},
        efficiency(rows, split, sms)
    };
}

struct RowCosts {
    double rows, width, read, write, parameters, live, elements;
    bool scalar, exponential, paired;
};

RowCosts
account(const ReductionRequest& r, const ReductionGrid& grid, ReductionPlan& plan) {
    const RowOperation& op = r.operation;
    const double rows = grid.rows;
    const double width = grid.width;
    const bool scalar = op.pattern == RowPattern::scalar_loss;
    const bool exponential = op.pattern == RowPattern::exponential;
    const bool paired = op.pattern == RowPattern::paired_residual;
    const double vector = width * r.element_bytes;
    const double elements = grid.elements;
    const double read = (paired ? 2 : 1) * vector + (scalar ? 8 : 0);
    const double write = scalar ? 4 : read;
    const double parameters = op.parameter_vectors * vector;
    const double per_row = exponential ? width : scalar ? width + 1 : 1;
    plan.traffic = rows * (read + write) + parameters;
    plan.avoided_bytes = op.saved_vectors * elements * r.element_bytes;
    plan.alu = elements * op.alu_per_element;
    plan.first_scalar = rows * per_row;
    plan.second_scalar = rows * ((exponential ? 2 : 1) * per_row);
    plan.floor_seconds = std::max(
        {plan.traffic / r.machine.bandwidth,
         plan.alu / r.machine.alu_rate,
         plan.first_scalar / r.machine.scalar_rate,
         r.machine.launch}
    );
    return {
        rows,
        width,
        read,
        write,
        parameters,
        rows * vector,
        elements,
        scalar,
        exponential,
        paired
    };
}

void
price(
    const ReductionRequest& r,
    const ReductionPlan& plan,
    const RowCosts& row,
    const Shard& part,
    Count bytes,
    ReductionSchedule& c
) {
    const ReductionPolicy& p = r.policy;
    const double lanes = part.parallel;
    const double factor =
        c.vector_elements * bytes >= p.fast_vector_bytes ? 1. : p.narrow_bandwidth_fraction;
    const double bandwidth = std::max(p.bandwidth_floor_fraction, lanes * factor);
    const double cache = p.cache_fraction * r.l2_bytes;
    const double rows = row.rows;
    const double split = static_cast<double>(part.split);
    const double workspace = rows * split * 16;
    Work local{};
    std::optional<Work> merge;
    if (part.split == 1) {
        const double resident =
            std::min(rows, r.machine.processors * std::max<Size>(1, c.occupancy.resident_ctas));
        c.cache_hit = c.reread && resident * row.width * r.element_bytes <= cache;
        const double reload = c.cache_hit ? p.cache_traffic_fraction : 1.;
        local = {
            plan.traffic + (c.reread ? row.live * reload : 0.),
            plan.alu,
            c.reread ? plan.second_scalar : plan.first_scalar,
            bandwidth,
            lanes,
            0,
            0,
            0,
            0
        };
    } else if (row.scalar) {
        // A loss merge launches one CTA per row, regardless of split count.
        local = {
            rows * row.read + workspace,
            plan.alu,
            row.elements,
            bandwidth,
            lanes,
            plan.alu / row.elements,
            0,
            1,
            0
        };
        const double fill =
            efficiency(static_cast<Count>(rows), 1, static_cast<Count>(r.machine.processors));
        merge = Work{
            workspace + rows * row.write,
            rows * (4 * split + 2),
            rows * (split + 1),
            std::max(p.bandwidth_floor_fraction, fill),
            fill,
            0,
            0,
            0,
            0
        };
    } else {
        // The row-preserving second launch repeats the merge in each output CTA.
        c.cache_hit = row.live <= cache;
        const double reload = c.cache_hit ? p.cache_traffic_fraction : 1.;
        const double first = rows * row.read + (row.paired ? row.live : 0) + workspace;
        const double second = split * workspace + row.live * reload + row.parameters + row.live;
        const double exp = row.exponential ? 1. : 0.;
        const double half = .5 * (plan.alu / row.elements);
        local = {first, .5 * plan.alu, exp * row.elements, bandwidth, lanes, half, 0, exp, 0};
        merge = Work{
            second,
            .5 * plan.alu + rows * split * split * 4.,
            row.exponential ? row.elements + rows * split * split : rows * split,
            bandwidth,
            lanes,
            half,
            split * 4,
            exp,
            row.exponential ? split : 1.
        };
    }
    c.cost = nongemm::reduction(r.machine, part.geometry, local, merge, row.scalar);
}

void
consider(
    const ReductionRequest& r,
    const Shard& part,
    const RowCosts& row,
    Size threads,
    RowStrategy strategy,
    Count vector,
    Count bytes,
    ReductionPlan& plan
) {
    const ReductionPolicy& p = r.policy;
    ++plan.attempted;
    const Size cap = std::min(r.register_limit, r.limits.max_registers_per_thread);
    Size reserve = p.register_reserve;
    Count extra = 0;
    double shared = static_cast<double>(threads / r.limits.warp_size) * 8;
    if (strategy == RowStrategy::registers) {
        extra = part.chunk ? divide_up(*part.chunk, threads) : std::numeric_limits<Count>::max();
        while (part.chunk && vector > 1 && (extra % vector || *part.chunk % vector))
            vector /= 2;
    } else if (strategy == RowStrategy::shared) {
        reserve = p.shared_reserve;
        extra = std::min<Count>(8, vector);
        shared += std::ceil(part.geometry.long_width * r.element_bytes);
    } else {
        reserve = row.scalar        ? p.online_reserve
                  : part.split == 1 ? p.looped_reserve
                                    : p.split_reserve;
        extra = 2 * vector;
    }
    if (reserve > cap || extra > static_cast<Count>(cap - reserve)) {
        ++plan.rejections["register_cap_exceeded"];
        return;
    }
    if (shared > r.limits.smem_per_cta) {
        ++plan.rejections["smem_cap_exceeded"];
        return;
    }
    const Size registers = reserve + static_cast<Size>(extra);
    const occupancy::Result occupancy = occupancy::evaluate(r.limits, {registers, threads, shared});
    if (occupancy.infeasible) {
        ++plan.rejections["occupancy_infeasible"];
        return;
    }
    const bool reread =
        !row.scalar && (strategy == RowStrategy::streaming || strategy == RowStrategy::split);
    ReductionSchedule candidate{
        strategy,
        threads,
        part.split,
        part.chunk,
        vector,
        shared,
        registers,
        occupancy,
        reread,
        false,
        {}
    };
    price(r, plan, row, part, bytes, candidate);
    plan.ranked.push_back(candidate);
}

void
rank(ReductionPlan& result, std::size_t count) {
    const auto key = [](const ReductionSchedule& c) {
        return std::tuple{
            c.cost.seconds,
            c.reread,
            -decimal::round_scaled(c.occupancy.occupancy_pct, 10.)
        };
    };
    auto& rows = result.ranked;
    result.feasible = rows.size();
    std::stable_sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) {
        return key(a) < key(b);
    });
    std::set<std::tuple<RowStrategy, Size, Count>> seen;
    std::size_t kept = 0;
    for (const ReductionSchedule& c : rows) {
        auto& winner = result.winners[static_cast<std::size_t>(c.strategy)];
        if (!winner)
            winner = c;
        if (kept < count && seen.emplace(c.strategy, c.threads, c.split).second)
            rows[kept++] = c;
    }
    rows.resize(kept);
}

void
validate(const ReductionRequest& r) {
    const ReductionPolicy& p = r.policy;
    const auto valid_rate = [](double n) { return std::isfinite(n) && n > 0; };
    if (!r.top_k
        || r.register_limit < 1
        || r.limits.warp_size < 1
        || !(r.element_bytes >= 1. && r.element_bytes < 0x1p64)
        || !(r.machine.processors >= 1. && r.machine.processors < 0x1p64)
        || std::floor(r.machine.processors) != r.machine.processors
        || !valid_rate(r.machine.alu_rate)
        || !valid_rate(r.machine.scalar_rate)
        || !valid_rate(r.machine.bandwidth)
        || !(p.bandwidth_floor_fraction > 0.)
        || p.register_reserve < 0
        || p.shared_reserve < 0
        || p.shared_reserve == std::numeric_limits<Size>::max()
        || p.online_reserve < 0
        || p.looped_reserve < 0
        || p.split_reserve < 0)
        throw std::invalid_argument("invalid row reduction domain");
}
} // namespace

ReductionPlan
schedule_reduction(const ReductionRequest& r, Count rows, Count width) {
    validate(r);
    if (!rows || !width)
        throw std::invalid_argument("row dimensions must be positive");
    if (r.operation.pattern == RowPattern::paired_residual && width % 2)
        throw std::invalid_argument("adjacent rotation pairs require even hidden_dim");
    const Count bytes = static_cast<Count>(decimal::round_scaled(r.element_bytes, 1.));
    const ReductionPolicy& p = r.policy;
    const Count vector = vector_elements(rows, width, bytes);
    ReductionGrid grid{
        static_cast<double>(rows),
        static_cast<double>(width),
        static_cast<double>(rows) * width,
        vector,
        {}
    };
    for (const Count split : p.splits) {
        if (!split)
            throw std::invalid_argument("row split count must be positive");
        if (split > 1 && (rows >= r.machine.processors || width < p.split_min_width))
            continue;
        const std::optional<Shard> part = shard(r, rows, width, split, vector, bytes);
        if (!part)
            continue;
        grid.shards.push_back(*part);
    }
    return schedule_reduction(r, grid);
}

ReductionPlan
schedule_reduction(const ReductionRequest& r, const ReductionGrid& grid) {
    validate(r);
    const ReductionPolicy& p = r.policy;
    const Count bytes = static_cast<Count>(decimal::round_scaled(r.element_bytes, 1.));
    ReductionPlan plan{};
    if (!(grid.rows > 0 && grid.width > 0 && grid.elements > 0 && std::isfinite(grid.elements)))
        throw std::invalid_argument("invalid row projection dimensions");
    plan.vector_elements = grid.vector;
    const RowCosts row = account(r, grid, plan);
    std::vector<Size> admitted;
    for (const Size t : p.threads) {
        if (t <= 0 || t > r.limits.max_threads || t % r.limits.warp_size)
            continue;
        admitted.push_back(t);
        const nongemm::Capacity capacity = nongemm::capacity(
            r.limits,
            t,
            std::min(r.register_limit, r.limits.max_registers_per_thread),
            p.register_reserve,
            p.shared_reserve + 1,
            static_cast<double>(t / r.limits.warp_size) * 8,
            r.element_bytes
        );
        plan.capacity.register_elements =
            std::max(plan.capacity.register_elements, capacity.register_elements);
        plan.capacity.shared_elements =
            std::max(plan.capacity.shared_elements, capacity.shared_elements);
    }
    for (const ReductionShard& part : grid.shards) {
        const Count split = part.split;
        if ((split > 1 && grid.rows >= r.machine.processors)
            || !split
            || !part.vector
            || part.vector > 16
            || !(part.parallel > 0)
            || part.chunk == 0)
            throw std::invalid_argument("invalid row projection");
        for (const Size t : admitted) {
            if (split == 1)
                consider(r, part, row, t, RowStrategy::registers, part.vector, bytes, plan);
            // The first equal-cost candidate wins: preserve catalog and descending load order.
            for (const RowStrategy strategy :
                 {RowStrategy::shared, RowStrategy::streaming, RowStrategy::split}) {
                if ((split > 1) != (strategy == RowStrategy::split))
                    continue;
                for (Count v = part.vector; v; v /= 2)
                    consider(r, part, row, t, strategy, v, bytes, plan);
            }
        }
    }
    rank(plan, r.top_k);
    return plan;
}
} // namespace proofline::kernels
