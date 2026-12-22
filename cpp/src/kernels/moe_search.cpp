#include "moe_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::kernels {
namespace {
using Count = nongemm::Count;

// Preserve small tails when many short expert launches follow a long projection.
// Compress into a non-overlapping floating-point expansion, then round the sum
// to nearest-even, as in the original math.fsum timing contract.
double
total(std::vector<double>& terms) {
    std::size_t used = 0;
    for (double x : terms) {
        std::size_t next = 0;
        for (std::size_t j = 0; j < used; ++j) {
            double y = terms[j];
            if (std::abs(x) < std::abs(y))
                std::swap(x, y);
            const double sum = x + y;
            const double residual = y - (sum - x);
            if (residual != 0.)
                terms[next++] = residual;
            x = sum;
        }
        if (!std::isfinite(x))
            throw std::invalid_argument("MoE projection duration exceeds float64 range");
        used = next;
        terms[used++] = x;
    }
    double sum = 0.;
    while (used > 0) {
        const double x = sum;
        const double y = terms[--used];
        sum = x + y;
        const double residual = y - (sum - x);
        if (residual == 0.)
            continue;
        if (used && std::signbit(terms[used - 1]) == std::signbit(residual)) {
            const double twice = 2 * residual;
            const double adjusted = sum + twice;
            if (adjusted - sum == twice)
                sum = adjusted;
        }
        break;
    }
    return sum;
}

// Under this schedule model warps and stages affect admission only. All
// admissible launches earn a feasibility count; the earliest represents the
// geometry's stable tie winner without materializing duplicate candidates.
std::optional<MoeChoice>
admit(const MoeSearch& q, const moe::Population& p, MoePlan& plan) {
    const occupancy::Limits& l = q.limits;
    std::optional<MoeChoice> first;
    constexpr std::size_t strategies = 3;
    if (!p.block_m || !p.block_n || !p.block_k)
        throw std::invalid_argument("MoE tile dimensions must be positive");
    for (const Count warps : q.warps) {
        if (warps > static_cast<Count>(l.max_threads / l.warp_size))
            continue;
        const auto threads = static_cast<occupancy::Count>(warps) * l.warp_size;
        occupancy::Count registers = 512;
        if (q.register_reserve < 512
            && p.block_m <= std::numeric_limits<Count>::max() / p.block_n) {
            const Count area = p.block_m * p.block_n;
            const Count per_thread = (area - 1) / static_cast<Count>(threads) + 1;
            registers = std::min<occupancy::Count>(
                512,
                static_cast<occupancy::Count>(std::min<Count>(per_thread, 512)) + q.register_reserve
            );
        }
        if (registers > std::min(q.register_cap, l.max_registers_per_thread)) {
            plan.register_rejections += strategies * q.stages.size();
            continue;
        }
        const double scratch = static_cast<double>(p.block_m) * p.block_k * q.activation_bytes
                               + static_cast<double>(p.block_k) * p.block_n * q.weight_bytes;
        for (const Count stages : q.stages) {
            const double bytes = std::ceil(stages * scratch);
            if (bytes > l.smem_per_cta) {
                plan.shared_rejections += strategies;
                continue;
            }
            const occupancy::Result r = occupancy::evaluate(l, {registers, threads, bytes});
            if (r.infeasible) {
                plan.residency_rejections += strategies;
                continue;
            }
            plan.feasible += strategies;
            if (!first)
                first = MoeChoice{
                    p.block_m,
                    p.block_n,
                    p.block_k,
                    MoeStrategy::Grouped,
                    warps,
                    stages,
                    registers,
                    r.resident_ctas,
                    bytes,
                    r.occupancy_pct,
                    0,
                    0,
                    0,
                    0
                };
        }
    }
    return first;
}
} // namespace

MoePlan
moe::select(const MoeSearch& q, const Work& work, std::size_t top_k) {
    if (!top_k
        || work.expert_order.empty()
        || q.limits.warp_size <= 0
        || q.limits.max_threads <= 0
        || q.register_reserve < 0
        || q.warps.empty()
        || q.stages.empty()
        || std::ranges::find(q.warps, 0) != q.warps.end()
        || std::ranges::find(q.stages, 0) != q.stages.end())
        throw std::invalid_argument("invalid MoE search domain");
    for (const double v :
         {q.machine.bandwidth, q.machine.tensor_rate, q.activation_bytes, q.weight_bytes})
        if (!(std::isfinite(v) && v > 0))
            throw std::invalid_argument("MoE rates and element widths must be positive");
    for (const double v : {q.machine.launch, work.up_weight_bytes, work.down_weight_bytes})
        if (!(std::isfinite(v) && v >= 0))
            throw std::invalid_argument("invalid MoE launch or projection weights");

    MoePlan plan{};
    plan.useful_flops = work.useful_flops;
    plan.weight_bytes = work.expert_order.size() * (work.up_weight_bytes + work.down_weight_bytes);
    plan.compulsory_bytes = plan.weight_bytes + work.activation_bytes + work.activation_bytes;
    plan.floor_seconds = std::max(
        {work.useful_flops / q.machine.tensor_rate,
         plan.compulsory_bytes / q.machine.bandwidth,
         2 * q.machine.launch}
    );
    if (!std::isfinite(plan.floor_seconds))
        throw std::invalid_argument("MoE resource floor exceeds float64 range");

    std::vector<MoeChoice> ranked;
    const std::array<std::size_t, 1> single{0};
    for (const Population& p : work.populations) {
        const std::optional<MoeChoice> allocation = admit(q, p, plan);
        if (!allocation)
            continue;
        const auto batch = [&](const nongemm::Projection& projection) {
            return nongemm::grouped(
                q.machine,
                {&projection, 1},
                single,
                work.expert_order.size() * work.up_weight_bytes,
                work.expert_order.size() * work.down_weight_bytes
            );
        };
        double grouped_time = 0;
        const auto price = [&](MoeStrategy strategy, nongemm::Sequence timing, double waste) {
            MoeChoice c = *allocation;
            c.strategy = strategy;
            c.seconds = total(timing.durations);
            c.efficiency = timing.efficiency;
            c.binding = timing.binding;
            c.waste = waste;
            // Padded and serial assignments issue at least as many wave slots.
            if (strategy == MoeStrategy::Grouped)
                grouped_time = c.seconds;
            else if (c.seconds < grouped_time - std::max(1e-18, 1e-12 * grouped_time))
                throw std::invalid_argument("MoE work violates grouped schedule dominance");
            c.seconds = std::max(grouped_time, c.seconds);
            ranked.push_back(c);
        };
        price(MoeStrategy::Grouped, batch(p.grouped), p.grouped_waste);
        price(MoeStrategy::Padded, batch(p.padded), p.padded_waste);
        price(
            MoeStrategy::Loop,
            nongemm::grouped(
                q.machine,
                p.expert_work,
                work.expert_order,
                work.up_weight_bytes,
                work.down_weight_bytes
            ),
            p.grouped_waste
        );
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const MoeChoice& a, const MoeChoice& b) {
        return std::tie(a.seconds, a.waste, a.strategy) < std::tie(b.seconds, b.waste, b.strategy);
    });
    std::set<std::tuple<MoeStrategy, Count, Count>> seen;
    for (const MoeChoice& c : ranked) {
        auto& winner = plan.best_by_strategy[static_cast<std::size_t>(c.strategy)];
        if (!winner)
            winner = c;
        if (plan.choices.size() < top_k && seen.emplace(c.strategy, c.block_m, c.block_n).second)
            plan.choices.push_back(c);
    }
    return plan;
}

namespace {
struct Natural {
    Count n;

    explicit Natural(Count value)
        : n(value) {}

    bool
    operator<(Natural rhs) const {
        return n < rhs.n;
    }

    Natural
    operator+(Natural rhs) const {
        if (rhs.n > std::numeric_limits<Count>::max() - n)
            throw std::overflow_error("MoE assignments exceed uint64");
        return Natural(n + rhs.n);
    }

    Natural
    operator-(Natural rhs) const {
        return Natural(n - rhs.n);
    }

    Natural
    operator*(Natural rhs) const {
        if (n && rhs.n > std::numeric_limits<Count>::max() / n)
            throw std::overflow_error("MoE projection exceeds uint64");
        return Natural(n * rhs.n);
    }

    Natural
    ceil(Count d) const {
        return Natural(n / d + (n % d != 0));
    }

    double
    real() const {
        return static_cast<double>(n);
    }

    double
    ratio(Natural rhs) const {
        return real() / rhs.real();
    }
};
} // namespace

MoePlan
search_moe(const MoeSearch& q, const MoeProblem& problem, std::size_t top_k) {
    const std::vector<Natural> counts(problem.routed.begin(), problem.routed.end());
    return moe::select(
        q,
        moe::project(q, Natural(problem.hidden), Natural(problem.ffn), problem.gated, counts),
        top_k
    );
}
} // namespace proofline::kernels
