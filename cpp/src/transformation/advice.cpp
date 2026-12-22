#include "proofline/transformation/advice.hpp"

#include "proofline/decimal.hpp"
#include "proofline/transformation/waterfall.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::advice {
namespace {

pipeline::Wave
wave(const Shape& shape, double work, const Request& q, const WavePolicy& policy) {
    const auto [m, n, k, batch] = shape;
    const Count rows = m <= policy.small_rows    ? policy.small_rows
                       : m <= policy.middle_rows ? policy.middle_rows
                                                 : policy.large_rows;
    const Count cols = n <= policy.wide_after ? policy.narrow_columns : policy.wide_columns;
    return pipeline::wave_cost(
        std::max<Count>(m, 1),
        std::max<Count>(n, 1),
        std::max<Count>(batch, 1),
        rows,
        cols,
        std::max<Count>(q.sms, 1),
        std::max(0., work) / q.machine.throughput,
        policy.efficiency_floor
    );
}

Siblings
pack(const std::vector<const Projection*>& group, const Request& q, const WavePolicy& policy) {
    const Projection& first = *group.front();
    Siblings result{{}, first.input_bytes * double(group.size() - 1), 0.};
    for (const Projection* node : group)
        result.nodes.push_back(node->id);
    if (!std::all_of(group.begin(), group.end(), [](const Projection* op) {
            return op->shape.has_value();
        }))
        return result;
    Shape packed = *first.shape;
    packed[1] = 0;
    double work = 0., before = 0.;
    for (const Projection* node : group) {
        before += wave(*node->shape, node->work, q, policy).penalty;
        packed[1] += (*node->shape)[1];
        work += node->work;
    }
    result.wave_seconds = std::max(0., before - wave(packed, work, q, policy).penalty);
    return result;
}

double
projections(
    Advice& result,
    const Request& q,
    const Policy& p,
    const kernels::GemmPlanner* planner
) {
    // Visit siblings in first-use order, preserving tie order independently
    // of host tensor identities. Never add a retile gain for a packed sibling.
    std::unordered_map<graph::Id, std::size_t> roots;
    std::vector<std::vector<const Projection*>> groups;
    for (const Projection& projection : q.observed.projections) {
        if (!projection.shared_input)
            continue;
        auto [it, inserted] = roots.try_emplace(*projection.shared_input, groups.size());
        if (inserted)
            groups.emplace_back();
        groups[it->second].push_back(&projection);
    }
    std::unordered_set<graph::Id> packed;
    for (const auto& group : groups) {
        if (group.size() < 2)
            continue;
        Siblings siblings = pack(group, q, p.wave);
        const double seconds = siblings.saved_bytes / q.machine.bandwidth
                               + double(group.size() - 1) * q.machine.step_seconds
                               + siblings.wave_seconds;
        result.ranked.push_back({Change::Siblings, result.siblings.size(), seconds * 1e6});
        packed.insert(siblings.nodes.begin(), siblings.nodes.end());
        result.siblings.push_back(std::move(siblings));
    }

    // Repeated layers often share the same dimensions. Search once per
    // distinct shape and account for every actual call separately.
    std::map<Shape, std::pair<double, std::optional<schedule::Candidate>>> solutions;
    double total = 0.;
    for (const Projection& op : q.observed.projections) {
        if (!op.shape || packed.contains(op.id))
            continue;
        const pipeline::Wave cost = wave(*op.shape, op.work, q, p.wave);
        const double penalty = cost.penalty * 1e6;
        if (cost.utilization >= p.wave.skinny_below || penalty <= p.wave.min_penalty_us)
            continue;
        auto [entry, fresh] = solutions.try_emplace(*op.shape);
        auto& [gain, best] = entry->second;
        if (fresh && planner) {
            const auto [m, n, k, batch] = *op.shape;
            const kernels::GemmPlan plan = planner->search({m, n, k, batch, p.max_registers, 2});
            if (!plan.ranking.candidates.empty()) {
                best = plan.ranking.candidates.front();
                // This policy is expressed at the GEMM report's microsecond resolution.
                gain = decimal::round_scaled(
                    std::max(0., plan.reference.duration_us - best->latency_us),
                    1000.
                );
            }
        }
        const double saved = gain <= p.wave.min_schedule_gain_us
                                 ? std::clamp(penalty * p.wave.fallback_recovery, 0., penalty)
                                 : gain;
        total += saved;
        result.starved.push_back({op.id, *op.shape, cost, saved, best});
    }
    return total;
}

} // namespace

Advice
recommend(const Request& q, const Policy& p, const kernels::GemmPlanner* planner) {
    if (!q.checked.complete())
        throw std::invalid_argument(
            "graph advice requires a complete trace: " + *q.checked.trace_error
        );
    if (!(q.machine.throughput > 0 && q.machine.bandwidth > 0))
        throw std::invalid_argument("graph advice requires positive throughput and bandwidth");
    const auto& obs = q.observed;
    const auto& changes = q.changes;
    const auto& e = q.checked.estimate;
    const double bw = q.machine.bandwidth, tau = q.machine.step_seconds,
                 dispatch = q.machine.dispatch_seconds;
    Advice result;
    result.changes = changes;
    result.current_us = (q.eager ? e.eager : e.forward) * 1e6;
    const double canonical_us = q.canonical.stages * 1e6;
    result.headroom_us = std::max(0., result.current_us - canonical_us);
    result.speedup = result.current_us / std::max(canonical_us, 1.e-9);

    result.spill_bytes = std::max(0., (e.unfused_bytes / 1e6 - e.fused_bytes / 1e6) * 1e6);
    if (obs.kernels > q.checked.stage_count) {
        const double removed = double(obs.kernels - q.checked.stage_count);
        const double launch =
            q.eager
                ? removed * dispatch + double(q.checked.stage_count) * std::max(0., dispatch - tau)
                : removed * tau;
        const double saved = (result.spill_bytes / bw + launch) * 1e6;
        if (saved > p.min_gain_us)
            result.ranked.push_back({Change::Epilogue, 0, saved});
    }
    const double retile = projections(result, q, p, planner);
    if (changes.attention_groups)
        result.ranked.push_back(
            {Change::Attention,
             0,
             (changes.attention_mb * 1e6 / bw + 3. * double(changes.attention_groups) * tau) * 1e6}
        );
    if (changes.algebraic_ops || changes.algebraic_gflops > 1e-6)
        result.ranked.push_back(
            {Change::Algebraic,
             0,
             std::max(
                 changes.algebraic_gflops * 1e9 / q.machine.throughput,
                 double(changes.algebraic_ops) * tau
             ) * 1e6}
        );
    if (!result.starved.empty())
        result.ranked.push_back({Change::Retile, 0, retile});
    if (changes.copy_us > p.min_gain_us || changes.layout_issues)
        result.ranked.push_back(
            {Change::Layout,
             0,
             changes.layout_events ? std::max(p.layout_floor_us, changes.copy_us) : 0.}
        );
    const double cache_saved = e.forward * 1e6 - e.cached_forward * 1e6;
    if (obs.reuse_steps >= p.reuse_steps && e.resident && cache_saved > p.min_gain_us)
        result.ranked.push_back({Change::Reuse, 0, cache_saved});
    if (!obs.panels.empty()) {
        double steps = 0.;
        for (const Panel& op : obs.panels) {
            if (op.rank && *op.rank <= p.small_rank)
                ++result.small_panels;
            if (op.serial_steps > 1)
                steps += double(op.serial_steps - 1);
        }
        const double saved =
            steps * p.panel_factor * tau * 1e6 + double(obs.sync_calls) * dispatch * 1e6;
        result.ranked.push_back({Change::Panel, 0, std::max(p.panel_floor_us, saved)});
    }
    double traffic = 0.;
    for (const Scatter& scatter : obs.scatters) {
        if (scatter.fan_in >= p.scatter_fan_in) {
            result.max_fan_in = std::max(result.max_fan_in, scatter.fan_in);
            traffic += scatter.bytes;
            ++result.scatters;
        }
    }
    if (result.scatters)
        result.ranked.push_back(
            {Change::Scatter,
             0,
             std::max(p.scatter_floor_us, p.scatter_extra_transfers * traffic / bw * 1e6)}
        );
    for (std::size_t i = 0; i < q.gradient_savings_us.size(); ++i)
        result.ranked.push_back({Change::Gradient, i, q.gradient_savings_us[i]});

    std::vector<double> savings;
    savings.reserve(result.ranked.size());
    for (const Recommendation& rec : result.ranked)
        savings.push_back(rec.saved_us);
    const Waterfall ranking =
        waterfall(savings, result.headroom_us, q.joint_headroom_us, q.gradient_savings_us.size());
    result.denominator_us = ranking.denominator;
    std::vector<Recommendation> sorted;
    sorted.reserve(ranking.order.size());
    for (const std::size_t i : ranking.order) {
        Recommendation row = result.ranked[i];
        row.share_percent = ranking.shares[i];
        sorted.push_back(row);
    }
    result.ranked = std::move(sorted);
    return result;
}

} // namespace proofline::transformation::advice
