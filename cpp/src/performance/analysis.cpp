#include "proofline/performance/analysis.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace proofline::performance {
namespace {

double
per_second(double seconds) {
    return seconds ? 1. / seconds : std::numeric_limits<double>::infinity();
}

std::string_view
binding(const graph::Estimate& e, double sram_ratio) {
    if (!(sram_ratio >= 0. && std::isfinite(sram_ratio))) {
        throw std::invalid_argument("invalid SRAM binding ratio");
    }
    const double limit = std::max({e.compute_seconds, e.memory_seconds, e.serial_seconds});
    if (e.tiled_seconds > e.memory_seconds * sram_ratio && e.tiled_seconds > limit)
        return "sram_io";
    if (limit == e.compute_seconds)
        return "compute";
    return limit == e.memory_seconds ? "memory" : "serial";
}

double
latency(const stages::Estimate& e, RankingMetric metric) {
    switch (metric) {
    case RankingMetric::Forward:
        return e.forward;
    case RankingMetric::Train:
        return e.train;
    case RankingMetric::Eager:
        return e.eager;
    case RankingMetric::Absolute:
        return e.floor;
    }
    throw std::invalid_argument("unknown latency metric");
}

} // namespace

graph::Machine
dag_target(const resources::ResourceProfile& profile, std::string_view format) {
    return {
        profile.peak_flops(format),
        profile.bandwidth(),
        profile.graph_seconds(),
        profile.eager_seconds()
    };
}

stages::Machine
stage_target(const resources::ResourceProfile& profile, std::string_view format) {
    const graph::Machine machine = dag_target(profile, format);
    return {
        machine.throughput,
        machine.bandwidth,
        machine.step_seconds,
        machine.dispatch_seconds,
        profile.cache_capacity(),
        profile.cache_bandwidth()
    };
}

Analysis
analyze(
    const graph::Plan& plan,
    const graph::Machine& machine,
    graph::Phase phase,
    double sram_ratio
) {
    const graph::Estimate e = plan.evaluate(machine, phase);
    return {
        e,
        binding(e, sram_ratio),
        e.forward_work ? e.backward_work / e.forward_work : 0.,
        per_second(e.floor),
        per_second(e.stages)
    };
}

std::vector<Analysis>
sweep(
    const graph::Plan& plan,
    std::span<const graph::Machine> machines,
    graph::Phase phase,
    double sram_ratio
) {
    std::vector<Analysis> rows;
    rows.reserve(machines.size());
    for (const graph::Machine& machine : machines)
        rows.push_back(analyze(plan, machine, phase, sram_ratio));
    return rows;
}

TraceCheck
check(
    const stages::Trace& trace,
    const stages::Machine& machine,
    const stages::Policy& policy,
    std::optional<std::string> trace_error
) {
    stages::Estimate e = stages::evaluate(trace, machine, policy);
    const double gain = e.eager / std::max(e.forward, 1e-18);
    const std::size_t count = trace.kernels ? std::max<std::size_t>(1, trace.costs.size()) : 0;
    return {std::move(e), std::move(trace_error), count, gain};
}

std::vector<TraceCheck>
check_targets(
    const stages::Trace& trace,
    std::span<const stages::Machine> machines,
    const stages::Policy& policy,
    const std::optional<std::string>& trace_error
) {
    std::vector<TraceCheck> rows;
    rows.reserve(machines.size());
    for (const stages::Machine& machine : machines)
        rows.push_back(check(trace, machine, policy, trace_error));
    return rows;
}

std::vector<RankedCheck>
check_models(
    std::span<const CheckInput> inputs,
    const stages::Policy& policy,
    RankingMetric metric
) {
    std::vector<RankedCheck> rows;
    rows.reserve(inputs.size());
    for (const CheckInput& input : inputs) {
        TraceCheck result = check(input.trace, input.machine, policy, input.trace_error);
        const double seconds = latency(result.estimate, metric);
        rows.push_back({rows.size(), std::move(result), seconds, {}});
    }
    std::stable_sort(rows.begin(), rows.end(), [](const RankedCheck& a, const RankedCheck& b) {
        if (a.result.complete() != b.result.complete())
            return a.result.complete();
        return a.seconds < b.seconds;
    });
    if (!rows.empty() && rows.front().result.complete()) {
        // Historical reports use a 1e-12 microsecond denominator for empty models.
        const double best = std::max(rows.front().seconds * 1e6, 1e-12);
        for (RankedCheck& row : rows) {
            if (!row.result.complete())
                break;
            row.relative_to_best = (row.seconds * 1e6) / best;
        }
    }
    return rows;
}

} // namespace proofline::performance
