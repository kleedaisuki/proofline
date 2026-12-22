#include "proofline/hardware.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace proofline::hardware {

Channels
RatePlan::evaluate(const Channels& channels, double base) const {
    Channels resolved;
    resolved.reserve(options.size());
    for (const auto& [format, rules] : options) {
        double value = base;
        for (const RateRule& rule : rules) {
            const auto source = channels.find(rule.source);
            if (source == channels.end()) {
                continue;
            }
            if (!rule.required_feature.empty()) {
                const auto flag = channels.find(rule.required_feature);
                if (flag == channels.end() || flag->second == 0) {
                    continue;
                }
            }
            value = source->second * rule.scale;
            if (!rule.multiplier.empty()) {
                value *= channels.at(rule.multiplier);
            }
            if (rule.floor_at_base) {
                value = std::max(value, base);
            }
            break;
        }
        resolved.emplace(format, value);
    }
    return resolved;
}

std::string_view
binding(const roofline::Bound& bound) noexcept {
    if (bound.seconds == bound.compute) {
        return "compute";
    }
    return bound.seconds == bound.memory ? "memory" : "serial";
}

roofline::Bound
evaluate(Demand d, double bandwidth, double step_seconds) {
    if (!(d.throughput > 0) || !(bandwidth > 0)) {
        throw std::invalid_argument("throughput and bandwidth must be positive");
    }
    return roofline::evaluate(d.work, d.traffic, d.steps, d.throughput, bandwidth, step_seconds);
}

std::vector<Candidate>
rank(std::span<const Demand> demands, double bandwidth, double step_seconds) {
    std::vector<Candidate> ranked;
    ranked.reserve(demands.size());
    for (const Demand& demand : demands) {
        const auto bound = evaluate(demand, bandwidth, step_seconds);
        if (!std::isfinite(bound.seconds)) {
            throw std::invalid_argument("ranking requires finite candidate durations");
        }
        ranked.push_back({ranked.size(), bound, 1.0});
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const Candidate& a, const Candidate& b) {
        return a.bound.seconds < b.bound.seconds;
    });
    for (Candidate& candidate : ranked) {
        const double best = ranked.front().bound.seconds;
        if (best != 0) {
            candidate.relative = candidate.bound.seconds / best;
        } else if (candidate.bound.seconds > 0) {
            candidate.relative = std::numeric_limits<double>::infinity();
        }
    }
    return ranked;
}

DispatchCost
fit_dispatch(std::span<const double> counts, std::span<const double> residuals, double prior) {
    if (counts.size() != residuals.size()) {
        throw std::invalid_argument("expected one timing residual per dispatch count");
    }
    if (counts.empty()) {
        return {prior, 0.0};
    }
    const double n = static_cast<double>(counts.size());
    const double sx = std::accumulate(counts.begin(), counts.end(), 0.0);
    const double sy = std::accumulate(residuals.begin(), residuals.end(), 0.0);
    // Center before accumulating: a busy graph may vary by as little as one dispatch.
    double xx = 0.0;
    double xy = 0.0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const double dx = counts[i] - sx / n;
        xx += dx * dx;
        xy += dx * (residuals[i] - sy / n);
    }
    const double fallback = std::max(prior, sy / std::max(sx, 1.0));
    if (counts.size() == 1) {
        return {sx == 0 ? prior : fallback, 0.0};
    }
    const double slope = xx > 0 ? xy / xx : fallback;
    return slope > 0 ? DispatchCost{slope, (sy - slope * sx) / n} : DispatchCost{fallback, 0.0};
}

} // namespace proofline::hardware
