#include "proofline/stages.hpp"

#include "proofline/roofline.hpp"
#include "proofline/storage.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace proofline::stages {
namespace {

void
validate(const Machine& m, const Policy& p) {
    if (!(m.throughput > 0
          && std::isfinite(m.throughput)
          && m.bandwidth > 0
          && std::isfinite(m.bandwidth))) {
        throw std::invalid_argument("throughput and bandwidth must be positive finite rates");
    }
    if (!(m.step_seconds >= 0
          && std::isfinite(m.step_seconds)
          && m.dispatch_seconds >= 0
          && std::isfinite(m.dispatch_seconds))) {
        throw std::invalid_argument("step and dispatch times must be finite and nonnegative");
    }
    if (!(p.recurrent_l2_fraction >= 0
          && p.recurrent_l2_fraction <= 1
          && p.backward_work_ratio > 0
          && std::isfinite(p.backward_work_ratio)
          && p.backward_traffic_ratio > 0
          && std::isfinite(p.backward_traffic_ratio))) {
        throw std::invalid_argument("invalid stage cache fraction or backward ratio");
    }
}

void
scale_traffic(const Trace& t, Estimate& result) {
    // When the tracer fused multiple operators, allocate first reads by the cold part
    // of each stage's traffic instead of indexing per-operator counters by stage.
    const std::size_t n = t.costs.size();
    const auto hit = [&t](std::size_t i) -> double {
        return t.cache_hits.empty() ? 0.0 : t.cache_hits[i];
    };
    const auto cold = [&](std::size_t i, bool by_op) -> double {
        return std::max(0.0, (by_op ? t.parameter_reads[i] : t.costs[i].second) - hit(i));
    };
    const auto total_cold = [&](bool by_op) -> double {
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            sum += cold(i, by_op);
        }
        return sum;
    };
    const double per_op = t.parameter_reads.size() == n ? total_cold(true) : 0;
    const double first = per_op > 0 ? per_op : total_cold(false);
    const double share = t.parameter_bytes / std::max(1.0, first);
    const StorageScale scale{t.weight_scale, t.activation_scale};
    result.scaled_costs.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto [work, traffic] = t.costs[i];
        result.scaled_costs.emplace_back(
            work,
            scale.bytes(traffic, hit(i) + cold(i, per_op > 0) * share)
        );
    }
    result.unfused_bytes = scale.bytes(
        t.unfused_bytes,
        std::accumulate(t.parameter_reads.begin(), t.parameter_reads.end(), 0.0)
    );
    result.minimum_io = scale.bytes(t.minimum_io, t.parameter_bytes);
}

// Phase and trace frontends share the same cost model. Empty metadata arrays
// designate uniform stages; HBM and L2 ports operate concurrently (Theorem 3.4),
// so the sound multi-tier memory lower bound is max(Q_HBM / B_HBM, Q_L2 / B_L2).
void
accumulate(
    const Costs& costs,
    const Machine& m,
    const Policy& p,
    Estimate& result,
    const Trace* trace
) {
    const auto bound = [&m](double work, double bytes, double steps, double bw) -> roofline::Bound {
        return roofline::evaluate(work, bytes, steps, m.throughput, bw, m.step_seconds);
    };
    const bool cached = result.resident && m.cache_bandwidth > m.bandwidth;
    double steps = 0;
    double backward = 0;
    for (std::size_t i = 0; i < costs.size(); ++i) {
        const auto [work, bytes] = costs[i];
        const double depth = trace && !trace->serial_steps.empty() ? trace->serial_steps[i] : 1;
        const double ratio = trace && !trace->backward_ratios.empty() ? trace->backward_ratios[i]
                                                                      : p.backward_work_ratio;
        const roofline::Bound fwd = bound(work, bytes, depth, m.bandwidth);
        const roofline::Bound bwd =
            bound(work * ratio, bytes * p.backward_traffic_ratio, depth, m.bandwidth);
        result.work += work;
        result.fused_bytes += bytes;
        steps += depth;
        result.forward += fwd.seconds;
        backward += bwd.seconds;
        if (cached) {
            const double hot =
                trace ? std::clamp(trace->cache_hits[i] * trace->weight_scale, 0.0, bytes) : bytes;
            const double hbm_miss = std::max(0.0, bytes - hot);
            // Fix CE-8: simultaneous multi-tier bound instead of serial t_HBM + t_L2 sum.
            const double transfer = std::max(hbm_miss / m.bandwidth, bytes / m.cache_bandwidth);
            result.cached_forward += std::max({fwd.compute, transfer, fwd.serial});
        }
    }
    result.train = result.forward + backward;
    result.intensity = result.work / std::max(1.0, result.fused_bytes);
    const roofline::Bound total = bound(result.work, result.fused_bytes, steps, m.bandwidth);
    result.compute = total.compute;
    result.memory = total.memory;
    result.serial = total.serial;
    result.binding = total.compute == total.seconds  ? "compute"
                     : total.memory == total.seconds ? "memory"
                                                     : "serial";
    const double launches =
        trace ? static_cast<double>(trace->kernels) : static_cast<double>(costs.size());
    if (!trace) {
        result.unfused_bytes = result.fused_bytes;
    }
    const double min_steps = costs.empty() ? 0 : 1;
    result.unfused = bound(result.work, result.unfused_bytes, launches, m.bandwidth).seconds;
    result.eager = result.forward + launches * m.dispatch_seconds;
    result.floor = bound(result.work, result.minimum_io, min_steps, m.bandwidth).seconds;
    if (!cached) {
        result.cached_forward = result.forward;
    }
    // Repeated reads were already excluded from cold compulsory I/O.
    // For phase warm-cache estimates, apply Theorem 3.3 Pigeonhole residency
    // (allowing in-place input->output reuse up to 2 * L2 capacity) simultaneously
    // with the L2 port bandwidth floor.
    result.cached_floor = result.floor;
    if (!trace && m.cache_capacity > 0.0 && m.cache_bandwidth > m.bandwidth) {
        const double warm_hbm = std::max(0.0, result.minimum_io - 2.0 * m.cache_capacity);
        const double warm_mem =
            std::max(warm_hbm / m.bandwidth, result.minimum_io / m.cache_bandwidth);
        const roofline::Bound base = bound(result.work, 0.0, min_steps, m.bandwidth);
        result.cached_floor = std::max({base.compute, warm_mem, base.serial});
    }
}
} // namespace

Estimate
evaluate(const Trace& t, const Machine& machine, const Policy& policy) {
    validate(machine, policy);
    for (const std::size_t size :
         {t.serial_steps.size(), t.backward_ratios.size(), t.cache_hits.size()}) {
        if (size != 0 && size != t.costs.size()) {
            throw std::invalid_argument("per-stage metadata length must match costs");
        }
    }
    Estimate result{};
    result.unfused_bytes = t.unfused_bytes;
    result.minimum_io = t.minimum_io;
    if (t.activation_scale != 1 || t.weight_scale != 1) {
        scale_traffic(t, result);
    }
    result.repeated_bytes =
        std::accumulate(t.cache_hits.begin(), t.cache_hits.end(), 0.0) * t.weight_scale;
    result.working_set =
        t.parameter_bytes * t.weight_scale + t.peak_activation_bytes * t.activation_scale;
    result.resident =
        result.repeated_bytes > 0
        && t.max_reuse > 1
        && machine.cache_capacity > 0
        && result.working_set <= policy.recurrent_l2_fraction * machine.cache_capacity;
    accumulate(
        result.scaled_costs.empty() ? t.costs : result.scaled_costs,
        machine,
        policy,
        result,
        &t
    );
    return result;
}

Estimate
evaluate_phase(
    const Costs& costs,
    const Machine& machine,
    const Policy& policy,
    double minimum_io,
    double parameters,
    double input_output
) {
    validate(machine, policy);
    Estimate result{};
    double peak_activation = input_output;
    for (const auto& cost : costs) {
        peak_activation = std::max(peak_activation, cost.second);
    }
    result.working_set = parameters + peak_activation;
    result.resident = machine.cache_capacity > 0 && result.working_set <= machine.cache_capacity;
    result.minimum_io = minimum_io > 0 ? minimum_io : input_output + parameters;
    accumulate(costs, machine, policy, result, nullptr);
    return result;
}
} // namespace proofline::stages
