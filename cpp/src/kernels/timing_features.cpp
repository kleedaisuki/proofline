#include "proofline/kernels/timing_features.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::kernels::timing {
namespace {
double
micros(double volume, double per_second) {
    if (!(per_second > 0))
        throw std::invalid_argument("Timing requires a positive resource rate");
    return volume / per_second * 1e6;
}

Factors
with_cache(Budget time, double compute, double dram, double fraction) {
    return normalize({compute, dram, dram * fraction, time.launch_us}, time.predicted_us);
}
} // namespace

Factors
normalize(Factors raw, double predicted_us) {
    const double launch_us = std::clamp(raw[3], 0., std::max(0., predicted_us));
    const double target = std::max(0., predicted_us - launch_us);
    for (double& value : raw)
        value = std::max(0., value);
    const double core = std::max(raw[0], raw[1] + raw[2]);
    if (core <= 1e-12)
        return {0., target, 0., launch_us};
    const double scale = target / core;
    return {raw[0] * scale, raw[1] * scale, raw[2] * scale, launch_us};
}

Factors
generic(Budget time, double launch_cap, double compute_ratio, double cache_ratio) {
    const double launch_us = std::min(time.launch_us, time.predicted_us * launch_cap);
    const double core = std::max(0., time.predicted_us - launch_us);
    const double dram = core / (1. + cache_ratio);
    return normalize({core * compute_ratio, dram, core - dram, launch_us}, time.predicted_us);
}

Factors
matrix(
    Budget time,
    const launch::Problem& p,
    const launch::Machine& machine,
    MatrixTraffic traffic
) {
    if (!(traffic.block_m > 0 && traffic.block_n > 0))
        throw std::invalid_argument("Matrix traffic requires positive block extents");
    const double compute = micros(2 * p.products * p.batch * p.m * p.n * p.k, machine.flops);
    const double scale = p.products * p.batch * p.element_bytes;
    const double dram =
        traffic.dram_bytes > 0 ? traffic.dram_bytes : scale * (p.m * p.k + p.k * p.n + p.m * p.n);
    const double tiles_m = std::max(1., std::ceil(p.m / traffic.block_m));
    const double tiles_n = std::max(1., std::ceil(p.n / traffic.block_n));
    const double loads = scale * (tiles_n * p.m * p.k + tiles_m * p.k * p.n);
    const double cache =
        traffic.cache_reuse > 0 ? loads * traffic.cache_reuse : std::max(0., loads - dram);
    return normalize(
        {compute,
         micros(dram, machine.bandwidth),
         micros(cache, machine.cache_bandwidth),
         time.launch_us},
        time.predicted_us
    );
}

Factors
attention(
    Budget time,
    Rates rates,
    Attention shape,
    AttentionTiming estimate,
    Cache cache,
    double capacity_bytes
) {
    if (estimate.multiply_us <= 0 && estimate.dram_us <= 0) {
        const double queries = shape.query_heads * shape.query_length;
        const double key_values = shape.kv_heads * shape.kv_length;
        estimate.multiply_us =
            micros(4 * shape.batch * queries * shape.kv_length * shape.width, rates.flops);
        estimate.dram_us = micros(
            2 * shape.batch * (queries + key_values) * shape.width * rates.element_bytes,
            rates.bandwidth
        );
    }
    const double kv = 2 * shape.kv_length * shape.width * rates.element_bytes;
    return with_cache(
        time,
        estimate.multiply_us + estimate.exponential_us,
        estimate.dram_us,
        capacity_bytes > 0 && kv <= capacity_bytes ? cache.resident_fraction : cache.miss_fraction
    );
}

Factors
experts(Budget time, Rates rates, Experts shape, double cache_fraction) {
    if (shape.total < 1)
        throw std::invalid_argument("Expert traffic requires a nonempty expert population");
    const double touched = 1 - std::pow(1 - shape.selected / shape.total, shape.tokens);
    const double active = std::clamp(std::nearbyint(shape.total * touched), 1., shape.total);
    const double routed = shape.tokens * shape.selected;
    const double weights = shape.width * shape.expansion;
    const double work = 6 * routed * weights;
    const double elements = 3 * active * weights + routed * 2 * (shape.width + shape.expansion);
    return with_cache(
        time,
        micros(work, rates.flops),
        micros(elements * rates.element_bytes, rates.bandwidth),
        cache_fraction
    );
}

Factors
reduction(Budget time, Rates rates, Reduction shape, double cache_fraction) {
    const double elements = shape.rows * shape.width * shape.steps;
    const double compute =
        micros(5 * elements, rates.flops) + micros(elements, shape.special_flops);
    return with_cache(
        time,
        compute,
        micros(2 * elements * rates.element_bytes, rates.bandwidth),
        cache_fraction
    );
}

double
Estimate::predicted_us() const {
    return std::max(features[0], features[1] + features[2]) + features[3];
}

Estimate
neighbor(
    const launch::Problem& p,
    const launch::Machine& machine,
    const occupancy::Limits& limits,
    double multiprocessors,
    double launch_us,
    Tile tile,
    const Penalties& penalties
) {
    if (tile.stages <= 0 || tile.warps <= 0 || limits.warp_size <= 0 || limits.max_threads <= 0)
        throw std::invalid_argument(
            "A candidate requires positive pipeline depth and launch capacity"
        );
    // The historical model rounds staged memory to hundredths of KiB before
    // charging allocation granularity; preserve this for replayed sessions.
    const double bytes = (tile.rows + tile.columns) * tile.depth * p.element_bytes * tile.stages;
    const double shared_kib = std::nearbyint(bytes * (100. / 1024.)) / 100.;
    const double lanes = static_cast<double>(tile.warps) * limits.warp_size;
    const double accumulators = tile.rows * tile.columns / lanes;
    const double raw = std::max(
        32.,
        std::ceil(accumulators * (tile.fp32_accumulation ? 1. : .5) + penalties.register_overhead)
    );
    using Count = occupancy::Count;
    const Count registers = std::min(
        limits.max_registers_per_thread,
        std::max<Count>(32, raw >= tile.register_cap ? tile.register_cap : static_cast<Count>(raw))
    );
    Count resident = 1;
    if (limits.supported) {
        const Count threads = tile.warps > limits.max_threads / limits.warp_size
                                  ? limits.max_threads
                                  : tile.warps * limits.warp_size;
        resident = std::max<Count>(
            1,
            occupancy::evaluate(limits, {registers, threads, shared_kib * 1024.}).resident_ctas
        );
    }
    const double parallelism = std::max(1., multiprocessors * resident);
    const double spill =
        raw > tile.register_cap + penalties.spill_allowance ? penalties.spill_multiplier : 1.;
    const auto index = static_cast<std::size_t>(tile.stages - 1);
    const double pipeline = index < penalties.by_depth.size() ? 1. + penalties.by_depth[index] : 1.;
    const Factors features = launch::neighbor(
        p,
        machine,
        {tile.rows, tile.columns, static_cast<double>(tile.split_k), parallelism, launch_us},
        {penalties.wave_floor,
         penalties.recovered_tail,
         spill,
         penalties.cache_hit_limit,
         penalties.cache_bonus,
         pipeline}
    );
    return {features, shared_kib, registers};
}
} // namespace proofline::kernels::timing
