#pragma once

#include "proofline/launch.hpp"
#include "proofline/occupancy.hpp"

#include <span>

namespace proofline::kernels::timing {
// A feature vector is (compute, DRAM, cache, launch) in microseconds.
// Calibration starts at max(compute, DRAM + cache) + launch == predicted.
using launch::Factors;

struct Budget {
    double launch_us, predicted_us;
};

struct Rates {
    double flops, bandwidth, element_bytes;
};

struct Cache {
    double resident_fraction, miss_fraction;
};

struct MatrixTraffic {
    double block_m, block_n, dram_bytes, cache_reuse;
};

struct Attention {
    double batch, query_heads, kv_heads, query_length, kv_length, width;
};

struct AttentionTiming {
    double multiply_us, exponential_us, dram_us;
};

struct Experts {
    double tokens, selected, total, width, expansion;
};

struct Reduction {
    double rows, width, steps, special_flops;
};

[[nodiscard]] Factors normalize(Factors raw, double predicted_us);
[[nodiscard]] Factors
generic(Budget time, double launch_cap, double compute_ratio, double cache_ratio);
[[nodiscard]] Factors matrix(
    Budget time,
    const launch::Problem& problem,
    const launch::Machine& machine,
    MatrixTraffic traffic
);
[[nodiscard]] Factors attention(
    Budget time,
    Rates rates,
    Attention shape,
    AttentionTiming measured,
    Cache cache,
    double capacity_bytes
);
[[nodiscard]] Factors experts(Budget time, Rates rates, Experts shape, double cache_fraction);
[[nodiscard]] Factors reduction(Budget time, Rates rates, Reduction shape, double cache_fraction);

struct Tile {
    double rows, columns, depth;
    occupancy::Count stages, warps, split_k, register_cap;
    bool fp32_accumulation;
};

struct Penalties {
    double register_overhead, spill_allowance, spill_multiplier, wave_floor, recovered_tail,
        cache_hit_limit, cache_bonus;
    std::span<const double> by_depth;
};

struct Estimate {
    Factors features;
    double shared_kib;
    occupancy::Count registers;
    [[nodiscard]] double predicted_us() const;
};

// Price an unseen GEMM configuration before measurements of the new schedule.
[[nodiscard]] Estimate neighbor(
    const launch::Problem& problem,
    const launch::Machine& machine,
    const occupancy::Limits& limits,
    double multiprocessors,
    double launch_us,
    Tile tile,
    const Penalties& penalties
);
} // namespace proofline::kernels::timing
