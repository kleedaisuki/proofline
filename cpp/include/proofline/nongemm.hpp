#pragma once
#include "proofline/occupancy.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace proofline::nongemm {

using Count = std::uint64_t;

struct Capacity {
    occupancy::Count register_elements;
    occupancy::Count shared_elements;
};

// Maximum admitted width for one block shape, in elements.
[[nodiscard]] Capacity capacity(
    const occupancy::Limits& limits,
    occupancy::Count threads,
    occupancy::Count register_limit,
    occupancy::Count reserve,
    occupancy::Count shared_registers,
    double scratch,
    double bytes_per_element
);

struct LowerBound {
    Count tiles;
    Count scalar_ops;
};

// Return no result when fixed-width enumeration is unsuitable; the caller
// can use periodic integer algebra without rounding any of the thresholds.
[[nodiscard]] std::optional<LowerBound> causal_floor(
    Count query,
    Count keys,
    Count rows,
    Count columns,
    Count splits,
    Count groups,
    Count processors
);

struct Machine {
    double tensor_rate;
    double alu_rate;
    double scalar_rate;
    double bandwidth;
    double launch;
    double processors;
};

struct WorkOrder {
    double tensor_work;
    double scalar_work;
    double per_processor_tensor;
    double per_processor_scalar;
    double efficiency;
    double imbalance;
    double exposed_fraction;
};

struct Overlap {
    double seconds;
    double tensor;
    double scalar;
};

[[nodiscard]] Overlap overlap(const Machine& machine, const WorkOrder& order);

// Work at the stage boundary: the frontend multiplies arbitrary-width integers
// before conversion to double, so rounding cannot change discrete wave counts.
struct Projection {
    double up_flops;
    double down_flops;
    double up_slot_flops;
    double down_slot_flops;
    double activation_bytes;
};

struct Sequence {
    std::vector<double> durations;
    double efficiency;
    std::size_t binding;
};

[[nodiscard]] Sequence grouped(
    const Machine& machine,
    std::span<const Projection> projections,
    std::span<const std::size_t> order,
    double up_weight_bytes,
    double down_weight_bytes
);

struct WaveShape {
    double long_waves;
    double long_width;
    double active_waves;
    double tail_width;
    double all_waves;
    [[nodiscard]] double floor(double per_element, double per_block) const;
};

struct Work {
    double bytes;
    double alu;
    double scalar;
    double memory_efficiency;
    double compute_efficiency;
    double alu_per_element;
    double alu_per_block;
    double scalar_per_element;
    double scalar_per_block;
};

struct Duration {
    double seconds;
    std::size_t binding;
};

// The caller maps resource indices to names. Row-to-scalar merges have a
// separate task population and resource names; row-preserving splits share them.
[[nodiscard]] Duration reduction(
    const Machine& machine,
    const WaveShape& geometry,
    const Work& local,
    const std::optional<Work>& merge,
    bool scalar_output
);
} // namespace proofline::nongemm
