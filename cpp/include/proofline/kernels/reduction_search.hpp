#pragma once

#include "proofline/nongemm.hpp"
#include <array>
#include <map>
#include <optional>
#include <string_view>

namespace proofline::kernels {

enum class RowPattern { normalized, paired_residual, exponential, scalar_loss };

struct RowOperation {
    RowPattern pattern;
    double alu_per_element;
    double parameter_vectors;
    double saved_vectors;
};

struct ReductionPolicy {
    std::vector<occupancy::Count> threads;
    nongemm::Count split_min_width;
    std::vector<nongemm::Count> splits;
    occupancy::Count register_reserve, shared_reserve, online_reserve, looped_reserve,
        split_reserve;
    nongemm::Count fast_vector_bytes;
    double narrow_bandwidth_fraction, bandwidth_floor_fraction, cache_fraction,
        cache_traffic_fraction;
};

struct ReductionRequest {
    double element_bytes;
    nongemm::Machine machine;
    occupancy::Limits limits;
    double l2_bytes;
    occupancy::Count register_limit;
    std::size_t top_k;
    RowOperation operation;
    ReductionPolicy policy;
};

// A host with arbitrary-precision shapes may project indivisible tasks before
// converting work to doubles. Missing chunk means it exceeds uint64; the host
// keeps its exact extent for rendering and it cannot reside on-chip.
struct ReductionShard {
    nongemm::Count split;
    std::optional<nongemm::Count> chunk;
    nongemm::Count vector;
    nongemm::WaveShape geometry;
    double parallel;
};

struct ReductionGrid {
    double rows, width, elements;
    nongemm::Count vector;
    std::vector<ReductionShard> shards;
};

enum class RowStrategy { registers, shared, streaming, split };

struct ReductionSchedule {
    RowStrategy strategy;
    occupancy::Count threads;
    nongemm::Count split;
    std::optional<nongemm::Count> chunk;
    nongemm::Count vector_elements;
    double shared_bytes;
    occupancy::Count registers;
    occupancy::Result occupancy;
    bool reread, cache_hit;
    nongemm::Duration cost;
};

struct ReductionPlan {
    nongemm::Capacity capacity{};
    nongemm::Count vector_elements{};
    double traffic, avoided_bytes, alu, first_scalar, second_scalar, floor_seconds;
    std::size_t attempted{}, feasible{};
    std::map<std::string_view, std::size_t> rejections;
    // One representative per (strategy, threads, split), ordered by full precision cost.
    std::vector<ReductionSchedule> ranked;
    // Winners in RowStrategy order, independent of display limit.
    std::array<std::optional<ReductionSchedule>, 4> winners;
};

[[nodiscard]] ReductionPlan
schedule_reduction(const ReductionRequest& request, nongemm::Count rows, nongemm::Count width);
[[nodiscard]] ReductionPlan
schedule_reduction(const ReductionRequest& request, const ReductionGrid& grid);

} // namespace proofline::kernels
