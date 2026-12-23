#pragma once

#include <proofline/occupancy.hpp>

#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace proofline::schedule {

using Count = std::int64_t;

// Units: bytes, seconds, operations per second. Architecture and data type
// selection belong to the caller, so any measured machine can use this engine.
struct Machine {
    occupancy::Limits limits;
    Count sms;
    double bandwidth;
    double dram_latency;
    double alu_rate;
    double launch;
};

struct Locality {
    std::vector<Count> groups;
    Count waves;
    Count fallback_group;
    double capacity_fraction;
    double reuse_cap;
    double group_bonus;
};

struct Reuse {
    Count group;
    double ratio;
};

[[nodiscard]] Reuse grouped_reuse(
    Count tiles_m,
    Count tiles_n,
    double row_bytes,
    double col_bytes,
    Count sms,
    double l2_bytes,
    const Locality& locality
);

struct Partitions {
    Count partials;
    double balance;
    Count max_partials;
};

[[nodiscard]] Partitions partition(Count tiles, Count iterations, Count workers);

enum class Kind { data, split, stream, specialized };
enum class Metric { latency, workspace, occupancy, wave };
enum class Binding { compute, dram, l2, reduce, launch };

// Explicit axes of the finite domain. Efficiencies are coefficients supplied
// by the caller, not an architecture table in the kernel.
struct Block {
    Count m;
    Count n;
    double issue_efficiency;
    bool specialize;
};

struct InnerTile {
    Count k;
    Count padding;
    double loop_efficiency;
};

struct Strategy {
    Kind kind;
    Count split;
    Count warps;
    Count stages;
    double pipeline_efficiency;
    double single_iteration_efficiency;
};

struct RegisterCosts {
    Count fragment_k;
    Count base;
    Count specialized;
    Count producer_warps;
    Count tmem;
    Count specialized_tmem;
};

struct Domain {
    std::vector<Block> blocks;
    std::vector<InnerTile> inner;
    std::vector<Strategy> strategies;
    std::vector<Metric> ranking;
    Locality locality;
    RegisterCosts registers;
    Count max_registers;
    Count max_split_waves;
    Count barrier_bytes;
    double bandwidth_floor;
    double workspace_fraction;
    std::size_t reject_limit;
    bool exhaustive;
};

struct Gemm {
    Count m;
    Count n;
    Count k;
    Count batch;
    double element_bytes;
    double mma_rate;
    double l2_rate;
    double l2_bytes;
    double tmem_per_sm;
    bool has_tmem;
};

struct Reference {
    Count ctas;
    double wave;
    double m_utilization;
    double n_utilization;
    double duration_us;
    double epilogue_bytes;
    double epilogue_us;
};

// Evaluate the caller's reference tile and the opportunity from eliminating
// one pointwise read/write plus its launch, independently of candidate ranking.
[[nodiscard]] Reference
reference(const Gemm& problem, const Machine& machine, Count block_m, Count block_n);

struct Tile {
    Count m;
    Count n;
    Count k;
    Strategy strategy;
};

struct Rejection {
    Tile tile;
    Count registers;
    double smem_bytes;
    std::string_view bucket;
};

struct Candidate {
    Tile tile;
    Count group;
    Count ctas;
    Count waves;
    Count registers;
    Count resident_ctas;
    Count next_cliff;
    double smem_bytes;
    double tmem_bytes;
    double occupancy;
    std::string_view limiter;
    double wave_efficiency;
    double hiding_ratio;
    bool meets_inflight;
    double reuse;
    double workspace;
    double dram_bytes;
    double reduction_us;
    double latency_us;
    Binding binding;
};

struct Search {
    std::vector<Candidate> candidates;
    std::vector<Rejection> rejected;
    std::map<std::string_view, std::size_t> histogram;
    std::size_t attempted{};
    std::size_t feasible{};
    std::size_t selected{};
};

// top_k == 0 retains all feasible rows in enumeration order for exact solvers.
// Otherwise, keep the fastest distinct tiles and the best alternative per mode.
[[nodiscard]] Search
search(const Gemm& problem, const Machine& machine, const Domain& domain, std::size_t top_k);

struct Extent {
    Count h;
    Count w;
    Count required_h;
    Count required_w;
    Count registers;
    double halo;
    double work;
};

struct Spatial {
    Count h;
    Count w;
    Count channels;
    Count batch;
    Count buffers;
    double element_bytes;
    Count max_registers;
    double bandwidth_floor;
    double occupancy_floor;
    double saturation_pct;
    std::size_t reject_limit;
};

struct SpatialTile {
    std::size_t extent;
    Count channels;
    Count warps;
    double smem_bytes;
};

struct SpatialPoint {
    SpatialTile tile;
    Count registers;
    Count resident;
    Count ctas;
    double occupancy;
    double wave_efficiency;
    double hiding_ratio;
    double latency_us;
};

struct Frontier {
    std::vector<SpatialPoint> points;
    std::vector<SpatialTile> rejected;
};

[[nodiscard]] Frontier spatial(
    const Spatial& problem,
    const Machine& machine,
    std::span<const Extent> extents,
    std::span<const Count> channels,
    std::span<const Count> warps
);

} // namespace proofline::schedule
