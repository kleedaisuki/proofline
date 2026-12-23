#pragma once

#include "proofline/expression.hpp"
#include "proofline/kernels/dispatch.hpp"
#include "proofline/monoids.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace proofline::transformation::scans {

struct Problem {
    std::uint64_t batch, length, hidden, state;
    double item_bytes;
};

struct Target {
    double throughput, bandwidth, shared_bytes;
    kernels::LaunchTarget launch;
    kernels::LaunchPolicy launch_policy;
};

struct Cost {
    expression::Expression work, traffic, scratch, overhead_us;
};

struct Search {
    Cost sequential, blelloch, chunked;
    std::vector<std::uint64_t> chunks;
    double state_tile_cap, chunk_launches, chunk_overhead_us, min_sync_us, sync_factor;
};

struct Chunk {
    std::uint64_t size, blocks;
    double work, traffic, scratch, wall_us;
    bool feasible;
};

enum class Scheme { Eager, Graph, BestSerial, Blelloch, Chunked };

struct Alternative {
    Scheme scheme;
    std::uint64_t depth;
    double wall_us;
    bool feasible;
};

struct Selection {
    std::vector<Chunk> chunks;
    std::size_t preferred_chunk;
    std::array<Alternative, 5> alternatives;
    std::size_t winner;
};

[[nodiscard]] Selection plan(const Problem&, const Target&, const Search&);

struct CheckpointPlan {
    std::vector<monoids::Cut> cuts;
    std::size_t winner;
    double traffic_ratio, time_ratio;
};

[[nodiscard]] CheckpointPlan choose_checkpoint(
    const monoids::Reduction& reduction,
    std::span<const monoids::Branch> branches,
    std::span<const monoids::Boundary> boundaries,
    double throughput,
    double bandwidth,
    std::size_t reference
);
} // namespace proofline::transformation::scans
