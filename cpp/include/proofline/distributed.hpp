#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace proofline::distributed {

using Count = std::uint64_t;
enum class Operation { reduce, partition, exchange, send };

struct Fabric {
    Count per_node;
    double local_gbs;
    double uplink_gbs;
    double local_us;
    double uplink_us;
    double barrier_us;
    bool switched;
    bool symmetric_memory;
    bool multicast;
};

struct Transfer {
    double latency_us;
    double bandwidth_us;
    double bytes;
};

Transfer collective(
    Operation op,
    double message,
    Count ranks,
    const Fabric& fabric,
    bool symmetric,
    double skew
);

struct Layout {
    Count dp;
    Count tp;
    Count pp;
    Count cp;
    Count ep;
    Count microbatches;
};

std::vector<Count> divisors(Count n);
std::vector<Layout> layouts(
    Count world,
    Count batch,
    Count blocks,
    Count query_heads,
    Count kv_heads,
    Count experts,
    bool context_parallel
);

// Python maps model parameters, optimizer policy and ZeRO stages to these
// independent demands. Sizes are bytes, work is FLOP and times are microseconds.
struct Module {
    double work;
    double traffic;
    double activations;
    double weights;
    double gradients;
    double buffers;
    double gather_unit;
    double optimizer_bytes;
    double optimizer_traffic;
    double optimizer_work;
};

struct Placement {
    Count dp;
    Count tp;
    Count pp;
    Count cp;
    Count microbatches;
    Count weight_shards;
    Count gradient_shards;
    Count optimizer_shards;
    double shardable_fraction;
    bool training;
};

struct Partition {
    double static_bytes;
    double activation_bytes;
    double traffic;
    double model_work;
    double optimizer_work;
    double solo_work;
    double solo_traffic;
    double solo_optimizer_work;
};

struct Step {
    double compute_us;
    double hbm_us;
    double busy_us;
    double bubble_fraction;
    double elapsed_us;
    double solo_us;
};

Partition partition(const Module& module, const Placement& plan);
Step price(
    const Partition& rank,
    const Placement& plan,
    double matrix_rate,
    double alu_rate,
    double available_share,
    double bandwidth,
    double communication_bytes,
    double hidden_us,
    double exposed_us
);

// Demand extensions per attended context row; sparse KV index reads scale with full context.
struct Wave {
    double work;
    double work_per_row;
    double element_work;
    double element_per_row;
    double bytes;
    double bytes_per_kv_row;
    Count kv_shards;
    Count row_budget;
    Count index_stride;
};

struct Capacity {
    double matrix_per_us;
    double elements_per_us;
    double bytes_per_us;
    double serial_us;
    double available_fraction;
    Count microbatches;
    Count stages;
};

using Axes = std::vector<std::pair<std::string, double>>;

struct Communication {
    Axes exposed;
    Axes hidden;
    // Each TP primitive can hide up to min(bandwidth cap, compute share x demand).
    std::vector<std::pair<double, double>> tp_windows;
    double bytes;
};

struct Trajectory {
    double elapsed_us;
    double exposed_us;
    double tensor_us;
    double expert_us;
    std::string bottleneck;
};

Trajectory trajectory(
    const Wave& wave,
    const Capacity& capacity,
    const Communication& comm,
    Count first_context,
    Count count
);
} // namespace proofline::distributed
