#pragma once

#include "proofline/training.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace proofline::planning::saturation {

// Bytes and seconds throughout. An update is costed per trainable parameter.
struct Update {
    double state;
    double traffic;
    double work;
};

[[nodiscard]] Update optimizer_update(
    double state_bytes,
    double flops,
    bool enabled,
    double element_bytes,
    bool master_fp32
);

struct PackingPolicy {
    std::size_t max_jobs;
    double min_gain;
};

struct ConcurrentSummary {
    std::size_t bottleneck;
    double seconds;
    double eager;
    double speedup;
    bool slower;
    double throughput;
    double eager_throughput;
};

[[nodiscard]] ConcurrentSummary
summarize(const training::Bound& bound, double samples, double serial_tolerance);

struct Workload {
    std::string weights;
    bool inference;
    double samples;
    training::Job demand;
};

struct CoSchedule {
    training::Bound bound;
    ConcurrentSummary summary;
    bool shared_weights;
};

[[nodiscard]] CoSchedule co_schedule(
    const training::Resources& capacity,
    std::span<const Workload> workloads,
    bool packed,
    double serial_tolerance
);

struct PackingPoint {
    double seconds;
    std::size_t bottleneck;
    double peak;
    bool spill;
    bool evicted;
    double samples_per_second;
};

struct PackingRow {
    PackingPoint independent;
    PackingPoint packed;
};

struct PackingChoice {
    std::size_t jobs{1};
    double samples_per_second{};
};

struct PackingPlan {
    std::vector<PackingRow> curve;
    PackingChoice independent;
    PackingChoice packed;
};

[[nodiscard]] PackingPlan pack(
    const training::Resources& capacity,
    const training::Job& job,
    double batch,
    bool share_weights,
    PackingPolicy policy
);

struct Load {
    double parameters;
    double trainable;
    double buffers;
    double element_bytes;
    double update_tensors;
};

struct UpdatePolicy {
    double eager_launches;
    double fused_launches;
    double clip_work;
    double unfused_traffic_ratio;
};

struct Operator {
    double tensor;
    double alu;
    double sfu;
    double forward;
    double backward;
    // Absent for non-GEMM operations.
    std::optional<std::array<double, 3>> gemm;
};

struct Work {
    double tensor_work;
    double alu_work;
    double sfu_work;
    double mean_occupancy;
};

[[nodiscard]] Work
aggregate(std::span<const Operator> ops, bool train, bool ieee, double gemm_tile, double sms);

struct ModuleProfile {
    Work work;
    double forward_bytes;
    double resident_bytes;
    double backward_bytes;
    double activation_bytes;
    double input_transfer;
    double execution;
    double eager;
    double kernels;
};

struct ModuleJob {
    training::Job demand;
    double eager;
};

// Module demand for independent seeds or inference streams. The host captures
// the graph with the appropriate gradient policy before passing its totals here.
[[nodiscard]] ModuleJob project(
    const training::Resources& capacity,
    const ModuleProfile& profile,
    Load load,
    double activation_fraction,
    bool training,
    Update update,
    UpdatePolicy policy,
    double accumulation,
    bool fused
);

struct StepProfile {
    double batch;
    double work;
    double input_bytes;
    double stages;
    double forward;
    double backward;
    double eager;
};

struct Loop {
    double accumulation;
    bool clip;
    bool sync_free_clip;
    bool fused_update;
    bool pinned;
    bool sync_item;
    bool locked_batch;
    double cpu_per_sample;
};

struct Scaling {
    std::vector<double> batches;
    double target_fraction;
    double reference_ratio;
    double probe_ratio;
    double keep_min;
    double keep_max;
    double remat_work_ratio;
    double remat_extra_traffic;
    double remat_min_gain;
};

struct Overheads {
    double sync;
    double clip_traffic_ratio;
    double optimizer_traffic_ratio;
    double pageable_bandwidth_fraction;
    double pageable_overhead;
    double compile_threshold;
    double optimizer_threshold;
    double packing_threshold_pct;
};

struct Request {
    training::Resources capacity;
    double compute_rate;
    bool unified;
    Load load;
    Update update;
    UpdatePolicy update_policy;
    StepProfile step;
    Loop loop;
    training::Probe one;
    training::Probe two;
    double critical_steps;
    Scaling scaling;
    Overheads overheads;
    training::Job seed;
    PackingPolicy packing;
};

struct Timing {
    double clip;
    double optimizer;
    double pinned;
    double current;
    double compiled;
    double current_mfu_pct;
    double compiled_mfu_pct;
    double min_accumulation;
    double min_loader_rate;
};

struct Actions {
    // Absent savings distinguish a skipped action from an exact zero estimate.
    std::optional<double> compile;
    std::optional<double> fuse_optimizer;
    std::optional<double> remove_sync;
    std::optional<double> target_batch;
    bool checkpoint;
    bool pack_seeds;
};

struct Plan {
    Timing timing;
    training::BatchFit fit;
    double static_bytes;
    double total_bytes;
    bool fits;
    bool recommend_remat;
    PackingPlan packing;
    Actions actions;
};

[[nodiscard]] Plan analyze(const Request& request);

} // namespace proofline::planning::saturation
