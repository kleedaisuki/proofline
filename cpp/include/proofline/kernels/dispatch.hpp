#pragma once

#include <proofline/launch.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::kernels {

// Narrow projection of a resolved hardware profile. Durations use microseconds.
struct LaunchTarget {
    double eager_us, graph_us, grid_sync_us;
    double shared_kib, register_limit;
    bool graph_capture, pdl;
};

struct LaunchPolicy {
    double python_wrapper_us, cpp_wrapper_us;
    double node_step_factor, cpp_eager_factor, bucket_copy_us, pdl_drain_factor;
    double group_descriptor_us, persistent_sync_us;
    double launch_tax_pct, joint_tax_pct, roi_ratio;
};

struct LaunchRequest {
    double kernel_us;
    double count;
    bool static_shapes = true;
    bool host_sync = false;
    bool homogeneous = false;
    bool persistent_eligible = false;
    std::optional<double> shared_kib{};
    std::optional<double> registers{};
};

enum class Regime { Python, Aot, Graph, Pdl, Grouped, Persistent };
enum class Barrier {
    None,
    HostSync,
    UnsupportedGraph,
    UnsupportedPdl,
    SingleKernel,
    Heterogeneous,
    NotPersistent,
    SharedLimit,
    RegisterLimit
};
enum class Priority { Launch, Joint, Kernel };

struct RegimeEstimate {
    Regime regime;
    Barrier barrier;
    double wall_us, overhead_us, tax_pct, speedup;
};

struct LaunchPlan {
    std::array<RegimeEstimate, 6> regimes;
    std::size_t best;
    bool launch_dominates;
    double body_us, kernel_gain_pct, launch_gain_pct;
    Priority priority;

    [[nodiscard]] const RegimeEstimate&
    recommended() const noexcept {
        return regimes[best];
    }
};

[[nodiscard]] LaunchPlan
plan_launch(const LaunchTarget&, const LaunchPolicy&, const LaunchRequest&);

struct LaunchHost {
    bool eager;
    double cpu_us;
    std::optional<double> cpu_static_us;
    double static_factor, extra_us;
    bool replay, pdl;
    double overlap;
};

struct LaunchBackend {
    double compute, memory;
    std::optional<double> pdl_compute;
    bool cpu;
};

struct LaunchStack {
    LaunchHost host;
    LaunchBackend backend;
};

struct StackRequest {
    double kernel_us, count;
    bool static_shapes, compute_bound;
    double bytes, flops;
    double gpu_bandwidth, gpu_flops, cpu_bandwidth, cpu_flops;
};

enum class StackBarrier { None, StaticGpu, Pdl };

struct StackEstimate {
    std::size_t source;
    StackBarrier barrier;
    double dispatch_us, efficiency;
    launch::Timing timing;
    std::optional<double> speedup;
};

struct StackComparison {
    std::vector<StackEstimate> ranked;
    std::optional<std::size_t> winner;
};

// Stable by declared order including infeasible rows. Winner is the source
// ordinal so that names and presentation can stay in the host catalog.
[[nodiscard]] StackComparison compare_stacks(
    const LaunchTarget&,
    const StackRequest&,
    const LaunchBackend& baseline,
    std::span<const LaunchStack> options
);
} // namespace proofline::kernels
