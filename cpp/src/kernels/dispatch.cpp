#include <proofline/decimal.hpp>
#include <proofline/kernels/dispatch.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::kernels {
namespace {
Barrier
persistent_barrier(const LaunchRequest& work, const LaunchTarget& target) {
    if (!work.persistent_eligible)
        return Barrier::NotPersistent;
    if (work.count < 2)
        return Barrier::SingleKernel;
    if (work.shared_kib && *work.shared_kib > target.shared_kib)
        return Barrier::SharedLimit;
    if (work.registers && *work.registers > target.register_limit)
        return Barrier::RegisterLimit;
    return Barrier::None;
}

double
efficiency(const LaunchBackend& engine, bool compute, bool pdl) {
    if (!compute)
        return engine.memory;
    return pdl ? engine.pdl_compute.value_or(engine.compute) : engine.compute;
}

double
dispatch_time(const LaunchHost& host, const LaunchTarget& target, bool cpu, bool fixed) {
    if (cpu && fixed && host.cpu_static_us)
        return *host.cpu_static_us;
    const double device = (host.eager ? target.eager_us : target.graph_us) + host.extra_us;
    return (cpu ? host.cpu_us : device) * (fixed ? host.static_factor : 1.0);
}

void
validate_chain(double count, double kernel_us) {
    if (!(count >= 1
          && count == std::floor(count)
          && std::isfinite(count)
          && kernel_us >= 0
          && std::isfinite(kernel_us)))
        throw std::invalid_argument(
            "Launch requires a positive chain length and a nonnegative kernel time"
        );
}
} // namespace

LaunchPlan
plan_launch(const LaunchTarget& target, const LaunchPolicy& policy, const LaunchRequest& work) {
    using decimal::round_scaled;
    validate_chain(work.count, work.kernel_us);
    const Barrier graph = work.host_sync         ? Barrier::HostSync
                          : target.graph_capture ? Barrier::None
                                                 : Barrier::UnsupportedGraph;
    const Barrier pdl = !target.pdl      ? Barrier::UnsupportedPdl
                        : work.count < 2 ? Barrier::SingleKernel
                                         : graph;
    const Barrier grouped =
        work.homogeneous && work.count >= 2 ? Barrier::None : Barrier::Heterogeneous;
    const std::array barriers{
        Barrier::None,
        Barrier::None,
        graph,
        pdl,
        grouped,
        persistent_barrier(work, target)
    };
    const double step = policy.node_step_factor * target.graph_us;
    const double stream = work.kernel_us > 0 ? step : 0.;
    const double cpp = std::max(
        {target.graph_us, target.eager_us * policy.cpp_eager_factor, policy.cpp_wrapper_us}
    );
    const double eager = std::max({cpp, target.eager_us, policy.python_wrapper_us});
    const double copy = work.static_shapes ? 0. : policy.bucket_copy_us;
    const double replay = graph == Barrier::None ? target.graph_us : cpp;
    const std::array<launch::Chain, 6> costs{{
        {eager, eager, stream, target.grid_sync_us, 0.},
        {cpp, cpp, stream, target.grid_sync_us, 0.},
        {target.graph_us, 0., step, target.grid_sync_us, copy},
        {target.graph_us, 0., step, policy.pdl_drain_factor * target.grid_sync_us, copy},
        {replay, 0., 0., 0., policy.group_descriptor_us},
        {replay, 0., 0., policy.persistent_sync_us, 0.},
    }};
    const auto times = launch::chains(work.kernel_us, work.count, costs);
    const launch::Timing& base = times.front();
    LaunchPlan plan{};
    plan.body_us = round_scaled(base.body, 1000.);
    for (std::size_t i = 0; i < times.size(); ++i) {
        const launch::Timing& time = times[i];
        const double denom = std::max(time.wall, 1e-9);
        const double tax = time.wall > 0. ? time.overhead / denom * 100. : 0.;
        const double speedup = time.wall > 0. ? base.wall / denom : 1.;
        RegimeEstimate& row = plan.regimes[i];
        row = {
            static_cast<Regime>(i),
            barriers[i],
            round_scaled(time.wall, 1000.),
            round_scaled(time.overhead, 1000.),
            round_scaled(tax, 100.),
            round_scaled(speedup, 1000.)
        };
        // The published launch policy breaks ties at nanosecond resolution
        // in regime order. Keep the same choice for native callers and reports.
        if (row.barrier == Barrier::None && row.wall_us < plan.recommended().wall_us)
            plan.best = i;
    }
    const double eager_tax = plan.regimes.front().tax_pct;
    const auto gain = [&](double wall) { return (base.wall / std::max(wall, 1e-9) - 1.) * 100.; };
    const double kernel_gain = gain(base.body * 0.8 + base.overhead);
    const double launch_gain = gain(plan.recommended().wall_us);
    plan.priority = launch_gain > kernel_gain * policy.roi_ratio ? Priority::Launch
                    : eager_tax >= policy.joint_tax_pct          ? Priority::Joint
                                                                 : Priority::Kernel;
    plan.launch_dominates = eager_tax >= policy.launch_tax_pct;
    plan.kernel_gain_pct = round_scaled(kernel_gain, 100.);
    plan.launch_gain_pct = round_scaled(launch_gain, 100.);
    return plan;
}

StackComparison
compare_stacks(
    const LaunchTarget& target,
    const StackRequest& work,
    const LaunchBackend& baseline,
    std::span<const LaunchStack> options
) {
    validate_chain(work.count, work.kernel_us);
    if (!(work.gpu_bandwidth > 0
          && work.gpu_flops > 0
          && work.cpu_bandwidth > 0
          && work.cpu_flops > 0))
        throw std::invalid_argument("Host and device rates must be positive");
    const auto roof = [&](double bw, double flops) {
        return 1e6 * std::max(work.bytes / bw, work.flops / flops);
    };
    const double gpu = std::max(work.kernel_us, roof(work.gpu_bandwidth, work.gpu_flops));
    const double ratio = work.compute_bound ? work.gpu_flops / work.cpu_flops
                                            : work.gpu_bandwidth / work.cpu_bandwidth;
    const double cpu = work.bytes || work.flops ? roof(work.cpu_bandwidth, work.cpu_flops)
                                                : work.kernel_us * ratio;
    const double reference = efficiency(baseline, work.compute_bound, target.pdl);
    if (!(reference > 0.))
        throw std::invalid_argument("Baseline efficiency must be positive");
    const double eager = work.count * (target.eager_us + gpu / reference);
    std::vector<launch::Stack> costs;
    StackComparison result;
    result.ranked.reserve(options.size());
    costs.reserve(options.size());
    for (const auto& [host, engine] : options) {
        StackBarrier barrier = StackBarrier::None;
        if (host.replay && (engine.cpu || !work.static_shapes))
            barrier = StackBarrier::StaticGpu;
        else if (host.pdl && (!target.pdl || work.count < 2))
            barrier = StackBarrier::Pdl;
        const double rate = efficiency(engine, work.compute_bound, target.pdl);
        const double tau = dispatch_time(host, target, engine.cpu, work.static_shapes);
        costs.push_back(
            {tau, engine.cpu ? cpu : gpu, rate, barrier == StackBarrier::None ? host.overlap : 0.}
        );
        result.ranked.push_back({result.ranked.size(), barrier, tau, rate, {}, {}});
    }
    const auto timings = launch::stacks(work.count, costs);
    for (StackEstimate& row : result.ranked) {
        row.timing = timings[row.source];
        if (row.barrier == StackBarrier::None && row.timing.wall)
            row.speedup = eager / row.timing.wall;
    }
    std::stable_sort(
        result.ranked.begin(),
        result.ranked.end(),
        [](const StackEstimate& a, const StackEstimate& b) {
            if (a.barrier != StackBarrier::None)
                return false;
            return b.barrier != StackBarrier::None || a.timing.wall < b.timing.wall;
        }
    );
    if (!result.ranked.empty() && result.ranked.front().barrier == StackBarrier::None)
        result.winner = result.ranked.front().source;
    return result;
}
} // namespace proofline::kernels
