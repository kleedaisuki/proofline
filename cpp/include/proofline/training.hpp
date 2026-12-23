#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace proofline::training {

// All traffic and capacities are bytes, times seconds, and resource rates per second.
struct Resources {
    double tensor_rate;
    double alu_rate;
    double sfu_rate;
    double hbm_rate;
    double l2_rate;
    double host_rate;
    double l2_budget;
    double vram_budget;
    double context_bytes;
    double graph_step;
    double eager_step;
};

struct Job {
    double tensor;
    double alu;
    double sfu;
    double cold;
    double reused;
    double shared;
    double host;
    double working_set;
    double peak;
    double shared_static;
    double critical;
    double kernels;
};

struct Bound {
    // The ordering is also the tie-break order used for reporting bottlenecks.
    std::array<double, 6> ceilings;
    double serial;
    double launch;
    double peak;
    double spill;
    bool evicted;
};

Bound
concurrent(const Resources& capacity, std::span<const Job> jobs, bool packed, bool share_weights);

using Curve = std::vector<std::pair<Bound, Bound>>;
Curve sweep(const Resources& capacity, const Job& job, std::size_t count, bool share_weights);

struct Probe {
    double work;
    double traffic;
    double activations;
};

struct BatchFit {
    double activation_slope;
    double activation_intercept;
    double store_limit;
    double remat_limit;
    double saturation;
    double store_rate;
    double remat_rate;
};

// Fit affine resource demand from B=1 and B=2. Candidate selection and acceptance
// thresholds are supplied by the orchestration layer.
BatchFit fit_batches(
    const Probe& one,
    const Probe& two,
    double compute_rate,
    double bandwidth,
    double serial,
    double clip,
    double optimizer,
    double free_bytes,
    double keep_fraction,
    double remat_work_ratio,
    double remat_extra_traffic,
    std::span<const double> candidates,
    double reference_batch,
    double target_fraction,
    double current_batch,
    double probe_ratio
);
} // namespace proofline::training
