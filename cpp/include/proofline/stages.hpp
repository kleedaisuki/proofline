#pragma once

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace proofline::stages {

// All byte counts and work estimates may be fractional. Rates use bytes/s and FLOP/s,
// durations use seconds. Precision, cache headroom and backward costs are caller policy.
struct Machine {
    double throughput;
    double bandwidth;
    double step_seconds;
    double dispatch_seconds;
    double cache_capacity;
    double cache_bandwidth;
};

struct Policy {
    double backward_work_ratio;
    double backward_traffic_ratio;
    double recurrent_l2_fraction;
};

using Costs = std::vector<std::pair<double, double>>;

struct Trace {
    Costs costs; // (work, traffic) in the traced representation, one entry per fusion stage
    double minimum_io{};
    double unfused_bytes{};
    std::size_t kernels{};
    std::vector<double> serial_steps;
    std::vector<double> backward_ratios;
    std::vector<double> cache_hits;
    double parameter_bytes{};
    double peak_activation_bytes{};
    std::size_t max_reuse{};
    std::vector<double> parameter_reads; // per operator, not necessarily per stage
    double weight_scale{1};
    double activation_scale{1};
};

struct Estimate {
    double work{};
    double fused_bytes{};
    double unfused_bytes{};
    double minimum_io{};
    double repeated_bytes{};
    double intensity{};
    double compute{};
    double memory{};
    double serial{};
    double forward{};
    double train{};
    double floor{};
    double unfused{};
    double eager{};
    double cached_forward{};
    double cached_floor{};
    double working_set{};
    bool resident{};
    std::string_view binding;
    Costs scaled_costs; // Only materialized when the storage precision differs from the trace.
};

// evaluate() models reuse of parameter reads. The phase interface instead asks whether
// the whole working set fits and, if so, models every transfer at cache bandwidth.
[[nodiscard]] Estimate evaluate(const Trace& trace, const Machine& machine, const Policy& policy);
[[nodiscard]] Estimate evaluate_phase(
    const Costs& costs,
    const Machine& machine,
    const Policy& policy,
    double minimum_io,
    double parameters,
    double input_output
);
} // namespace proofline::stages
