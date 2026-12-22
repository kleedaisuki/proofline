#pragma once

#include <array>
#include <span>
#include <vector>

namespace proofline::launch {
// A chain exposes a first dispatch, recurring unhidden dispatch and a drain per
// boundary. The caller chooses which regimes exist and which are feasible.
struct Chain {
    double initial, recurring, step, drain, extra;
};

struct Stack {
    double dispatch, ideal, efficiency, overlap_fraction;
};

struct Timing {
    double body, overhead, wall, overlap;
};

std::vector<Timing> chains(double kernel_us, double count, std::span<const Chain> candidates);
std::vector<Timing> stacks(double count, std::span<const Stack> candidates);

using Factors = std::array<double, 4>;

// Compare local schedule mutations while holding the algorithm and device
// fixed. Durations use microseconds; rates use operations or bytes per second.
struct Problem {
    double m, n, k, batch, products, element_bytes;
};

struct Machine {
    double flops, bandwidth, cache_bandwidth, cache_capacity, graph_step_us;
};

struct Dispatch {
    double block_m, block_n, partitions, concurrent_blocks, launch_us;
};

struct Efficiency {
    double wave_floor, recovered_tail, spill_multiplier, cache_limit, cache_bonus,
        pipeline_multiplier;
};

Factors neighbor(
    const Problem& problem,
    const Machine& machine,
    const Dispatch& dispatch,
    const Efficiency& efficiency
);

struct Sample {
    double compute, dram, cache, launch, measured;
};

struct Solver {
    double lower, upper, regularization, tolerance;
    int max_iterations;
};

struct Fit {
    Factors factors;
    double objective;
    int iterations;
    bool converged;
};

double predict(const Factors& factors, const Sample& observation);
Fit fit(std::span<const Sample> data, const Solver& solver);
double leave_one_out(std::span<const Sample> data, const Solver& solver);
} // namespace proofline::launch
