#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace proofline::monoids {
using Axes = std::vector<std::size_t>;
using Shape = std::vector<double>;

struct TrafficPlan {
    // All uses of a given input alias the same storage. Keep the largest accessed slice.
    std::vector<std::vector<Axes>> inputs;
    Axes output;
    std::vector<Axes> intermediates;
    std::vector<std::size_t> consumers;
};

struct Traffic {
    double input_bytes;
    double output_bytes;
    double extra_bytes;
    std::vector<double> intermediate_bytes;
};

std::vector<Traffic>
evaluate(const TrafficPlan& plan, std::span<const Shape> shapes, double bytes_per_element);

struct Branch {
    double rows;
    double accumulators;
    double score_work;
};

struct Boundary {
    double input_moves;
    double output_moves;
    double intermediate_moves;
    double summary_moves;
    double work_passes;
    double replay_passes;
};

struct Cut {
    double traffic;
    double replay_work;
    double memory_seconds;
    double compute_seconds;
    double seconds;
};

struct Reduction {
    double length;
    double input_bytes;
    double output_bytes;
    double materialized_bytes;
    double element_bytes;
    double summary_bytes_per_row;
    double accumulator_bytes;
    double work_per_cell;
    double work_per_accumulation;
};

std::vector<Cut> checkpoint_costs(
    const Reduction& reduction,
    std::span<const Branch> branches,
    std::span<const Boundary> boundaries,
    double throughput,
    double bandwidth
);
} // namespace proofline::monoids
