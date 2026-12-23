#pragma once

#include "proofline/expression.hpp"
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::precision {

// The policy chooses eligibility, guards and storage ratios. The kernel is
// independent of operation names, numeric formats and their hardware support.
struct Node {
    double work;
    double traffic;
    double tiled_traffic;
    double steps;
    double activation_io;
    double parameters;
    bool sensitive;
    bool eligible;
};

struct Format {
    double quantized_rate;
    double activation_scale;
    double weight_scale;
    double dense_rate;
    double dense_scale;
    double guard_rate;
    double guard_scale;
    bool keep_sensitive;
};

struct Estimate {
    double seconds{};
    double floor{};
    double work{};
    double traffic{};
    double compute{};
    double memory{};
    double serial{};
    std::size_t guarded{};
    std::size_t quantized{};
};

std::vector<Estimate> sweep(
    std::span<const Node> nodes,
    std::span<const Format> formats,
    double activation_io,
    double parameters,
    double bandwidth,
    double step
);

struct Prediction {
    double work;
    double traffic;
    double compute;
    double memory;
    double sfu;
    double serial;
    double overhead;
    double total;
};

// All expressions share a frame of shape dimensions and recipe features.
// Python supplies the frame layout and formulas, including the cost of the
// chosen approximation; the kernel only knows how to combine resource bounds.
struct CostModel {
    expression::Expression work;
    expression::Expression traffic;
    expression::Expression special;
    expression::Expression steps;
    expression::Expression throughput;

    [[nodiscard]] Prediction predict(
        std::span<const double> inputs,
        double bandwidth,
        double step,
        double special_rate,
        double overhead_ratio
    ) const;
};

struct Option {
    double error;
    double latency;
};

using Layer = std::vector<Option>;
using Assignment = std::vector<std::size_t>;
using Solutions = std::vector<std::optional<Assignment>>;

// One choice per layer. Exact weighted errors decide feasibility; discretization
// controls the number of retained alternatives and therefore optimality.
Solutions
allocate(std::span<const Layer> layers, std::span<const double> budgets, std::size_t buckets);

} // namespace proofline::precision
