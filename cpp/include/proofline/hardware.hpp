#pragma once

#include "proofline/roofline.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace proofline::hardware {

using Channels = std::unordered_map<std::string, double>;

struct RateRule {
    std::string source;
    double scale;
    std::string required_feature;
    std::string multiplier;
    bool floor_at_base;
};

// Named formats and their performance policies belong to the caller. A plan resolves
// all of them against one machine's available channels in a single pass.
struct RatePlan {
    std::unordered_map<std::string, std::vector<RateRule>> options;
    [[nodiscard]] Channels evaluate(const Channels& channels, double base) const;
};

struct Demand {
    double work;
    double traffic;
    double steps;
    double throughput;
};

[[nodiscard]] std::string_view binding(const roofline::Bound& bound) noexcept;
[[nodiscard]] roofline::Bound evaluate(Demand demand, double bandwidth, double step_seconds);

struct Candidate {
    std::size_t index;
    roofline::Bound bound;
    double relative;
};

[[nodiscard]] std::vector<Candidate>
rank(std::span<const Demand> demands, double bandwidth, double step_seconds);

// The intercept is charged once; the slope is the per-dispatch cost in seconds.
struct DispatchCost {
    double slope;
    double intercept;
};

[[nodiscard]] DispatchCost
fit_dispatch(std::span<const double> counts, std::span<const double> residuals, double prior);

using Matrix = std::vector<std::vector<double>>;
[[nodiscard]] std::vector<double>
fit_nonnegative(const Matrix& design, const std::vector<double>& residuals);

} // namespace proofline::hardware
