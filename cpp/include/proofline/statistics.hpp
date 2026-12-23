#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <vector>

namespace proofline::statistics {

// Supply random bits in bulk. The caller owns the RNG algorithm, seed and stream lifetime.
using RandomWords = std::function<void(std::span<std::uint32_t>)>;
using MedianPair = std::array<double, 4>; // baseline low/high, candidate low/high

struct Bootstrap {
    std::vector<double> speedups;
    std::vector<double> mean_deltas;
    std::vector<double> median_deltas;
    // Keep exact midpoint operands for rational order statistics at the policy boundary.
    std::map<MedianPair, std::size_t> median_counts;
    // Exceptional sums exceeding binary64 are representable as exact weighted linear forms.
    std::map<std::vector<std::size_t>, std::size_t> overflow_counts;
};

// One draw selects both adjacent observations (AB then BA) for *all* four metrics.
Bootstrap paired_bootstrap(
    std::span<const double> baseline,
    std::span<const double> candidate,
    std::size_t resamples,
    const RandomWords& fill
);

} // namespace proofline::statistics
