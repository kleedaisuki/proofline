#pragma once

#include <algorithm>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace proofline::transformation {

struct Waterfall {
    std::vector<std::size_t> order;
    // Indexed by the input position. Consumers retain their own names and payloads.
    std::vector<double> shares;
    double denominator;
};

// Savings are local opportunities and may overlap. Forward-only requests
// normalize by at least their sum; joint requests have a matched full-step
// headroom. The optional gradient recommendations occupy the trailing slots.
[[nodiscard]] inline Waterfall
waterfall(
    std::span<const double> savings,
    double headroom,
    double joint = 0.,
    std::size_t backward = 0
) {
    if (backward > savings.size())
        throw std::invalid_argument("gradient count exceeds the number of opportunities");
    Waterfall result{};
    result.order.resize(savings.size());
    std::iota(result.order.begin(), result.order.end(), std::size_t{0});
    std::stable_sort(result.order.begin(), result.order.end(), [&](std::size_t a, std::size_t b) {
        return savings[a] > savings[b];
    });
    double forward = 0.;
    for (const std::size_t i : result.order)
        if (i < savings.size() - backward)
            forward += savings[i];
    result.denominator = joint > 1e-9 ? joint : std::max({1e-9, headroom, forward});
    result.shares.reserve(savings.size());
    for (const double value : savings)
        result.shares.push_back(
            result.denominator > 1e-9 ? std::min(100., 100. * value / result.denominator)
                                      : (value > 0. ? 100. : 0.)
        );
    return result;
}
} // namespace proofline::transformation
