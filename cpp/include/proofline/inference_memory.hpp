#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace proofline::inference {

// Probability of touching an expert at least once under independent per-token routing.
[[nodiscard]] inline double
fraction_read(double fraction, double tokens) {
    return tokens == 1 ? fraction : 1 - std::pow(1 - fraction, tokens);
}

// Reads use the previous cache; attention includes the token being generated.
// The compressed stream increases traffic, not the number of attention pairs.
struct Positions {
    double global, sliding;
    std::uint64_t window, sparse_budget, stride;

    [[nodiscard]] double
    weighted(double length) const {
        return global * length + sliding * std::min(length, static_cast<double>(window));
    }

    [[nodiscard]] double
    attention(double length) const {
        return sparse_budget ? std::min(length, static_cast<double>(sparse_budget)) : length;
    }

    [[nodiscard]] double
    reads(std::uint64_t length) const {
        return sparse_budget ? attention(length) + static_cast<double>(length / stride) : length;
    }
};

} // namespace proofline::inference
