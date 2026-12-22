#pragma once

#include <cmath>

namespace proofline::decimal {

// Round a binary64 value to an exact decimal scale (10^digits, digits >= 0).
// The product can round to a half-integer even when the exact product lies
// just above or below the tie. A fused subtraction recovers that lost sign.
[[nodiscard]] inline double
round_scaled(double value, double scale) noexcept {
    const double magnitude = std::abs(value);
    const double scaled = magnitude * scale;
    if (scaled >= 0x1p53) {
        // The decimal quantum is now smaller than the spacing of the input.
        return value;
    }
    const double lo = std::floor(scaled);
    double nearest = std::round(scaled);
    if (scaled - lo == 0.5) {
        const double residual = std::fma(magnitude, scale, -scaled);
        const bool up = residual > 0.0 || (residual == 0.0 && std::fmod(lo, 2.0) != 0.0);
        nearest = lo + up;
    }
    return std::copysign(nearest / scale, value);
}
} // namespace proofline::decimal
