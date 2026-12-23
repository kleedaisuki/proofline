#pragma once

#include <cstdint>
#include <optional>

namespace proofline::evidence::roundoff {

// The endpoints are the two directed binary64 roundings of the exact result.
struct Interval {
    double lo, hi;
};

[[nodiscard]] Interval add(double x, double y);
[[nodiscard]] Interval multiply(double x, double y);
[[nodiscard]] Interval fma(double x, double y, double z);

[[nodiscard]] Interval sum_range(Interval a, Interval b);
[[nodiscard]] Interval product_range(Interval a, Interval b, Interval c = {});

struct Difference {
    int sign;
    double value;
};

// Sign and nearest (ties-to-even) rounding of (a + b*x) - (c + d*y).
// A nonzero residual may round to signed zero.
[[nodiscard]] Difference margin(double a, double b, double x, double c, double d, double y);

// An upward bound on (1 + unit)^n - 1, or nullopt past the overflow gate.
[[nodiscard]] std::optional<double> accumulation_factor(std::uint64_t n, double unit);

} // namespace proofline::evidence::roundoff
