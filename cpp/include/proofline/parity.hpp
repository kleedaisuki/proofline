#pragma once

#include <span>

namespace proofline::parity {

struct Tolerances {
    double relative;
    double absolute;
    double relative_denominator_floor;
};

// An infinite difference between finite operands is distinct from a nonfinite input.
struct Result {
    bool finite_inputs{true};
    bool close{true};
    double max_absolute{};
    double max_relative{};
    double max_normalized{};
};

[[nodiscard]] Result
compare(std::span<const double> reference, std::span<const double> candidate, Tolerances tolerance);

} // namespace proofline::parity
