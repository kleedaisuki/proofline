#pragma once

#include <cstddef>
#include <optional>

namespace proofline::evidence::diagnosis {

struct Error {
    std::optional<double> magnitude;
    double violation;
    std::size_t nonfinite;
    std::size_t finite;

    [[nodiscard]] std::size_t
    failures() const noexcept {
        return nonfinite + finite;
    }
};

struct Effect {
    bool verified = false;
    std::optional<double> reduction = 0.;
    std::optional<double> nonfinite;
};

enum class Control { Direct, Upstream, InvalidInput, UnstableReference, Confounded };

// The host supplies observations from the same controlled experiment. Reductions
// use the unrounded magnitude; reporting to two decimals happens at the edge.
struct Intervention {
    Error original;
    double threshold_pct;
    bool exact;

    [[nodiscard]] bool bypass(const Error& after, bool passed, bool structural) const;
    [[nodiscard]] Effect substitute(const Error& after, bool passed, bool structural) const;
    [[nodiscard]] Control input(
        const Error& post_input,
        const Error& post_output,
        bool passed,
        bool structural,
        bool cast_underflow
    ) const;
    [[nodiscard]] Control quantized(
        double input_violation,
        bool direct_passed,
        double direct_violation,
        bool quantized_passed,
        double quantized_violation
    ) const;
};

} // namespace proofline::evidence::diagnosis
