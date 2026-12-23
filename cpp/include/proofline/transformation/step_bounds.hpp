#pragma once

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace proofline::transformation {

// A reported number retains the precision of the original evidence. Rounding
// slack applies only to terms recovered from display-only records.
struct Duration {
    std::optional<double> us;
    bool raw{};
};

struct PhaseTotals {
    Duration fused;
    std::optional<double> unfused_us;
    std::optional<double> fused_mb;
    std::optional<double> unfused_mb;
};

struct BackwardSchedule {
    Duration overlapped;
    Duration serial;
    Duration dx;
    Duration dw;
    std::size_t kernels{};
    std::size_t displayed_kernels{};
    std::optional<double> longest_us;
    std::optional<double> longest_raw_us;
    std::optional<double> sum_us;
    bool explicit_zero{};
};

struct StepBounds {
    bool has_work{};
    PhaseTotals forward;
    PhaseTotals step;
    BackwardSchedule backward;
    bool declared_unfused_time{};
    bool declared_unfused_traffic{};
};

struct StepViolation {
    std::string_view code;
    std::optional<double> actual{};
    std::optional<double> required{};
};

// Check the training claim against both phase totals and the kernel ledger.
// Returns violations in report order, retaining the actual and limiting value.
[[nodiscard]] std::vector<StepViolation> verify_step_bounds(const StepBounds& facts);
} // namespace proofline::transformation
