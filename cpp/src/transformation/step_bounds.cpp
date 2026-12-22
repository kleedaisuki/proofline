#include "proofline/transformation/step_bounds.hpp"
#include "proofline/transformation/assessment.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace proofline::transformation {
namespace {

double
sequential_tolerance(Duration forward, Duration backward, Duration step) {
    const double f = *forward.us, b = *backward.us, s = *step.us;
    if (forward.raw && backward.raw && step.raw) {
        const double allowance = 1e-9 * std::max(1., f + b);
        return (f > 0 && b > 0) ? std::min(allowance, 0.25 * std::min(f, b)) : allowance;
    }
    const double displayed = (forward.raw ? 0. : f) + (backward.raw ? 0. : b) + (step.raw ? 0. : s);
    double allowance = std::min(1e-3, 1e-3 * displayed);
    // Two rounded phases can discard half a display unit each, but that
    // tolerance must never erase the smaller phase altogether.
    if ((!step.raw || (!forward.raw && !backward.raw)) && f > 0 && b > 0 && s > f && s > b)
        allowance = std::max(allowance, displayed >= 0.2 ? 0.0101 : 0.05 * displayed);
    if (!forward.raw && f > 0)
        allowance = std::min(allowance, 0.25 * f);
    if (!backward.raw && b > 0)
        allowance = std::min(allowance, 0.25 * b);
    return allowance;
}

bool
covers_serial_sum(const BackwardSchedule& b) {
    const std::size_t n = b.displayed_kernels + !b.serial.raw;
    const double total = *b.sum_us;
    if (n == 0)
        return bounds_consistent(*b.serial.us, total, total > 0);
    const double allowance =
        total > 0 ? std::min(std::max(1e-3, 0.02 * total), std::max(1e-3, 0.0051 * n)) : 0.;
    return (total == 0 || *b.serial.us > 0) && *b.serial.us + allowance >= total;
}
} // namespace

std::vector<StepViolation>
verify_step_bounds(const StepBounds& facts) {
    const PhaseTotals& f = facts.forward;
    const PhaseTotals& t = facts.step;
    const BackwardSchedule& b = facts.backward;
    std::vector<StepViolation> issues;
    const auto check =
        [&](std::optional<double> actual, std::optional<double> required, std::string_view label) {
            if (actual && required && !bounds_consistent(*actual, *required, *required > 0)) {
                issues.push_back({label, actual, required});
                return false;
            }
            return true;
        };

    const std::array times{b.overlapped.us, b.serial.us, b.dx.us, b.dw.us};
    const bool any = std::any_of(times.begin(), times.end(), [](auto v) { return v.has_value(); });
    const bool positive =
        std::any_of(times.begin(), times.end(), [](auto v) { return v && *v > 0; });
    if (facts.has_work && b.kernels) {
        if (any && !positive)
            issues.push_back({"all_zero_bwd_times_with_nonempty_bwd_kernels"});
        if (b.overlapped.us.value_or(0.) <= 0)
            issues.push_back({"zero_or_missing_bwd_overlapped_with_nonempty_bwd_kernels"});
    } else if (!facts.has_work && positive)
        issues.push_back({"nonzero_bwd_times_on_zero_work_blueprint"});

    if (!f.fused.us)
        issues.push_back({"missing_or_invalid_fwd_fused_time_for_training"});
    check(t.fused.us, f.fused.us, "training_step_fused_below_fwd_fused");
    if (b.longest_us) {
        if (!b.sum_us)
            issues.push_back({"bwd_kernels_sum_overflow"});
        check(b.overlapped.us, b.longest_us, "bwd_overlapped_below_single_bwd_kernel");
        if (b.serial.us && b.sum_us && !covers_serial_sum(b))
            issues.push_back({"bwd_serial_below_bwd_kernels_sum", b.serial.us, b.sum_us});
        check(t.fused.us, b.longest_us, "training_step_fused_below_single_bwd_kernel");
    }
    check(b.overlapped.us, b.dx.us, "bwd_overlapped_below_dx_critical");
    check(b.serial.us, b.overlapped.us, "bwd_serial_below_bwd_overlapped");
    check(b.serial.us, b.dx.us, "bwd_serial_below_dx_critical");
    check(b.serial.us, b.dw.us, "bwd_serial_below_dw_parallel");

    // Check both the longest raw kernel and the longest display-only one.
    // The latter can be larger but carries less precise information.
    const auto sequential =
        [&](Duration phase, std::string_view single, std::string_view combined) {
            if (!check(t.fused.us, phase.us, single) || !phase.us || !t.fused.us || !f.fused.us)
                return;
            const double fw = *f.fused.us, bw = *phase.us, step = *t.fused.us;
            const double required = fw + bw;
            if (!std::isfinite(required)) {
                issues.push_back({"training_step_required_seq_sum_overflow", fw, bw});
                return;
            }
            const bool hidden = t.fused.raw
                                && fw > 0
                                && bw > 0
                                && ((f.fused.raw && step <= fw) || (phase.raw && step <= bw));
            if (hidden || step < required - sequential_tolerance(f.fused, phase, t.fused))
                issues.push_back({combined, step, required});
        };
    sequential(
        b.overlapped,
        "training_step_fused_below_bwd_overlapped",
        "training_step_fused_below_fwd_plus_bwd_overlapped"
    );
    sequential(
        b.dx,
        "training_step_fused_below_bwd_dx_critical",
        "training_step_fused_below_fwd_plus_bwd_dx_critical"
    );
    sequential(
        {b.longest_raw_us, true},
        "training_step_fused_below_max_bwd_kernel_raw",
        "training_step_fused_below_fwd_plus_max_bwd_kernel_raw"
    );
    if (b.longest_us && (!b.longest_raw_us || *b.longest_us > *b.longest_raw_us))
        sequential(
            {b.longest_us, false},
            "training_step_fused_below_max_bwd_kernel",
            "training_step_fused_below_fwd_plus_max_bwd_kernel"
        );

    if (facts.declared_unfused_time && !f.unfused_us)
        issues.push_back({"invalid_or_null_raw_fwd_unfused_time_for_training"});
    check(t.unfused_us, f.unfused_us, "training_step_unfused_below_fwd_unfused");
    if (!f.fused_mb)
        issues.push_back({"missing_or_invalid_fwd_hbm_fused_for_training"});
    check(t.fused_mb, f.fused_mb, "training_step_hbm_fused_below_fwd_hbm");
    if (facts.declared_unfused_traffic && !f.unfused_mb)
        issues.push_back({"invalid_or_null_raw_fwd_hbm_unfused_for_training"});
    check(t.unfused_mb, f.unfused_mb, "training_step_hbm_unfused_below_fwd_hbm");
    if (facts.has_work && !b.kernels && !b.explicit_zero)
        issues.push_back({"missing_backward_kernels_for_training_work"});
    return issues;
}
} // namespace proofline::transformation
