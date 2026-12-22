#include "proofline/transformation/assessment.hpp"

#include "proofline/decimal.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace proofline::transformation {
namespace {

bool
nonnegative(double value) noexcept {
    return std::isfinite(value) && value >= 0;
}

double
spacing(double value) noexcept {
    if (value == std::numeric_limits<double>::max())
        return value - std::nextafter(value, 0.);
    return std::nextafter(value, std::numeric_limits<double>::infinity()) - value;
}

// Production declarations use two or three decimal places. Preserve larger
// precision requests via locale-independent decimal conversion; Apple libc++
// versions predating LLVM 20 lack floating-point from_chars.
double
rounded(double value, int digits) {
    if (digits == 2 || digits == 3)
        return decimal::round_scaled(value, digits == 2 ? 100. : 1000.);
    if (digits > 323)
        return value;
    std::stringstream text;
    text.imbue(std::locale::classic());
    text.precision(digits);
    text << std::fixed << value;
    double display{};
    text >> display;
    return display;
}

// When the fixed-width display rounds to zero, legacy reports retain a
// significant-digit approximation. Compare in decimal to preserve subnormals.
struct Magnitude {
    int exponent;
    char first;
};

Magnitude
decimal_magnitude(double value) {
    char buffer[1100];
    const auto rendered =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific, 1074);
    const char* exponent = std::find(buffer, rendered.ptr, 'e') + 1;
    int e{};
    std::from_chars(exponent, rendered.ptr, e);
    return {e, buffer[0]};
}

bool
display_matches(double declared, double ratio, int digits) {
    const double display = rounded(ratio, digits);
    const double tolerance = 2 * std::max(spacing(ratio), spacing(declared));
    if (display > 0) {
        if (std::abs(declared - display) <= std::max(tolerance, 2 * spacing(display)))
            return true;
        // Exact halfway points are odd multiples of 2^(-digits-1);
        // 5^digits is odd. Accept the alternate half-up rendering.
        const double half_units = std::ldexp(ratio, std::min(digits, 323) + 1);
        if (display < ratio && std::isfinite(half_units) && std::fmod(half_units, 2.) == 1.) {
            const double upper = ratio + (ratio - display);
            return std::abs(declared - upper) <= std::max(tolerance, 2 * spacing(upper));
        }
        return false;
    }
    const double difference = std::abs(declared - ratio);
    if (std::fma(100., difference, -ratio) > 0.)
        return false;
    if (difference <= tolerance)
        return true;
    const Magnitude excess = decimal_magnitude(difference - tolerance);
    const int half_step = decimal_magnitude(ratio).exponent - digits;
    // The cutoff is 5*10^half_step. At this scale it has a factor 5
    // in the denominator, hence no binary64 value sits exactly on it.
    return excess.exponent < half_step || (excess.exponent == half_step && excess.first < '5');
}
} // namespace

bool
bounds_consistent(double value_us, double floor_us, bool has_work) noexcept {
    return nonnegative(value_us)
           && nonnegative(floor_us)
           && (value_us > 0 || (!has_work && floor_us == 0))
           && value_us + std::min(1e-3, 1e-3 * floor_us) >= floor_us;
}

double
budget_tolerance_mb(double mb) noexcept {
    return std::min(1e-9, 1e-6 * std::max(0., mb));
}

std::optional<double>
positive_ratio(std::optional<double> numerator, std::optional<double> denominator) noexcept {
    if (!numerator || !denominator || !(*numerator > 0) || !(*denominator > 0))
        return std::nullopt;
    const double result = *numerator / *denominator;
    if (result > 0 && std::isfinite(result))
        return result;
    return std::nullopt;
}

bool
matches_serialized_ratio(double declared, double recomputed, bool is_raw, int digits) {
    if (!nonnegative(declared) || !nonnegative(recomputed) || !declared || !recomputed)
        return false;
    if (is_raw) {
        const double tolerance =
            std::min(0.01 * recomputed, std::max(1e-6 * recomputed, 4. * spacing(recomputed)));
        return std::abs(declared - recomputed) <= tolerance;
    }
    if (digits < 0)
        throw std::invalid_argument("Speedup decimal places must be nonnegative");
    return display_matches(declared, recomputed, digits);
}

std::string_view
budget_status_name(BudgetStatus status) noexcept {
    switch (status) {
    case BudgetStatus::NotApplicable:
        return "not_applicable";
    case BudgetStatus::Unknown:
        return "unknown";
    case BudgetStatus::Satisfied:
        return "satisfied";
    case BudgetStatus::Exceeded:
        return "exceeded";
    case BudgetStatus::Invalid:
        return "invalid_budget";
    case BudgetStatus::Inconsistent:
        return "inconsistent_budget_report";
    case BudgetStatus::InconsistentUpstream:
        return "inconsistent_upstream_budget_report";
    }
    return "invalid_budget";
}

BudgetAssessment
assess_budget(const BudgetFacts& facts) {
    BudgetAssessment result;
    result.upstream_budget_present =
        facts.upstream_budget_present || facts.blueprint_mb || facts.upstream_mb;
    bool invalid = facts.invalid_upstream;
    for (const std::optional<double> amount : {facts.blueprint_mb, facts.upstream_mb}) {
        if (amount) {
            if (!nonnegative(*amount) || *amount == 0)
                invalid = true;
            else if (!result.upstream_mb || *amount < *result.upstream_mb)
                result.upstream_mb = amount;
        }
    }
    if (facts.training_mb && (!nonnegative(*facts.training_mb) || *facts.training_mb == 0))
        invalid = true;
    result.any_budget = invalid || result.upstream_mb || facts.training_mb || facts.caller_mb;
    result.upstream_budget_contradiction = invalid;
    if (!facts.step_complete || !facts.planned_mb) {
        const bool forward = facts.forward_only && !facts.step_present && !result.any_budget;
        result.candidate_budget_ok = result.baseline_budget_ok = forward;
        result.budget_status = forward   ? BudgetStatus::NotApplicable
                               : invalid ? BudgetStatus::Invalid
                                         : BudgetStatus::Unknown;
    } else if (invalid) {
        result.budget_status = BudgetStatus::InconsistentUpstream;
    } else if (!result.any_budget) {
        result.candidate_budget_ok = result.baseline_budget_ok = !facts.flagged_exceeded;
        result.upstream_budget_contradiction = facts.flagged_exceeded;
        result.budget_status =
            facts.flagged_exceeded ? BudgetStatus::Inconsistent : BudgetStatus::NotApplicable;
    } else {
        const auto fits = [](double use, std::optional<double> limit) {
            return !limit || use <= *limit + budget_tolerance_mb(*limit);
        };
        const auto upstream_fits = [&](double use) {
            return fits(use, result.upstream_mb) && fits(use, facts.training_mb);
        };
        result.baseline_budget_ok = facts.baseline_mb
                                    && upstream_fits(*facts.baseline_mb)
                                    && fits(*facts.baseline_mb, facts.caller_mb);
        if (facts.flagged_exceeded)
            result.budget_status = BudgetStatus::Exceeded;
        else if (!upstream_fits(*facts.planned_mb)) {
            result.upstream_budget_contradiction = true;
            result.budget_status = BudgetStatus::InconsistentUpstream;
        } else if (!fits(*facts.planned_mb, facts.caller_mb))
            result.budget_status = BudgetStatus::Inconsistent;
        else {
            result.candidate_budget_ok = true;
            result.budget_status = BudgetStatus::Satisfied;
        }
    }
    return result;
}

SpeedupAssessment
assess_speedup(const SpeedupClaims& claims, std::optional<double> recomputed) {
    const auto matches = [&](const std::vector<double>& values, bool raw, int digits) {
        return std::all_of(values.begin(), values.end(), [&](double value) {
            return recomputed && matches_serialized_ratio(value, *recomputed, raw, digits);
        });
    };
    return {
        !claims.invalid
            && matches(claims.raw, true, 3)
            && matches(claims.displayed, false, 3)
            && matches(claims.legacy, false, 2),
        claims.withheld
    };
}

BlueprintAssessment
certify_blueprint(const BlueprintClaims& c) {
    BudgetFacts facts = c.budget;
    facts.forward_only = !c.include_backward;
    const BudgetAssessment budget = assess_budget(facts);
    const auto valid_time = [&](std::optional<double> time) {
        return time && nonnegative(*time) && (!c.has_work || *time > 0);
    };
    const bool forward_ok =
        c.fwd_bounds_consistent
        && valid_time(c.fused_us)
        && c.fused_mb
        && nonnegative(*c.fused_mb)
        && (!c.unfused_time_declared || valid_time(c.unfused_us))
        && (!c.unfused_hbm_declared || (c.unfused_mb && nonnegative(*c.unfused_mb)));
    const bool step_ok =
        c.budget.step_complete && valid_time(c.step_unfused_us) && valid_time(c.step_fused_us);
    const bool certified = c.whole_plan_feasible
                           && budget.candidate_budget_ok
                           && forward_ok
                           && (!c.include_backward || step_ok)
                           && c.certified_feasible
                           && c.bounds_consistent;
    std::optional<double> fwd = positive_ratio(c.unfused_us, c.fused_us);
    std::optional<double> step =
        c.budget.step_complete ? positive_ratio(c.step_unfused_us, c.step_fused_us) : std::nullopt;
    std::optional<double> hbm = positive_ratio(c.unfused_mb, c.fused_mb);
    const SpeedupAssessment f = assess_speedup(c.forward, fwd);
    const SpeedupAssessment s = assess_speedup(c.step, step);
    if (!c.whole_plan_feasible || !c.fwd_bounds_consistent || !f.ok || f.withheld)
        fwd.reset();
    if (!c.whole_plan_feasible
        || !budget.candidate_budget_ok
        || !budget.baseline_budget_ok
        || !s.ok
        || s.withheld)
        step.reset();
    if (!c.whole_plan_feasible
        || (hbm
            && c.hbm_reduction_x
            && !matches_serialized_ratio(*c.hbm_reduction_x, *hbm, false, 2)))
        hbm.reset();
    return {
        c.whole_plan_feasible,
        certified,
        fwd,
        certified && fwd,
        step,
        certified && step,
        hbm,
        certified && hbm,
        budget,
        c.fwd_bounds_consistent,
        f,
        s
    };
}
} // namespace proofline::transformation
