#include "proofline/evidence/intervention.hpp"

#include <algorithm>
#include <cmath>

namespace proofline::evidence::diagnosis {
namespace {
double
improvement(double after, double before) noexcept {
    return 100. * (1. - after / before);
}

double
reduction(double after, double before) noexcept {
    return std::clamp(improvement(after, before), 0., 100.);
}

bool
fewer_failures(const Error& original, const Error& after) noexcept {
    return after.nonfinite < original.nonfinite && after.failures() < original.failures();
}

bool
attributable(double before, double after) noexcept {
    return std::isfinite(before) && before > 0. && std::isfinite(after);
}
} // namespace

bool
Intervention::bypass(const Error& after, bool passed, bool structural) const {
    if (passed)
        return true;
    if (structural)
        return false;
    const double threshold = threshold_pct / 100.;
    if (fewer_failures(original, after)
        && 1. - static_cast<double>(after.failures()) / original.failures() >= threshold)
        return true;
    if (after.nonfinite)
        return false;
    const auto clears = [threshold](double before, double now) {
        return attributable(before, now) && (before - now) / before >= threshold;
    };
    return (original.magnitude && after.magnitude && clears(*original.magnitude, *after.magnitude))
           || clears(original.violation, after.violation);
}

Effect
Intervention::substitute(const Error& after, bool passed, bool structural) const {
    Effect effect;
    if (original.nonfinite)
        effect.nonfinite = reduction(after.nonfinite, original.nonfinite);
    if (!passed && structural)
        return effect;
    if (!passed && after.nonfinite) {
        if (fewer_failures(original, after)) {
            effect.reduction = reduction(after.failures(), original.failures());
            effect.verified = *effect.reduction >= threshold_pct;
        }
        return effect;
    }
    if (!passed && (!after.magnitude || !std::isfinite(*after.magnitude)))
        return effect;

    if (attributable(original.violation, after.violation)) {
        effect.reduction = reduction(after.violation, original.violation);
        effect.verified = passed || *effect.reduction >= threshold_pct;
    } else if (std::isfinite(original.violation)) {
        effect.verified = passed;
    } else if (passed || (std::isfinite(after.violation) && after.violation <= 1.)) {
        effect.reduction = 100.;
        effect.verified = true;
    } else if (original.nonfinite && !after.nonfinite && std::isfinite(after.violation)) {
        // Clearing nonfinite mismatches can still leave a failing finite result.
        effect.reduction.reset();
    } else if (
        exact
        && original.magnitude
        && after.magnitude
        && attributable(*original.magnitude, *after.magnitude)
    ) {
        effect.reduction = reduction(*after.magnitude, *original.magnitude);
        effect.verified = *effect.reduction >= threshold_pct;
    }
    return effect;
}

Control
Intervention::input(
    const Error& in,
    const Error& out,
    bool passed,
    bool structural,
    bool cast_underflow
) const {
    if (passed || (std::isfinite(in.violation) && in.violation <= 1.))
        return Control::Upstream;
    if (!std::isfinite(in.violation)) {
        if ((!original.nonfinite && std::isfinite(original.violation))
            || (structural && original.nonfinite)
            || in.nonfinite > original.nonfinite
            || cast_underflow)
            return Control::InvalidInput;
        if (in.nonfinite < original.nonfinite
            && improvement(in.nonfinite, original.nonfinite) >= threshold_pct
            && (in.nonfinite ? improvement(out.nonfinite, in.nonfinite) : 0.) < threshold_pct)
            return Control::Upstream;
    } else if (original.nonfinite && !in.nonfinite) {
        const double direct =
            std::isfinite(out.violation) ? improvement(out.violation, in.violation) : 0.;
        if (direct < threshold_pct)
            return Control::Upstream;
    } else if (
        attributable(original.violation, out.violation)
        && improvement(in.violation, original.violation) >= threshold_pct
        && improvement(out.violation, in.violation) < threshold_pct
    ) {
        return Control::Upstream;
    }
    return Control::Direct;
}

Control
Intervention::quantized(
    double input,
    bool direct_passed,
    double direct,
    bool quantized_passed,
    double quantized
) const {
    if (direct_passed || (std::isfinite(direct) && direct <= 1.))
        return Control::Upstream;
    if (quantized_passed)
        return Control::Direct;
    if (attributable(input, direct)) {
        if (direct <= (1. - threshold_pct / 100.) * input)
            return Control::Upstream;
        if (std::isfinite(quantized) && direct > 2. * quantized && quantized < .25 * input)
            return Control::Direct;
    }
    return std::isfinite(quantized) ? Control::Confounded : Control::UnstableReference;
}
} // namespace proofline::evidence::diagnosis
