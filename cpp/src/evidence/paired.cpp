#include "proofline/evidence/paired.hpp"

#include <cmath>
#include <stdexcept>

namespace proofline::evidence::paired {

Parity
classify_parity(const Checks& checks) noexcept {
    if (!checks.same_dtype
        || !checks.warm
        || !checks.timed
        || !checks.effects
        || checks.reference == Reference::Failed)
        return Parity::Failed;
    if (checks.reference == Reference::Unavailable)
        return Parity::SameDtype;
    return checks.baseline_drift ? Parity::BaselineDrift : Parity::Passed;
}

Tier
classify(const Provenance& origin, bool timing_valid) noexcept {
    if (origin.parity == Parity::Failed)
        return Tier::ParityFailed;
    if (!timing_valid)
        return Tier::InvalidTiming;
    if (origin.parity == Parity::Skipped)
        return Tier::Unverified;
    if (!origin.isolated)
        return Tier::Unisolated;
    if (origin.binding == Binding::Unbound)
        return Tier::Unbound;
    if (origin.binding == Binding::Baseline)
        return Tier::BaselineOnly;
    if (origin.parity == Parity::SameDtype)
        return Tier::SameDtype;
    return origin.parity == Parity::BaselineDrift ? Tier::BaselineDrift : Tier::Measured;
}

Exclusion
exclusion(const TimingAudit& audit) noexcept {
    if (audit.device_escape)
        return Exclusion::CrossDevice;
    if (!audit.device_audit)
        return Exclusion::DeviceAudit;
    if (audit.stream_escape)
        return Exclusion::SideStream;
    if (audit.delayed_mutation)
        return Exclusion::DelayedMutation;
    if (audit.timed_mutation)
        return Exclusion::TimedMutation;
    if (!audit.history_audit)
        return Exclusion::HistoryAudit;
    return audit.random_state_restored ? Exclusion::None : Exclusion::RandomState;
}

Verdict
interpret(const Confidence& confidence) noexcept {
    // Median ratio and sign dominance address distinct hypotheses. Preserve
    // opposing mean evidence even when the sign test is inconclusive.
    if (confidence.conflicting)
        return Verdict::Conflicting;
    const bool significant = confidence.significant();
    const bool positive = significant && confidence.positive > confidence.negative;
    const bool negative = significant && confidence.negative > confidence.positive;
    if (confidence.speedup.front() > 1.) {
        if (negative || confidence.mean_delta.front() > 0.)
            return Verdict::Conflicting;
        if (positive)
            return Verdict::Faster;
    }
    if (confidence.speedup.back() < 1.) {
        if (positive || confidence.mean_delta.back() < 0.)
            return Verdict::Conflicting;
        if (negative)
            return Verdict::Slower;
    }
    return Verdict::Noise;
}

namespace {
Verdict
timing(const Study& study) {
    if (!study.regression)
        return Verdict::InvalidTiming;
    if (study.pairs < minimum_pairs)
        return Verdict::Insufficient;
    if (study.pairs % 2)
        return Verdict::Unbalanced;
    if (!study.confidence)
        throw std::invalid_argument("paired assessment requires confidence for balanced trials");
    const Confidence& c = *study.confidence;
    if (!std::isfinite(c.sign_p)
        || c.sign_p < 0
        || c.sign_p > 1
        || c.positive > study.pairs / 2
        || c.negative > study.pairs / 2 - c.positive)
        throw std::invalid_argument("inconsistent sign evidence in paired assessment");
    return interpret(c);
}
} // namespace

Decision
assess_pair(const Study& study) {
    Decision decision{};
    const Verdict performance = timing(study);
    decision.performance = performance;
    const bool valid = study.regression.has_value();
    const bool sufficient = study.pairs >= minimum_pairs && study.pairs % 2 == 0;
    decision.tier = classify(study.origin, valid);

    const bool point_ok =
        !study.max_regression || (valid && study.regression->point <= *study.max_regression);
    Gate gate = Gate::Unset;
    if (study.max_regression) {
        const double limit = *study.max_regression;
        if (!valid)
            gate = Gate::InvalidTiming;
        else if (!sufficient || !study.regression->interval)
            gate = point_ok ? Gate::PointPass : Gate::PointFail;
        else if (study.regression->interval->back() <= limit)
            gate = Gate::Pass;
        else if (study.regression->interval->front() > limit)
            gate = Gate::Fail;
        else
            gate = Gate::Inconclusive;
    }
    decision.gate = gate;
    decision.point_ok = point_ok;
    decision.confidence_ok = gate == Gate::Unset || gate == Gate::Pass;

    const Parity parity = study.origin.parity;
    if (parity == Parity::Failed)
        decision.verdict = Verdict::ParityFailed;
    else if (!valid)
        decision.verdict = Verdict::InvalidTiming;
    else
        decision.verdict = point_ok ? performance : Verdict::RegressionExceeded;

    // A speedup can be valid within an isolated pair while its identity is
    // insufficient to apply it to a different workload. Binding affects tier.
    const bool comparable = valid && parity != Parity::Failed && parity != Parity::Skipped;
    decision.speedup_valid =
        comparable && sufficient && study.origin.isolated && performance != Verdict::Conflicting;
    decision.point_passed = comparable && point_ok;
    decision.confidence_passed = decision.speedup_valid && decision.confidence_ok;
    decision.passed = decision.confidence_passed && point_ok;
    return decision;
}

} // namespace proofline::evidence::paired
