#include <proofline/evidence/autoloop.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::evidence::autoloop {

Judgment
adjudicate(const Incumbent& incumbent, const Measurement& trial) {
    // Normalize drift in both directions for latency but only discount speedups.
    // Otherwise an unusually fast baseline could inflate a paired speedup.
    const bool pin = trial.verified_timing
                     && trial.parity.value_or(false)
                     && trial.baseline_us
                     && !incumbent.baseline_us;
    const Metric reference = pin ? trial.baseline_us : incumbent.baseline_us;
    const double ratio = reference && trial.baseline_us && *trial.baseline_us > 0
                             ? *reference / *trial.baseline_us
                             : 1.;
    const double discount = std::min(1., ratio);
    Judgment result{Verdict::Invalid, pin, trial.speedup, trial.interval};
    if (result.speedup)
        *result.speedup *= discount;
    if (result.interval) {
        result.interval->first *= discount;
        result.interval->second *= discount;
    }
    if (!trial.verified_timing)
        return result;
    if (!trial.parity) {
        result.verdict = trial.require_parity ? Verdict::MissingParity : Verdict::Unchecked;
        return result;
    }
    if (!*trial.parity) {
        result.verdict = Verdict::ParityFailure;
        return result;
    }
    const Metric best = incumbent.is_baseline ? reference : incumbent.candidate_us;
    const bool faster = !best
                        || !trial.candidate_us
                        || (*trial.candidate_us < *best && *trial.candidate_us * ratio < *best);
    const bool competing = !incumbent.is_baseline || incumbent.speedup > 1.;
    const double threshold = competing ? std::max(incumbent.speedup, incumbent.upper_bound) : 1.;
    const bool separated = (result.interval && result.interval->first > threshold)
                           || (!competing && trial.distinguishable && discount >= 1. - 1e-12);
    result.verdict = faster && separated && result.speedup && *result.speedup > incumbent.speedup
                         ? Verdict::Promote
                         : Verdict::Retain;
    return result;
}

namespace {
bool
trimmed(Metric baseline, Metric candidate, double fraction) {
    return baseline && candidate && *candidate < *baseline * fraction;
}

Assessment
screen(
    const Baseline& baseline,
    double base_us,
    const Estimate& candidate,
    double calibrated_us,
    const Screening& policy
) {
    Assessment result{calibrated_us, std::nullopt};
    if (calibrated_us > 0 && base_us > 0 && std::isfinite(base_us / calibrated_us)) {
        result.speedup = base_us / calibrated_us;
    }
    // A schedule's workspace limit is checked by its schedule evaluator.
    if (candidate.module && candidate.budget_mb) {
        if (!candidate.memory_mb) {
            result.exclusion = Exclusion::UnknownMemory;
            return result;
        }
        if (*candidate.memory_mb > *candidate.budget_mb) {
            result.exclusion = Exclusion::OverBudget;
            return result;
        }
    }
    if (!result.speedup)
        return result;
    if (candidate.module
        && policy.require_bottleneck_gain
        && *result.speedup < std::max(1.01, policy.min_speedup)) {
        const Demand& a = baseline.demand;
        const Demand& b = *candidate.module;
        result.less_work = trimmed(a.work, b.work, policy.reduction_ratio);
        result.less_traffic = trimmed(a.traffic, b.traffic, policy.reduction_ratio);
        const bool same_launches = !trimmed(a.operations, b.operations, 1.);
        const bool irrelevant = (baseline.bound == Bottleneck::Launch
                                 && same_launches
                                 && (result.less_work || result.less_traffic))
                                || (baseline.bound == Bottleneck::Memory
                                    && same_launches
                                    && result.less_work
                                    && !trimmed(a.traffic, b.traffic, .99))
                                || (baseline.bound == Bottleneck::Compute
                                    && result.less_traffic
                                    && !trimmed(a.work, b.work, .99));
        if (irrelevant) {
            result.exclusion = Exclusion::OffBottleneck;
            return result;
        }
    }
    if (*result.speedup < policy.min_speedup)
        result.exclusion = Exclusion::BelowSpeedup;
    return result;
}
} // namespace

Shortlist
shortlist(
    const Baseline& baseline,
    std::span<const Estimate> candidates,
    const Screening& policy,
    const std::optional<ResidualModel>& model
) {
    const auto predict = [&](double raw) -> double {
        if (!(raw > 0) || !std::isfinite(raw))
            throw std::invalid_argument("expected a positive finite latency");
        return model ? model->predict_us(raw) : raw;
    };
    Shortlist result{predict(baseline.estimated_us), {}, {}};
    std::vector<calibration::Candidate> points;
    std::vector<std::size_t> source;
    result.assessments.reserve(candidates.size());
    result.ranked.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const Estimate& c = candidates[i];
        const Assessment a =
            screen(baseline, result.baseline_us, c, predict(c.estimated_us), policy);
        result.assessments.push_back(a);
        // Keep zero-clipped predictions eligible but outside Pareto certification.
        if (a.exclusion == Exclusion::None && a.calibrated_us > 0) {
            points.push_back({c.module.has_value(), a.calibrated_us, c.memory_mb});
            source.push_back(i);
        }
    }
    const calibration::Frontier frontier = calibration::classify(points);
    for (const std::size_t i : frontier.optimal)
        result.assessments[source[i]].optimal = true;
    if (policy.prune_dominated) {
        for (const std::size_t i : frontier.dominated)
            result.assessments[source[i]].exclusion = Exclusion::Dominated;
    }
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (result.assessments[i].exclusion == Exclusion::None)
            result.ranked.push_back(i);
    }
    std::sort(result.ranked.begin(), result.ranked.end(), [&](std::size_t i, std::size_t j) {
        const Assessment& a = result.assessments[i];
        const Assessment& b = result.assessments[j];
        if (a.calibrated_us != b.calibrated_us)
            return a.calibrated_us < b.calibrated_us;
        if (a.optimal != b.optimal)
            return a.optimal;
        constexpr double unknown = std::numeric_limits<double>::infinity();
        const double left = candidates[i].memory_mb.value_or(unknown);
        const double right = candidates[j].memory_mb.value_or(unknown);
        if (left != right)
            return left < right;
        return candidates[i].id < candidates[j].id;
    });
    for (std::size_t i = policy.top_k; i < result.ranked.size(); ++i)
        result.assessments[result.ranked[i]].exclusion = Exclusion::Overflow;
    return result;
}

Progress
assess_progress(
    Metric stage_us,
    Metric absolute_us,
    Metric eager_us,
    Metric measured_us,
    std::size_t no_gain_streak,
    const Goal& goal
) {
    double floor = 0.;
    for (const Metric bound : {stage_us, absolute_us}) {
        if (bound && *bound > 0 && (floor == 0 || floor > *bound))
            floor = *bound;
    }
    const double ref = measured_us.value_or(std::max(eager_us.value_or(0.), floor));
    Progress p{floor, ref, 0., std::nullopt, std::nullopt, Stop::Continue};
    if (floor > 0 && measured_us && ref < floor * goal.floor_ratio) {
        p.reason = Stop::Recalibrate;
        return p;
    }
    if (floor > 0) {
        p.gap_us = std::max(0., ref - floor);
        if (ref > 0)
            p.efficiency = std::min(1., floor / ref);
        const double headroom = std::max(1., ref / floor);
        if (std::isfinite(headroom))
            p.headroom = headroom;
    }
    if (measured_us && p.efficiency && *p.efficiency >= goal.target_efficiency)
        p.reason = Stop::Efficient;
    else if (measured_us && p.headroom && *p.headroom < goal.min_headroom)
        p.reason = Stop::Headroom;
    else if (no_gain_streak >= goal.patience)
        p.reason = Stop::Patience;
    return p;
}
} // namespace proofline::evidence::autoloop
