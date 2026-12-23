#include "proofline/transformation/persistence.hpp"
#include "proofline/transformation/assessment.hpp"

namespace proofline::transformation {
namespace {
using Claim = PersistentClaim;
using Reading = std::optional<double>;

bool
declared(Claim claim) {
    return claim == Claim::Yes || claim == Claim::No;
}

bool
complete(const PersistentFacts& facts) {
    return declared(facts.certified_feasible)
           && declared(facts.certified_bounds)
           && declared(facts.certified_sequential);
}

bool
raw_feasible(const PersistentFacts& facts) {
    return facts.raw_feasible == Claim::Yes
           || (complete(facts) && facts.raw_feasible == Claim::Absent);
}

bool
consistent(Reading latency_us, Reading floor_us, bool has_work) {
    return latency_us && floor_us && bounds_consistent(*latency_us, *floor_us, has_work);
}

PersistentDecision
measure(const PersistentFacts& facts, Reading floor_us, Claim work) {
    PersistentDecision result{};
    result.applicable = true;
    result.floor_us = floor_us;
    result.latency_us = facts.latency_us;
    result.hbm_mb = facts.hbm_mb;
    result.sequential_us = facts.sequential_us;
    // Even if marked empty, a nonzero timing establishes the presence of work.
    result.has_work =
        work == Claim::Yes || floor_us > 0.0 || facts.latency_us > 0.0 || facts.sequential_us > 0.0;
    if (facts.multiple_stages && (result.has_work || declared(work))) {
        result.bounds = consistent(facts.latency_us, floor_us, result.has_work);
        result.sequential_bounds = consistent(facts.sequential_us, floor_us, result.has_work);
    }
    return result;
}

} // namespace

PersistentDecision
certify_persistent(const PersistentFacts& facts) {
    if (!facts.applicable)
        return {};
    PersistentDecision result = measure(facts, facts.floor_us, facts.work);
    if (!complete(facts)) {
        result.bounds &=
            facts.certified_feasible != Claim::No && facts.certified_bounds != Claim::No;
        result.sequential_bounds &= facts.certified_sequential != Claim::No;
        result.structural = raw_feasible(facts) && result.bounds;
        return result;
    }
    result.bounds &= facts.certified_bounds == Claim::Yes;
    result.sequential_bounds &= facts.certified_sequential == Claim::Yes;
    const Reading ratio = positive_ratio(facts.sequential_us, facts.latency_us);
    result.certified = facts.certified_feasible == Claim::Yes
                       && raw_feasible(facts)
                       && result.bounds
                       && assess_speedup(facts.speedups, ratio).ok;
    result.structural = result.certified;
    if (result.certified && result.sequential_bounds && !facts.speedups.withheld)
        result.speedup = ratio;
    return result;
}

PersistentDecision
assess_persistent(const PersistentFacts& facts, PersistentScope scope) {
    if (!facts.applicable)
        return {};

    // A prior certificate is a veto, never authority to bypass the current
    // floor. Replay against the original floor before evaluating this scope.
    bool upstream_bounds = !facts.invalid_floor;
    bool upstream_seq = !facts.invalid_floor;
    if (facts.floor_us) {
        upstream_bounds &= consistent(facts.latency_us, facts.floor_us, scope.has_work);
        upstream_seq &= consistent(facts.sequential_us, facts.floor_us, scope.has_work);
    }
    const Claim work = scope.has_work ? Claim::Yes : Claim::No;
    const bool has_claims = facts.certified_feasible != Claim::Absent
                            || facts.certified_bounds != Claim::Absent
                            || facts.certified_sequential != Claim::Absent
                            || facts.certified_ratio_declared
                            || !facts.speedups.raw.empty()
                            || !facts.speedups.displayed.empty()
                            || facts.speedups.withheld;
    bool prior_accepted = true;
    if (has_claims) {
        PersistentFacts probe = facts;
        if (!facts.floor_us && !facts.invalid_floor && !facts.null_display_floor)
            probe.floor_us = scope.floor_us;
        if (facts.work == Claim::Absent)
            probe.work = work;
        const PersistentDecision prior = certify_persistent(probe);
        prior_accepted = prior.certified;
        upstream_bounds &= prior.bounds && facts.certified_bounds != Claim::Invalid;
        upstream_seq &= prior.sequential_bounds && facts.certified_sequential != Claim::Invalid;
    }

    PersistentDecision result = measure(facts, scope.floor_us, work);
    result.has_work = scope.has_work;
    result.include = scope.inference
                     && scope.kernel_depth
                     && facts.multiple_stages
                     && facts.latency_us
                     && facts.hbm_mb;
    result.bounds &= scope.valid_work && upstream_bounds && facts.hbm_mb.has_value();
    result.sequential_bounds &= scope.valid_work && upstream_seq;
    result.upstream_veto =
        !upstream_bounds && consistent(facts.latency_us, scope.floor_us, scope.has_work);

    const Reading ratio = positive_ratio(facts.sequential_us, facts.latency_us);
    result.structural =
        raw_feasible(facts) && prior_accepted && assess_speedup(facts.speedups, ratio).ok;
    result.certified =
        result.bounds && scope.inference && !scope.budget_active && result.structural;
    if (result.certified && result.sequential_bounds && !facts.speedups.withheld)
        result.speedup = ratio;
    return result;
}

} // namespace proofline::transformation
