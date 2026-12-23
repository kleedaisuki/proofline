#include "proofline/transformation/persistence.hpp"

#include <cassert>

using namespace proofline::transformation;

int
main() {
    const PersistentScope inference{5., true, true, true, false, true};
    PersistentFacts kernel{};
    kernel.applicable = true;
    kernel.multiple_stages = true;
    kernel.raw_feasible = PersistentClaim::Yes;
    kernel.sequential_us = 12.;
    kernel.latency_us = 6.;
    kernel.hbm_mb = 18.;
    kernel.floor_us = 4.;
    const PersistentDecision legacy = certify_persistent(kernel);
    assert(legacy.structural && !legacy.certified && !legacy.speedup);
    const PersistentDecision selected = assess_persistent(kernel, inference);
    assert(selected.include && selected.certified && selected.speedup == 2.);
    PersistentScope training = inference;
    training.inference = false;
    const PersistentDecision skipped = assess_persistent(kernel, training);
    assert(!skipped.include && !skipped.certified);

    // Upstream evidence constrains publication even if the local floor fits.
    kernel.floor_us = 8.;
    const PersistentDecision veto = assess_persistent(kernel, inference);
    assert(veto.upstream_veto && !veto.bounds && !veto.certified);
    // A malformed explicit certificate must still trigger the prior floor
    // check (a null display field is distinct from an absent floor).
    PersistentFacts malformed = kernel;
    malformed.floor_us.reset();
    malformed.null_display_floor = true;
    malformed.certified_ratio_declared = true;
    malformed.speedups.invalid = true;
    const PersistentDecision rejected = assess_persistent(malformed, inference);
    assert(rejected.upstream_veto && !rejected.bounds && !rejected.certified);

    kernel.floor_us = 4.;
    kernel.certified_bounds = PersistentClaim::Yes;
    assert(!assess_persistent(kernel, inference).certified);
    kernel.certified_feasible = kernel.certified_sequential = PersistentClaim::Yes;
    assert(certify_persistent(kernel).speedup == 2.);
    kernel.speedups.withheld = true;
    const PersistentDecision withheld = assess_persistent(kernel, inference);
    assert(withheld.certified && !withheld.speedup);
    kernel.speedups.legacy = {1.5};
    assert(!certify_persistent(kernel).certified);
    assert(!assess_persistent(kernel, inference).certified);

    // A violated sequential bound withholds only the sequential comparison.
    kernel.speedups = {};
    kernel.sequential_us = 3.;
    const PersistentDecision solo = assess_persistent(kernel, inference);
    assert(solo.certified && !solo.sequential_bounds && !solo.speedup);
    kernel.sequential_us = kernel.latency_us = kernel.floor_us = 0.;
    assert(!certify_persistent(kernel).certified);
    kernel.work = PersistentClaim::No;
    assert(certify_persistent(kernel).certified);
}
