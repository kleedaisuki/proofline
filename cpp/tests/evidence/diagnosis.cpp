#include "proofline/evidence/diagnosis.hpp"
#include "proofline/evidence/intervention.hpp"
#include <limits>

#include <array>
#include <cassert>

int
main() {
    using namespace proofline::evidence::diagnosis;
    const Intervention comparison{{5., 2., 0, 3}, 50., false};
    const Error near{1., 1.00001, 0, 1};
    assert(!comparison.substitute(near, false, false).verified); // display rounds to 50%
    assert(comparison.input({1., 0.9, 0, 0}, near, true, false, false) == Control::Upstream);
    assert(comparison.quantized(5., false, 4., false, 2.) == Control::Confounded);
    assert(comparison.quantized(5., false, 4., false, 1.) == Control::Direct);
    const Intervention mismatch{{{}, std::numeric_limits<double>::infinity(), 4, 0}, 50., false};
    assert(mismatch.bypass({1., 1., 1, 1}, false, false));
    assert(!mismatch.substitute(near, false, false).reduction);
    Study study{
        {true, true, true, true, false, true},
        {false, false, true, false, false, false, false, false, false, false, false},
        {},
        Tf32Probe::Unconfirmed,
        false
    };
    Diagnosis result = diagnose(study);
    assert(!result.passed && result.causes.front() == Cause::Precision);
    study.artifact.bound_exceeded = true;
    assert(diagnose(study).causes.front() == Cause::StaticBound);
    study.comparisons.vs_promoted = false;
    assert(diagnose(study).causes.front() == Cause::Formula);
    study.comparisons.promoted_reference_nonfinite = true;
    assert(diagnose(study).causes.front() == Cause::UnresolvedPromotion);
    study.comparisons.independent_promoted_mismatch = true;
    assert(diagnose(study).causes.front() == Cause::Formula);
    study.runs.reference = false;
    result = diagnose(study);
    assert(result.causes.size() == 2 && result.causes.front() == Cause::ReferenceInstability);

    // An upstream sub-tolerance difference may be amplified by a later call.
    const std::vector<Layer> layers{
        {0, false, false, true, true, true, true, true, true, 0.5, 0.01},
        {1, false, false, true, false, false, true, true, true, 10., 3.},
        {2, true, false, true, true, false, true, true, true, 20., 10.}
    };
    const ProbePlan plan(layers, 2);
    assert(plan.first() == 1 && plan.amplifier() == 1);
    assert(plan.substitutions(0).size() == 1);
    const std::array<Probe, 1> first{{{1, false, true, false, false, 80., {}}}};
    assert(plan.backtrack(0, first) == std::vector<Index>{0});
    assert(plan.locate(plan.first(), first).source == Origin::Unknown);
    const std::array<Probe, 2> confirmed{{first.front(), {0, true, false, false, false, 100., {}}}};
    const Localization answer = plan.locate(plan.first(), confirmed);
    assert(answer.source == Origin::Substitution && answer.index == 1);
    const std::array<Probe, 2> cleared{{first.front(), {0, false, false, false, true, 0., {}}}};
    assert(plan.locate(plan.first(), cleared).source == Origin::Upstream);
    const ProbePlan limited(layers, 1);
    assert(limited.backtrack(0, first).empty());
}
