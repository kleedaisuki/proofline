#include "proofline/evidence/paired.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

int
main() {
    using namespace proofline::evidence::paired;
    constexpr double smallest = std::numeric_limits<double>::denorm_min();
    constexpr double largest = std::numeric_limits<double>::max();
    const std::array<double, 6> base{largest, largest, 1, smallest, 10, 20};
    const std::array<double, 6> candidate{largest, largest / 2, 1, 2 * smallest, 20, 10};
    const Signs signs = block_signs(base, candidate);
    assert(signs.positive == 1 && signs.negative == 1 && signs.tied == 1);
    assert(signs.probability() == 1.);
    assert((Signs{7, 1}.probability() == 0.0703125));
    assert((Signs{1075, 0}.probability() == smallest));
    assert((Signs{1076, 0}.probability() == 0.));
    assert((Signs{1000, 1000}.probability() == 1.));

    const Parity verified = classify_parity({true, true, true, true, Reference::Verified, false});
    assert(verified == Parity::Passed);
    assert(
        classify_parity({true, true, false, true, Reference::Verified, false}) == Parity::Failed
    );
    assert(exclusion({false, true, false, true, false, true, false}) == Exclusion::DelayedMutation);

    Study study{
        {verified, true, Binding::Both},
        12,
        Regression{-10., Bounds{-11., -8.}},
        Confidence{{1.08, 1.12}, {-12., -7.}, Signs{6, 0}.probability(), 6, 0},
        0.
    };
    const Decision win = assess_pair(study);
    assert(win.performance == Verdict::Faster && win.verdict == Verdict::Faster);
    assert(win.passed && win.tier == Tier::Measured);
    study.origin.binding = Binding::Baseline;
    assert(assess_pair(study).tier == Tier::BaselineOnly);
    study.regression = Regression{0., Bounds{-1., 1.}};
    const Decision ambiguous = assess_pair(study);
    assert(ambiguous.gate == Gate::Inconclusive && ambiguous.point_passed && !ambiguous.passed);
    study.confidence->mean_delta = {1., 2.};
    assert(assess_pair(study).performance == Verdict::Conflicting);
    study.regression = Regression{1., Bounds{0.25, 1.25}};
    assert(assess_pair(study).verdict == Verdict::RegressionExceeded);
    study.pairs = 13;
    study.confidence.reset();
    assert(assess_pair(study).performance == Verdict::Unbalanced);
    study.pairs = 4;
    assert(assess_pair(study).performance == Verdict::Insufficient);
    study.regression.reset();
    assert(assess_pair(study).tier == Tier::InvalidTiming);
    study.origin.parity = Parity::Failed;
    assert(assess_pair(study).verdict == Verdict::ParityFailed);
}
