#include <proofline/evidence/autoloop.hpp>

#include <cassert>
#include <vector>

using namespace proofline::evidence::autoloop;

int
main() {
    const Incumbent original{std::nullopt, true, 1., 1., std::nullopt};
    Measurement pair{true, true, true, true, 100., 50., 2., Interval{1.9, 2.1}};
    const Judgment first = adjudicate(original, pair);
    assert(first.pin_baseline && first.verdict == Verdict::Promote);
    const Incumbent best{100., false, 2., 2.1, 50.};
    pair.parity = false;
    assert(adjudicate(original, pair).verdict == Verdict::ParityFailure);
    assert(!adjudicate(original, pair).pin_baseline);
    pair.parity.reset();
    assert(adjudicate(best, pair).verdict == Verdict::MissingParity);
    pair.require_parity = false;
    assert(adjudicate(best, pair).verdict == Verdict::Unchecked);

    // Replayed baseline took twice as long. The nominal 4x is only 2x at the pinned rate.
    const Judgment drift =
        adjudicate(best, {true, false, true, true, 200., 50., 4., Interval{3.9, 4.1}});
    assert(drift.trusted() && drift.speedup == 2. && drift.verdict == Verdict::Retain);
    const Judgment faster_clock =
        adjudicate(best, {true, false, true, true, 80., 35., 2.3, Interval{2.11, 2.5}});
    assert(faster_clock.speedup == 2.3 && faster_clock.verdict == Verdict::Promote);
    const Baseline baseline{100., Demand{50., 100., 8.}, Bottleneck::Memory};
    const Screening policy{2, 1.02, .98, true, true};
    const std::vector<Estimate> candidates{
        {"work_only", 100., 1., {}, Demand{10., 100., 8.}},
        {"too_big", 9., 10., 5., Demand{}},
        {"unknown", 10., {}, 5., Demand{}},
        {"kernel", 20., 1., {}, {}},
        {"slow", 40., 11., {}, Demand{}},
        {"module", 25., 10., {}, Demand{}},
        {"cheap", 30., 5., {}, Demand{}},
    };
    const Shortlist list = shortlist(baseline, candidates, policy);
    assert((list.ranked == std::vector<std::size_t>{3, 5, 6}));
    assert(list.assessments[0].exclusion == Exclusion::OffBottleneck);
    assert(list.assessments[1].exclusion == Exclusion::OverBudget);
    assert(list.assessments[2].exclusion == Exclusion::UnknownMemory);
    assert(list.assessments[4].exclusion == Exclusion::Dominated);
    assert(list.assessments[5].optimal && list.assessments[5].speedup == 4.);
    assert(list.assessments[6].exclusion == Exclusion::Overflow && list.assessments[6].optimal);
    const Goal goal{.95, .9, 1.2, 3};
    assert(assess_progress(20., 10., 30., 8., 3, goal).reason == Stop::Recalibrate);
    assert(assess_progress(20., 10., 30., 10., 3, goal).reason == Stop::Efficient);
    assert(assess_progress(20., 10., 30., 11.5, 3, goal).reason == Stop::Headroom);
    assert(assess_progress(20., 10., 30., {}, 3, goal).reason == Stop::Patience);
    assert(assess_progress(20., 10., 30., {}, 0, goal).reason == Stop::Continue);
}
