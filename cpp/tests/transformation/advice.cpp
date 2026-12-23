#include "proofline/transformation/advice.hpp"

#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline;
    using namespace proofline::transformation::advice;

    const Policy policy{
        {16, 64, 128, 64, 128, 2048, 0.0001, 0.5, 0.2, 0.05, 0.5},
        0.2,
        0.25,
        3,
        0.25,
        64,
        0.5,
        4,
        2,
        0.5,
        128
    };
    stages::Trace trace{.costs = {{1e6, 10000}}, .unfused_bytes = 30000, .kernels = 3};
    const stages::Machine machine{1e12, 1e10, 1.e-6, 5.e-6, 0., 0.};
    const stages::Policy stage_policy{2., 2., .8};
    performance::TraceCheck captured = performance::check(trace, machine, stage_policy);
    Observations facts;
    facts.kernels = trace.kernels;
    facts.projections = {
        {1, 64, 6400., 1e6, Shape{32, 128, 128, 1}},
        {2, 64, 6400., 1e6, Shape{32, 128, 128, 1}},
        {3, {}, 6400., 1e6, Shape{32, 128, 128, 1}},
    };
    facts.panels = {{4, 5, 16}, {5, 0, {}}};
    facts.scatters = {{2., 100.}, {6., 1e5}};
    Changes costs;
    costs.attention_groups = 1;
    costs.attention_mb = 0.1;
    costs.algebraic_ops = 2;
    const graph::Estimate canonical{.stages = 1.e-6};
    const std::array<double, 2> gradients{3., 2.};
    const Request request{
        captured,
        facts,
        costs,
        canonical,
        {1e12, 1e10, 1.e-6, 5.e-6},
        128,
        true,
        gradients,
        1000.
    };
    const Advice advice = recommend(request, policy);
    assert(advice.denominator_us == 1000. && advice.spill_bytes > 19999.);
    assert(advice.siblings.size() == 1 && advice.siblings[0].nodes.size() == 2);
    assert(advice.starved.size() == 1 && advice.starved[0].node == 3 && !advice.starved[0].best);
    assert(advice.small_panels == 1 && advice.scatters == 1 && advice.max_fan_in == 6.);
    assert(advice.ranked.size() == 9);
    for (std::size_t i = 1; i < advice.ranked.size(); ++i)
        assert(advice.ranked[i - 1].saved_us >= advice.ranked[i].saved_us);
    captured.trace_error = "incomplete";
    try {
        (void)recommend(request, policy);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("diagnostics cannot authorize a recommendation");
}
