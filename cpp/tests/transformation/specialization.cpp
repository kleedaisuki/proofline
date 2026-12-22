#include "proofline/transformation/specialization.hpp"
#include "proofline/resources/catalog.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>

int
main() {
    using namespace proofline::transformation;
    using proofline::kernels::KernelSpec;
    const std::array kernels{
        KernelSpec{"pointwise", "triton", "fp32", "exact", {"add", "relu", "mul"}}
    };
    const std::array scenarios{
        Scenario{{128}, 60, 12, 5},
        Scenario{{512}, 25, 30, 14},
        Scenario{{2048}, 10, 100, 70},
        Scenario{{17}, 5, 50, 90},
    };
    DispatchPolicy policy{Specialize::Hybrid, true, 1.e12, 1., 0.5};
    const Portfolio profile = plan_specializations(kernels, scenarios, policy).front();
    assert(profile.reason.empty() && profile.adaptive);
    assert(profile.variants.size() == 4 && profile.variants.back().shape.empty());
    assert(
        profile.excluded_shapes.size() == 1 && profile.excluded_shapes.front() == InputShape{17}
    );
    assert(std::abs(*profile.baseline_us - 27.2) < 1.e-10);
    assert(std::abs(*profile.expected_us - 16.5) < 1.e-10);
    const Portfolio unsupported = plan_specializations(
                                      kernels,
                                      scenarios,
                                      policy,
                                      &proofline::resources::builtin_target("mi300x")
    )
                                      .front();
    assert(!unsupported.reason.empty() && unsupported.variants.empty());
    assert(unsupported.expected_us == profile.baseline_us);

    // Prioritize 60% * 7us over 10% * 30us. Split observations of the same
    // shape have a single guard, even when individual samples disagree.
    policy.max_variants = 1;
    policy.dynamic = false;
    policy.mode = Specialize::Aot;
    policy.setup_us = 100;
    policy.reuse = 100;
    const std::array duplicates{
        Scenario{{128}, 10, 10, 18},
        Scenario{{512}, 10, 100, 70},
        Scenario{{128}, 80, 10, 5},
    };
    const Portfolio limited = plan_specializations(kernels, duplicates, policy).front();
    assert(!limited.adaptive && limited.variants.size() == 1);
    assert(limited.variants.front().shape == InputShape{128});
    assert(std::abs(*limited.expected_us - 17.3) < 1.e-10);
    policy.dispatch_us = 3;
    const Portfolio reference = plan_specializations(kernels, duplicates, policy).front();
    assert(!reference.reason.empty() && reference.variants.empty());
    assert(reference.expected_us == reference.baseline_us);

    policy.mode = Specialize::Jit;
    assert(plan_specializations(kernels, {}, policy).front().variants.empty());
    policy.dynamic = true;
    const Portfolio dynamic = plan_specializations(kernels, {}, policy).front();
    assert(dynamic.variants.size() == 1 && dynamic.variants.front().shape.empty());
    assert(dynamic.adaptive && !dynamic.baseline_us && !dynamic.expected_us);
    const std::array invalid{Scenario{{32}, -1, 1, 2}};
    try {
        (void)plan_specializations(kernels, invalid, policy);
        assert(false);
    } catch (const std::invalid_argument&) {}
}
