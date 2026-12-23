#include "proofline/kernels/dispatch.hpp"

#include <array>
#include <cassert>
#include <cmath>

using namespace proofline::kernels;

int
main() {
    const LaunchTarget target{8, 2, 1, 160, 255, true, true};
    const LaunchPolicy policy{18, 4, 0.25, 0.45, 1.8, 0.4, 1.2, 0.22, 20, 15, 1.25};
    LaunchRequest request{1, 8};
    const LaunchPlan plan = plan_launch(target, policy, request);
    assert(plan.recommended().regime == Regime::Pdl);
    assert(plan.recommended().wall_us == 16.3);
    assert(plan.launch_dominates && plan.priority == Priority::Launch);
    request.host_sync = true;
    request.persistent_eligible = true;
    request.shared_kib = 161;
    const auto constrained = plan_launch(target, policy, request);
    assert(constrained.regimes[5].barrier == Barrier::SharedLimit);
    assert(constrained.regimes[3].barrier == Barrier::HostSync);
    assert(constrained.recommended().regime == Regime::Aot);
    request.shared_kib = 160;
    assert(plan_launch(target, policy, request).recommended().regime == Regime::Persistent);
    request.count = 1;
    assert(plan_launch(target, policy, request).regimes[5].barrier == Barrier::SingleKernel);

    const LaunchHost replay{false, 0.1, {}, 1, 0, true, true, 0.5};
    const LaunchHost aot{false, 0.2, 0.12, 1, 2.5, false, false, 0};
    const LaunchBackend gpu{1, 1, {}, false};
    const LaunchBackend cpu{1, 1, {}, true};
    const std::array<LaunchStack, 4> options{
        {{replay, cpu}, {aot, gpu}, {replay, gpu}, {aot, gpu}}
    };
    StackRequest batch{4, 5, true, true, 0, 0, 100, 100, 10, 10};
    StackComparison stacks = compare_stacks(target, batch, gpu, options);
    assert(stacks.winner == 2 && stacks.ranked[0].timing.wall == 26);
    assert(stacks.ranked[1].source == 1 && stacks.ranked[2].source == 3);
    assert(stacks.ranked[3].barrier == StackBarrier::StaticGpu);
    batch.static_shapes = false;
    assert(compare_stacks(target, batch, gpu, options).winner == 1);
    assert(!compare_stacks(target, batch, gpu, std::span(options).first(1)).winner);
    assert(!compare_stacks(target, batch, gpu, {}).winner);
}
