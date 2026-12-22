#include "proofline/performance/analysis.hpp"

#include <array>
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline;
    // A resource adapter and a native client use the same physical profile.
    resources::Device device;
    device.channels["F"] = 1000;
    device.bandwidth = 2000;
    device.eager_seconds = 0.125;
    device.cache_capacity = 512;
    device.cache_bandwidth = 4000;
    const resources::ResourceProfile profile(device, {});
    const graph::Machine machine = performance::dag_target(profile, "bf16");
    const std::vector<graph::Node> nodes{{0, {.work = 2000., .traffic = 400.}, {}}};
    const graph::Plan plan(nodes, {200., 0., 200.});
    const std::array targets{machine, graph::Machine{1e6, 200., 0., 0.}, machine};
    const auto rows = performance::sweep(plan, targets, graph::Phase::Forward, 1.01);
    assert(rows.size() == 3 && rows[0].binding == "compute" && rows[1].binding == "memory");
    assert(rows[0].estimate.floor == 2. && rows[2].maximum_throughput == .5);
    assert(rows[0].estimate.forward_eager == 2.125);

    const graph::Plan empty({}, {});
    const auto zero = performance::analyze(empty, machine, graph::Phase::Forward, 1.01);
    assert(std::isinf(zero.stage_throughput) && zero.backward_to_forward_work == 0.);

    // Labeling a near tie changes the explanation, never the numerical bound.
    const std::vector<graph::Node> tiled{{0, {.traffic = 400., .tiled_traffic = 402.}, {}}};
    const graph::Plan marginal(tiled, {200., 0., 200.});
    const auto strict = performance::analyze(marginal, machine, graph::Phase::Forward, 1.);
    const auto relaxed = performance::analyze(marginal, machine, graph::Phase::Forward, 1.01);
    assert(strict.binding == "sram_io" && relaxed.binding == "memory");
    assert(strict.estimate.floor == relaxed.estimate.floor);

    const stages::Policy policy{2., 2., .9};
    const stages::Machine target = performance::stage_target(profile, "bf16");
    const stages::Trace slow{.costs = {{2000, 400}}, .kernels = 2};
    const stages::Trace fast{.costs = {{1000, 400}}, .kernels = 1};
    const stages::Trace prefix{.costs = {{50, 40}}, .kernels = 1};
    const std::array inputs{
        performance::CheckInput{prefix, target, "aborted"},
        performance::CheckInput{slow, target},
        performance::CheckInput{fast, target},
        performance::CheckInput{fast, target}
    };
    const auto checks = performance::check_models(inputs, policy);
    assert(checks[0].index == 2 && checks[1].index == 3 && checks[2].index == 1);
    assert(checks[2].relative_to_best == 2. && checks[2].result.fusion_gain == 1.125);
    assert(checks[3].index == 0 && !checks[3].relative_to_best);
    assert(checks[3].result.trace_error == "aborted");
    assert(performance::check_models({}, policy).empty());
    const auto diagnostics =
        performance::check_targets(prefix, std::array{target, target}, policy, "aborted");
    assert(diagnostics.size() == 2 && !diagnostics[0].complete() && !diagnostics[1].complete());
}
