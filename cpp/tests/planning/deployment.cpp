#include "proofline/planning/deployment.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline::planning::deployment;
    using namespace proofline::inference;
    const Mixer mixer{5, 1, 3, 65, 0, 128, 8, 2, 16, 16, 32, 64, 40960, 1, 64, 1024};
    const FeedForward ff{3, 384, 256, 256, 2, 8, 2, 1};
    const Architecture model{mixer, ff, {1024, 0, 0, 0, false, false}};
    const Coefficients coeff{5, 6, 6, 6, 6, 4, 32, 128};
    const Policy policy{{1}, 1.5, 7, 0.99, 0.85, 12.5, 56, 200, 3.5, 12, 1.03, true, true};
    const Scenario workload{1024, 128, 0.34, 1000, 50, Routing::Independent};
    const Study study{model, coeff, workload, policy};
    const Offer machine{{30e12, 1e12, 800e9, 0.3e-6}, {1, 2, 2, 1, 0, true}, 4, 2e8, 200, 3};
    Offer compressed = machine;
    compressed.precision.kv_bytes = 1;
    Offer cheap = machine;
    cheap.hourly_usd = 1;
    Offer unknown = machine;
    unknown.hourly_usd = 0;
    Offer small = machine;
    small.usable_bytes = 512;
    small.devices = 1;
    const Recommendation result = study.fit(
        machine,
        std::array{machine, compressed},
        std::array{machine, unknown, cheap, cheap, small}
    );
    assert(result.primary.meets_slo());
    assert(result.primary.degree == 1 && result.primary.replicas == 4);
    assert(result.primary.grid.back().latency.batch == result.primary.max_batch);
    assert(result.sweep[1].max_batch > result.sweep[0].max_batch);
    assert(
        result.sweep[0].objective.tokens_per_second == result.primary.objective.tokens_per_second
    );
    assert(result.primary.disaggregated);
    assert(!result.evaluate_expert_offload);
    assert(study.fit(small, {}, {}).evaluate_expert_offload);
    // Duplicate offers retain request order; a missing price never wins by
    // pretending the device is free. Failed capacity ranks after all feasible.
    const std::array<std::size_t, 5> order{2, 3, 0, 1, 4};
    for (std::size_t i = 0; i < order.size(); ++i)
        assert(result.economics[i].offer == order[i]);
    assert(!result.economics.back().outcome.fits_vram);
    assert(result.economics.back().outcome.mode == Mode::Infeasible);
    const Split& split = *result.primary.disaggregated;
    const double pre = 1e3 / split.decode.ttft_ms;
    const double decode = split.decode.batch * 1e3 / split.decode.pure_tpot_ms / workload.generated;
    for (Count i = 1; i < machine.devices; ++i) {
        const double capacity =
            std::min(i * pre, (machine.devices - i) * decode) * workload.generated;
        assert(split.output.tokens_per_second + 0.1 >= capacity);
    }
    const Scenario prefill{1024, 0, 0.34, 1000, 0, Routing::Independent};
    const Outcome prompt = Study{model, coeff, prefill, policy}.assess(machine);
    assert(prompt.mode == Mode::Prefill && !prompt.disaggregated);
    assert(prompt.colocated && prompt.colocated->output.tokens_per_second == 0);
    const BatchPoint& point = prompt.colocated->latency;
    assert(prompt.objective.tokens_per_second == point.batch * 4 * 1024 * 1e3 / point.ttft_ms);
    const Scenario impossible{1024, 0, 0.34, 0, 0, Routing::Independent};
    const Outcome late = Study{model, coeff, impossible, policy}.assess(machine);
    assert(late.fits_vram && !late.meets_slo() && !late.grid.empty());
}
