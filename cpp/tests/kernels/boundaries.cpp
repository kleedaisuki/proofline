#include "proofline/kernels/boundaries.hpp"

#include <cassert>
#include <vector>

using namespace proofline::kernels;

int
main() {
    // One writer, two readers. The producer's four-byte store must be
    // counted once, and only if both readers can retain the complete value.
    std::vector<BoundaryStage<double>> stages{
        {4, 0, 8, 0, 1, 8, 0, 8, 0, 0, 0},
        {0, 4, 8, 0, 1, 8, 0, 8, 0, 0, 0},
        {0, 4, 8, 0, 1, 8, 0, 8, 1, 0, 0}
    };
    const proofline::pipeline::Edges parents{{}, {0}, {0}};
    const BoundaryBudget<double> budget{1, 4, 5, 24, 5, .5, 1};
    const auto both = allocate_handoffs<double>(stages, parents, budget);
    assert(both.saved_bytes == 12 && both.remaining_bytes == 12);
    assert(both.hidden_us == 6 && both.overlap[1] == 4 && both.overlap[2] == 2);
    assert(both.persistent_us == 18 && both.unrecovered_us == 1);
    const auto time = price_boundaries(both, BoundaryClock<double>{0, 1, 3, 1, 2});
    assert(time.graph_us == 32 && time.eager_us == 38 && time.persistent_us == 22);
    assert(time.gain_us == 10 && time.gross_us == 12 && time.gain_sign == 1);
    stages[2].read_bytes = 2;
    const auto partial = allocate_handoffs<double>(stages, parents, budget);
    assert(partial.saved_bytes == 6 && partial.hidden_us == 3);
    const auto costly = price_boundaries(partial, BoundaryClock<double>{0, 1, 3, 12, 2});
    assert(costly.gain_sign == -1);
    const auto recommendation = classify_boundaries(
        true,
        true,
        costly.gain_sign,
        costly.gross_us,
        costly.graph_us,
        costly.persistent_us,
        2.,
        10.,
        1.
    );
    assert(recommendation.regime == BoundaryClass::SyncDominated);

    // Time hidden by a dependent tile must exclude readiness already used
    // for reverse overlap. A zero-byte handoff budget leaves streaming intact.
    stages.resize(2);
    stages[0].tail_us = 4;
    stages[1] = {0, 4, 4, 0, 8, 4, 0, 8, 0, 4, 0.5};
    const auto reverse = allocate_handoffs<double>(stages, {{}, {0}}, {1, 0, 12, 12, 6, 1, 1});
    assert(reverse.stream_us == 2 && reverse.recovered_us == 2 && reverse.unrecovered_us == 2);

    // Replay a two-stage residual use case from dense input contracts.
    PersistentChain chain{};
    StageWork<double> op{};
    op.grid.family = StageFamily::Other;
    op.grid.elements = 128;
    op.storage.elements = 128;
    op.storage.output_bytes = 2;
    op.storage.origin = WeightOrigin::None;
    op.flops = 128;
    op.traffic = 512;
    chain.stages = {op, op};
    chain.ready_fraction = {0., .5};
    chain.input_output_bytes = 512;
    chain.resources =
        {{{}, {0}}, {{1024, 24}, {1024, 24}}, {}, true, false, true, 256, 2, 10000, 64};
    PersistentTarget target{};
    target.machine = {{16, 64, 16, 16, 32, 32, 32, 16, 16}, 4, 2, 2, 1e9, 1e9};
    target.limits =
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 128, 1024, 227 * 1024, 228 * 1024, true};
    target.threads = 128;
    target.clock = {0., 1., 3., .1, 1.};
    target.l2_budget_bytes = 1024;
    target.overlap_efficiency = .75;
    target.overlap_share = .5;
    target.min_tax = 2.;
    target.high_tax = 10.;
    target.min_speedup = 1.;
    const auto plan = plan_persistent_chain(chain, target);
    assert(plan.admission.feasible && plan.time.gain_sign == 1);
    assert(plan.ledger.saved_bytes == 512 && plan.pressure.registers == 26);
    assert(plan.assessment.regime == BoundaryClass::HighTax);
    chain.resources.declared_infeasible = true;
    const auto rejected = plan_persistent_chain(chain, target);
    assert(!rejected.admission.feasible && rejected.assessment.regime == BoundaryClass::Marginal);
}
