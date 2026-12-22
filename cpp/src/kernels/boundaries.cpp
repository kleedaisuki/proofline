#include "proofline/kernels/boundaries.hpp"

namespace proofline::kernels {
BoundaryAssessment
classify_boundaries(
    bool supported,
    bool resident,
    int sign,
    double gross,
    double graph,
    std::optional<double> persistent,
    double min_tax,
    double high_tax,
    double min_speedup
) {
    const double tax = graph > 0 ? std::min(100., gross / graph * 100.) : 0.;
    const double ratio = persistent && *persistent > 0 ? graph / *persistent : 0.;
    if (!supported)
        return {BoundaryClass::Unsupported, tax};
    if (!resident)
        return {BoundaryClass::ResourcePressure, tax};
    if (sign <= 0)
        return {BoundaryClass::SyncDominated, tax};
    if (!persistent
        || !(*persistent > 0)
        || !std::isfinite(ratio)
        || tax < min_tax
        || ratio < min_speedup)
        return {BoundaryClass::Marginal, tax};
    return {tax >= high_tax ? BoundaryClass::HighTax : BoundaryClass::ModerateTax, tax};
}

PersistentPlan
plan_persistent_chain(const PersistentChain& chain, const PersistentTarget& target) {
    const auto& machine = target.machine;
    const auto n = chain.stages.size();
    if (n < 2
        || chain.ready_fraction.size() != n
        || chain.resources.parents.size() != n
        || chain.resources.stages.size() != n)
        throw std::invalid_argument(
            "Persistent analysis requires at least two stages with matching readiness and resource "
            "counts"
        );
    const auto demands = prepare_stages(machine, chain.stages);
    std::vector<double> work, traffic, tiled;
    std::vector<BoundaryStage<double>> stages;
    pipeline::Edges parents;
    work.reserve(n);
    traffic.reserve(n);
    tiled.reserve(n);
    stages.reserve(n);
    parents.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& demand = demands[i];
        const auto& input = chain.stages[i];
        work.push_back(input.flops);
        traffic.push_back(input.traffic);
        tiled.push_back(input.tiled_traffic);
        stages.push_back(
            {demand.output_bytes,
             demand.consumer_read_bytes,
             input.traffic,
             input.tiled_traffic,
             demand.compute_us,
             demand.memory_us,
             demand.tiled_us,
             demand.active_us,
             demand.tail_us,
             demand.load_us,
             chain.ready_fraction[i]}
        );
        const auto& row = chain.resources.parents[i];
        parents.emplace_back(row.begin(), row.end());
    }
    const double us_per_byte = 1e6 / machine.bytes_per_second;
    const auto floor = boundary_floor<double>(
        work,
        traffic,
        tiled,
        chain.input_output_bytes,
        chain.parameter_bytes,
        1e6 / machine.flops_per_second,
        us_per_byte
    );
    auto ledger = allocate_handoffs<double>(
        stages,
        std::move(parents),
        {us_per_byte,
         target.l2_budget_bytes,
         floor.minimum_bytes,
         floor.stage_bytes,
         floor.active_us,
         target.overlap_efficiency,
         target.overlap_share}
    );
    auto clock = target.clock;
    clock.floor_us = std::max(clock.floor_us, floor.active_us);
    const auto time = price_boundaries(ledger, clock);
    const auto wall = assess_wall(chain.resources, 0.);
    const auto admission = admit_wall(wall, target.limits, target.threads, time.gain_sign);
    const auto assessment = classify_boundaries(
        chain.resources.supported,
        admission.resident_ctas > 0,
        time.gain_sign,
        time.gross_us,
        time.graph_us,
        admission.feasible ? std::optional<double>{time.persistent_us} : std::nullopt,
        target.min_tax,
        target.high_tax,
        target.min_speedup
    );
    return {std::move(ledger), time, wall, admission, assessment};
}
} // namespace proofline::kernels
