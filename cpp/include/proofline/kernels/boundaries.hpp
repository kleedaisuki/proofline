#pragma once

#include <proofline/graph.hpp>
#include <proofline/kernels/resource_wall.hpp>
#include <proofline/kernels/stage_demands.hpp>
#include <proofline/pipeline.hpp>

#include <cmath>
#include <span>
#include <utility>

// Inter-kernel accounting. The same ledger accepts native floating point,
// multiprecision rational or an adapter-supplied exact ordered field.
namespace proofline::kernels {
template <class Quantity>
struct BoundaryStage {
    Quantity output_bytes, read_bytes, traffic_bytes, tile_minimum_bytes;
    Quantity compute_us, memory_us, tiled_us, active_us, tail_us, weight_us;
    // Fraction of this stage ready before the preceding stage completes.
    Quantity ready_fraction;
};

template <class Quantity>
struct BoundaryBudget {
    Quantity us_per_byte, l2_bytes, minimum_bytes, stage_bytes;
    Quantity active_floor_us, overlap_efficiency, overlap_share;
};

template <class Quantity>
struct Handoff {
    std::size_t producer, consumer;
    Quantity l2_us, stream_us;
};

template <class Quantity>
struct BoundaryLedger {
    pipeline::Edges parents;
    Quantity sequential_us, persistent_us, hidden_us, l2_us, stream_us;
    Quantity saved_bytes, remaining_bytes;
    Quantity observed_us, recovered_us, unrecovered_us;
    std::vector<Quantity> overlap, recovery;
    std::vector<Handoff<Quantity>> handoffs;
};

template <class Quantity>
struct BoundaryClock {
    Quantity floor_us, graph_us, eager_us, atomic_us, drain_us;
};

template <class Quantity>
struct BoundaryTimes {
    Quantity graph_us, eager_us, persistent_us, gain_us, gross_us;
    int gain_sign;
};

enum class BoundaryClass {
    Unsupported,
    ResourcePressure,
    SyncDominated,
    Marginal,
    HighTax,
    ModerateTax
};

struct BoundaryAssessment {
    BoundaryClass regime;
    double tax_pct;
};

[[nodiscard]] BoundaryAssessment classify_boundaries(
    bool supported,
    bool resident,
    int gain_sign,
    double gross_us,
    double graph_us,
    std::optional<double> persistent_us,
    double min_tax,
    double high_tax,
    double min_speedup
);

// The cost projection deliberately omits register, tile and readiness facts:
// these must not change the graph's compulsory byte floor.
template <class Q>
struct BoundaryFloor {
    Q minimum_bytes, stage_bytes, active_us;
};

template <class Q>
[[nodiscard]] BoundaryFloor<Q>
boundary_floor(
    std::span<const Q> work,
    std::span<const Q> traffic,
    std::span<const Q> tiled,
    const Q& input_output,
    const Q& parameters,
    const Q& us_per_flop,
    const Q& us_per_byte
) {
    if (traffic.size() != work.size() || tiled.size() != work.size())
        throw std::invalid_argument("Boundary traffic and work counts differ");
    const Q zero = input_output - input_output;
    Q flops = zero, bytes = zero, spill = zero, excess = zero;
    for (std::size_t i = 0; i < work.size(); ++i) {
        flops = flops + work[i];
        bytes = bytes + traffic[i];
        if (traffic[i] < tiled[i]) {
            excess = excess + (tiled[i] - traffic[i]);
            spill = std::max(spill, tiled[i]);
        }
    }
    const Q minimum =
        graph::forward_traffic(input_output, parameters, bytes, excess, spill).minimum;
    return {
        minimum,
        std::max(minimum, bytes + excess),
        std::max(flops * us_per_flop, minimum * us_per_byte)
    };
}

namespace handoff {
template <class Q>
struct Balance {
    Q store, eligible, load, compute, memory, reducible, allowance;
    Q reduction, consumer, reverse;
};

template <class Q>
struct Edge {
    std::size_t producer, consumer;
    Q l2, stream;
};
} // namespace handoff

// Graph order defines arrival order; a consumer prefers its adjacent producer,
// then the remaining predecessors in stage order. Byte grants are independent
// of efficiency. Only time credits are scaled by the overlap estimate.
template <class Q>
[[nodiscard]] BoundaryLedger<Q>
allocate_handoffs(
    std::span<const BoundaryStage<Q>> stages,
    pipeline::Edges parents,
    const BoundaryBudget<Q>& budget
) {
    using handoff::Balance;
    using handoff::Edge;
    using pipeline::Stage;
    const Stage count = stages.size();
    if (count != parents.size())
        throw std::invalid_argument("Boundary demands and parent rows differ");
    const Q zero = budget.us_per_byte - budget.us_per_byte;
    if (!(zero < budget.us_per_byte))
        throw std::invalid_argument("Boundary transfer cost must be positive");
    const auto positive = [&](const Q& value) { return std::max(zero, value); };
    const Q ceiling = positive(budget.stage_bytes - budget.minimum_bytes);
    Q remaining = ceiling;
    Q active = zero, observed = zero, unit_l2 = zero, unit_stream = zero;
    std::vector<Balance<Q>> balances;
    std::vector<Edge<Q>> edges;
    std::vector<Q> outputs, reads;
    // first[i] identifies the earliest consumer edge, if any. Watch every
    // consumer: a producer can save its store only after *all* reloads fit.
    std::vector<Stage> first(count), users(count), reloaded(count);
    balances.reserve(count);
    outputs.reserve(count);
    reads.reserve(count);
    for (Stage i = 0; i < count; ++i) {
        const auto& s = stages[i];
        const Q eligible = positive(s.traffic_bytes - s.tile_minimum_bytes);
        outputs.push_back(s.output_bytes);
        reads.push_back(std::min(eligible, s.read_bytes));
        balances.push_back(
            {s.output_bytes,
             eligible,
             s.weight_us,
             positive(s.compute_us - s.memory_us),
             positive(s.memory_us - s.compute_us),
             positive(s.memory_us - std::max(s.compute_us, s.tiled_us)),
             budget.overlap_share * s.active_us,
             zero,
             zero,
             zero}
        );
        active = active + s.active_us;
        observed = observed + s.tail_us;
        auto& dependencies = parents[i];
        std::sort(dependencies.begin(), dependencies.end());
        if (!dependencies.empty() && dependencies.back() == i - 1)
            std::rotate(dependencies.begin(), dependencies.end() - 1, dependencies.end());
        for (const Stage p : dependencies) {
            if (p >= i)
                throw std::invalid_argument("Boundary edge must point forward");
            if (users[p]++ == 0)
                first[p] = edges.size();
            edges.push_back({p, i, zero, zero});
        }
    }
    const auto debit_l2 = [&](Stage owner, Edge<Q>& edge, const Q& bytes) {
        auto& balance = balances[owner];
        Q& allowance = balances[edge.consumer].allowance;
        const Q time =
            std::min({bytes * budget.us_per_byte, balance.reducible, balance.memory, allowance});
        balance.eligible = positive(balance.eligible - bytes);
        remaining = positive(remaining - bytes);
        balance.reducible = positive(balance.reducible - time);
        balance.memory = positive(balance.memory - time);
        allowance = positive(allowance - time);
        balance.reduction = balance.reduction + time;
        unit_l2 = unit_l2 + time;
        edge.l2 = edge.l2 + time;
    };
    // Grants preserve the input visit order; join them in a single pass.
    Stage cursor = 0;
    for (const auto& [p, i, bytes] :
         pipeline::allocate(parents, outputs, std::move(reads), budget.l2_bytes, remaining)) {
        while (edges[cursor].consumer != i || edges[cursor].producer != p)
            ++cursor;
        debit_l2(i, edges[cursor], bytes);
        if (!(bytes < outputs[p]))
            ++reloaded[p];
    }
    for (Stage p = 0; p < count; ++p) {
        if (!users[p] || reloaded[p] != users[p])
            continue;
        auto& parent = balances[p];
        const Q store = std::min({parent.store, parent.eligible, remaining});
        if (zero < store) {
            parent.store = positive(parent.store - store);
            debit_l2(p, edges[first[p]], store);
        }
    }

    // True store/load overlap is limited by the shorter remaining operation.
    // Forward and reverse grants share the same two balances and consumer cap.
    for (auto& edge : edges) {
        const Stage p = edge.producer, i = edge.consumer;
        auto& parent = balances[p];
        auto& child = balances[i];
        const auto grant = [&](Balance<Q>& compute, Balance<Q>& memory, const Q& capacity) {
            const Q time = std::min(
                {capacity,
                 memory.memory,
                 parent.store * budget.us_per_byte,
                 child.load,
                 child.allowance}
            );
            if (zero < time) {
                compute.compute = positive(compute.compute - time);
                memory.memory = positive(memory.memory - time);
                child.load = positive(child.load - time);
                parent.store = positive(parent.store - time / budget.us_per_byte);
                child.allowance = positive(child.allowance - time);
                child.reduction = child.reduction + time;
                unit_stream = unit_stream + time;
                edge.stream = edge.stream + time;
            }
            return time;
        };
        if (zero < child.load && zero < parent.store && zero < child.allowance) {
            grant(parent, child, parent.compute);
            if (p + 1 == i && zero < stages[i].ready_fraction)
                child.reverse = grant(child, parent, child.compute * stages[i].ready_fraction);
        }
        child.consumer = child.consumer + (edge.l2 + edge.stream);
    }
    const Q sequential = std::max(active, budget.active_floor_us);
    const Q possible = positive(sequential - budget.active_floor_us);
    const Q unit = unit_l2 + unit_stream;
    const Q raw = unit * budget.overlap_efficiency;
    const Q scale = possible < raw && zero < raw ? budget.overlap_efficiency * (possible / raw)
                                                 : budget.overlap_efficiency;
    const Q hidden = std::min(raw, possible);
    const Q saved = positive(ceiling - remaining);
    BoundaryLedger<Q> out{
        std::move(parents),
        sequential,
        std::max(budget.active_floor_us, sequential - hidden),
        hidden,
        unit_l2 * scale,
        unit_stream * scale,
        saved,
        std::max(budget.minimum_bytes, budget.stage_bytes - saved),
        observed,
        zero,
        zero,
        std::vector<Q>(count, zero),
        std::vector<Q>(count, zero),
        {}
    };
    for (const auto& edge : edges) {
        if (zero < scale && (zero < edge.l2 || zero < edge.stream))
            out.handoffs.push_back(
                {edge.producer, edge.consumer, edge.l2 * scale, edge.stream * scale}
            );
    }
    // A dependent tail may hide only work already ready, net of reverse
    // overlap previously charged to the same consumer.
    for (Stage i = 0; i < count; ++i) {
        out.overlap[i] = balances[i].consumer * scale;
        if (!i || !(zero < stages[i - 1].tail_us))
            continue;
        const Q reduction = balances[i].reduction * scale;
        Q ready = positive(stages[i].active_us - reduction);
        if (!out.parents[i].empty() && out.parents[i].front() == i - 1) {
            const Q reverse = balances[i].reverse * scale;
            const Q before = positive(stages[i].active_us - positive(reduction - reverse));
            ready = std::min(ready, positive(before * stages[i].ready_fraction - reverse));
        }
        out.recovery[i - 1] = std::min(ready, stages[i - 1].tail_us);
        out.recovered_us = out.recovered_us + out.recovery[i - 1];
    }
    for (Stage i = 0; i < count; ++i)
        out.unrecovered_us = out.unrecovered_us + positive(stages[i].tail_us - out.recovery[i]);
    return out;
}

// Multiplication by a stage count is a separate operation for callers using
// arbitrary-precision fields whose values retain their own storage.
template <class Q, class Scale>
[[nodiscard]] BoundaryTimes<Q>
price_boundaries(const BoundaryLedger<Q>& ledger, const BoundaryClock<Q>& clock, Scale times) {
    const std::size_t n = ledger.parents.size();
    const auto dependent = static_cast<std::size_t>(
        std::count_if(ledger.parents.begin(), ledger.parents.end(), [](const auto& row) {
            return !row.empty();
        })
    );
    const Q drain = times(clock.drain_us, dependent);
    const Q sequential = ledger.sequential_us + ledger.observed_us + drain;
    const Q graph = std::max(clock.floor_us, sequential + times(clock.graph_us, n));
    const Q eager = std::max(clock.floor_us, sequential + times(clock.eager_us, n));
    const Q persistent = std::max(
        clock.floor_us,
        ledger.persistent_us
            + times(clock.graph_us, std::min<std::size_t>(n, 1))
            + times(clock.atomic_us, dependent)
            + ledger.unrecovered_us
    );
    const Q gross =
        times(clock.graph_us, n ? n - 1 : 0) + drain + ledger.recovered_us + ledger.hidden_us;
    // Preserve cancellation-sensitive differences whenever the supplied
    // arithmetic is exact, even if both reported wall times round identically.
    return {
        graph,
        eager,
        persistent,
        graph - persistent,
        gross,
        graph < persistent   ? -1
        : persistent < graph ? 1
                             : 0
    };
}

template <class Q>
[[nodiscard]] BoundaryTimes<Q>
price_boundaries(const BoundaryLedger<Q>& ledger, const BoundaryClock<Q>& clock) {
    return price_boundaries(ledger, clock, [](const Q& amount, std::size_t count) {
        return amount * static_cast<Q>(count);
    });
}

// Native application boundary for a multi-stage chain. The graph supplies
// materialized work, a readiness contract and a single stage-identity map.
struct PersistentChain {
    std::vector<StageWork<double>> stages;
    std::vector<double> ready_fraction;
    ResourceRequest<double> resources;
    double input_output_bytes, parameter_bytes;
};

struct PersistentTarget {
    StageMachine<double> machine;
    occupancy::Limits limits;
    occupancy::Count threads;
    BoundaryClock<double> clock;
    double l2_budget_bytes, overlap_efficiency, overlap_share;
    double min_tax, high_tax, min_speedup;
};

struct PersistentPlan {
    BoundaryLedger<double> ledger;
    BoundaryTimes<double> time;
    ResourceWall<double> pressure;
    ResourceAdmission admission;
    BoundaryAssessment assessment;
};

[[nodiscard]] PersistentPlan plan_persistent_chain(const PersistentChain&, const PersistentTarget&);
} // namespace proofline::kernels
