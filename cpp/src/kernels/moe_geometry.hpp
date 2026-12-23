#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <proofline/kernels/moe_search.hpp>
#include <stdexcept>

namespace proofline::kernels::moe {
using Count = nongemm::Count;

struct Population {
    Count block_m, block_n, block_k;
    nongemm::Projection grouped, padded;
    std::vector<nongemm::Projection> expert_work;
    double grouped_waste, padded_waste;
};

struct Work {
    double up_weight_bytes, down_weight_bytes, useful_flops, activation_bytes;
    std::vector<std::size_t> expert_order;
    std::vector<Population> populations;
};

MoePlan select(const MoeSearch& request, const Work& work, std::size_t top_k);

// The integer backend affects only the exact discrete geometry, never admission,
// pricing, or ranking. Fall back to the host's arbitrary-width integers if a
// shape, wave count, or product exceeds the native counting range.
template <class Integer>
Work
project(
    const MoeSearch& q,
    Integer hidden,
    Integer ffn,
    bool gated,
    const std::vector<Integer>& counts
) {
    if (!(q.machine.processors >= 1
          && q.machine.processors < 0x1p64
          && std::floor(q.machine.processors) == q.machine.processors)
        || hidden < Integer(1)
        || ffn < Integer(1))
        throw std::invalid_argument("invalid MoE machine or projection dimensions");
    const Count processors = static_cast<Count>(q.machine.processors);
    for (const auto* axis : {&q.block_m, &q.block_n, &q.block_k})
        if (axis->empty() || std::ranges::find(*axis, 0) != axis->end())
            throw std::invalid_argument("MoE tile dimensions must be positive");
    const Integer outputs = gated ? ffn * Integer(2) : ffn;
    Work work{};
    work.up_weight_bytes = (hidden * outputs).real() * q.weight_bytes;
    work.down_weight_bytes = (hidden * ffn).real() * q.weight_bytes;

    std::map<Integer, std::size_t> dictionary;
    std::vector<Integer> unique;
    Integer assigned(0);
    for (const Integer& count : counts) {
        if (count < Integer(0))
            throw std::invalid_argument("routed counts must be nonnegative");
        if (count < Integer(1))
            continue;
        assigned = assigned + count;
        const auto [loc, added] = dictionary.try_emplace(count, unique.size());
        if (added)
            unique.push_back(count);
        work.expert_order.push_back(loc->second);
    }
    if (unique.empty())
        throw std::invalid_argument("MoE requires at least one active expert");
    const auto activation = [&](const Integer& tokens) {
        return (tokens * (hidden + ffn)).real() * q.activation_bytes;
    };
    // Paired up and gate projections write one intermediate, consumed by the
    // down projection. The activation is fused into the first epilogue.
    const double active = activation(assigned);
    work.activation_bytes = active;
    const Integer core = Integer(2) * assigned * hidden;
    work.useful_flops = (core * outputs).real() + (core * ffn).real();

    for (const Count m : q.block_m) {
        Integer grouped(0);
        std::vector<Integer> per_expert;
        for (const Integer& count : unique)
            per_expert.push_back(count.ceil(m));
        for (const auto id : work.expert_order)
            grouped = grouped + per_expert[id];
        const Integer padded =
            dictionary.rbegin()->first.ceil(m) * Integer(work.expert_order.size());
        const auto waste = [&](const Integer& rows) {
            const Integer issued = rows * Integer(m);
            return 100. * (issued - assigned).ratio(issued);
        };
        const double grouped_waste = waste(grouped);
        const double padded_waste = waste(padded);
        const double padded_bytes = active * (padded * Integer(m)).ratio(assigned);
        for (const Count n : q.block_n) {
            const Integer up_columns = outputs.ceil(n);
            const Integer down_columns = hidden.ceil(n);
            for (const Count k : q.block_k) {
                const Integer tile = Integer(2) * Integer(m) * Integer(n) * Integer(k);
                const Integer up_work = tile * hidden.ceil(k);
                const Integer down_work = tile * ffn.ceil(k);
                const auto projection = [&](const Integer& rows, double bytes) {
                    const Integer up = rows * up_columns;
                    const Integer down = rows * down_columns;
                    return nongemm::Projection{
                        (up * up_work).real(),
                        (down * down_work).real(),
                        (up.ceil(processors) * Integer(processors) * up_work).real(),
                        (down.ceil(processors) * Integer(processors) * down_work).real(),
                        bytes
                    };
                };
                Population population{
                    m,
                    n,
                    k,
                    projection(grouped, active),
                    projection(padded, padded_bytes),
                    {},
                    grouped_waste,
                    padded_waste
                };
                population.expert_work.reserve(unique.size());
                for (std::size_t id = 0; id < unique.size(); ++id)
                    population.expert_work.push_back(
                        projection(per_expert[id], activation(unique[id]))
                    );
                work.populations.push_back(std::move(population));
            }
        }
    }
    return work;
}
} // namespace proofline::kernels::moe
