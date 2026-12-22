#pragma once

#include "proofline/foundation/contraction.hpp"
#include "proofline/occupancy.hpp"
#include <cmath>

#include <algorithm>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>

namespace proofline::kernels {

// Sizes are bytes. A missing set of operations records unknown coverage,
// distinct from a measured kernel occupying zero bytes.
template <class Quantity>
struct Footprint {
    Quantity bytes, registers;
};

template <class Quantity>
struct KernelClaim {
    std::optional<Quantity> bytes, registers;
    fusion::Group stages;
    bool infeasible, invalid_bytes;
};

template <class Quantity>
struct ResourceRequest {
    std::vector<fusion::Group> parents;
    std::vector<Footprint<Quantity>> stages;
    std::vector<KernelClaim<Quantity>> claims;
    bool allow_substitution, declared_infeasible, supported;
    Quantity scheduler_bytes, register_tax, byte_limit, register_limit;
};

enum class MemoryBasis { fused, verified, supplemented, partial, heuristic };

template <class Quantity>
struct ResourceWall {
    Quantity bytes, stage_registers, registers;
    std::optional<Quantity> dual_bytes;
    std::optional<bool> dual_fits;
    MemoryBasis basis;
    bool memory_fits, registers_fit, infeasible_claim, verified;
};

struct ResourceAdmission {
    occupancy::Count resident_ctas;
    double occupancy_pct;
    bool feasible;
};

// Admission converts quantities only after the budget check. A host may
// supply exact ceiling to preserve fractional-byte limits above FP precision.
template <class Q, class Ceiling>
[[nodiscard]] ResourceAdmission
admit_wall(
    const ResourceWall<Q>& wall,
    const occupancy::Limits& limits,
    occupancy::Count threads,
    int gain_sign,
    Ceiling ceil_count
) {
    if (!wall.memory_fits || !wall.registers_fit || !limits.supported)
        return {};
    const occupancy::Request request{
        ceil_count(wall.registers),
        std::min(threads, limits.max_threads),
        static_cast<double>(ceil_count(wall.bytes))
    };
    const occupancy::Result resident = occupancy::evaluate(limits, request);
    return {
        resident.resident_ctas,
        resident.occupancy_pct,
        resident.resident_ctas > 0 && !wall.infeasible_claim && gain_sign > 0
    };
}

template <class Q>
[[nodiscard]] ResourceAdmission
admit_wall(
    const ResourceWall<Q>& wall,
    const occupancy::Limits& limits,
    occupancy::Count threads,
    int gain_sign
) {
    return admit_wall(wall, limits, threads, gain_sign, [](const Q& number) {
        const long double amount = std::ceil(static_cast<long double>(number));
        if (!(amount >= 0 && amount < 0x1p63L))
            throw std::invalid_argument("resource count exceeds occupancy range");
        return static_cast<occupancy::Count>(amount);
    });
}

namespace resource_detail {
// The groups are ordered by descending footprint. For each group, only the
// first disjoint partner can maximize the sum. Return all such pairs without
// a quadratic bitmap or a Python-object comparison in the inner loop.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>>
partners(const std::vector<fusion::Group>& groups);
} // namespace resource_detail

// Quantity supports exact ordered addition. Keeping pressure in those units
// avoids accepting a claim one fraction of a byte above an integer limit.
template <class Q>
[[nodiscard]] ResourceWall<Q>
assess_wall(const ResourceRequest<Q>& request, const Q& zero) {
    using Group = fusion::Group;
    const auto& stages = request.stages;
    const auto& claims = request.claims;
    const auto n = stages.size();
    if (request.parents.size() != n)
        throw std::invalid_argument("missing resource stage edges");
    std::vector<bool> covered(n, false);
    std::vector<Group> groups;
    bool unique = true, complete_claims = true, invalid_bytes = false,
         infeasible = request.declared_infeasible;
    Q peak = zero, second = zero, registers = zero;
    const auto observe = [&](const Q& bytes) {
        if (peak < bytes) {
            second = peak;
            peak = bytes;
        } else {
            second = std::max(second, bytes);
        }
    };
    std::vector<std::pair<Q, Group>> pool;
    for (const KernelClaim<Q>& claim : claims) {
        invalid_bytes |= claim.invalid_bytes;
        infeasible |= claim.infeasible || claim.invalid_bytes;
        complete_claims &= claim.bytes.has_value() && claim.registers.has_value();
        Group ids = claim.stages;
        std::sort(ids.begin(), ids.end());
        unique &= !ids.empty() && std::adjacent_find(ids.begin(), ids.end()) == ids.end();
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        for (const fusion::Id id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= n)
                throw std::invalid_argument("unknown resource stage");
            if (covered[id])
                unique = false;
            if (claim.bytes)
                covered[id] = true;
        }
        if (claim.registers)
            registers = std::max(registers, *claim.registers);
        if (claim.bytes) {
            observe(*claim.bytes);
            pool.emplace_back(*claim.bytes, std::move(ids));
        }
    }
    const bool full = std::ranges::all_of(covered, [](bool flag) { return flag; });
    bool replace =
        request.allow_substitution && !infeasible && complete_claims && unique && !claims.empty();
    if (replace) {
        Group order(n);
        std::iota(order.begin(), order.end(), 0);
        for (const auto& item : pool)
            groups.push_back(item.second);
        replace = fusion::Graph(order, request.parents).quotient(groups).has_value();
    }
    const std::size_t candidates = pool.size();
    const bool fused = unique && full && candidates == 1;
    const MemoryBasis basis = fused     ? MemoryBasis::fused
                              : replace ? (full ? MemoryBasis::verified : MemoryBasis::supplemented)
                              : candidates ? MemoryBasis::partial
                                           : MemoryBasis::heuristic;
    for (std::size_t i = 0; i < n; ++i) {
        if (replace && covered[i])
            continue;
        observe(stages[i].bytes);
        registers = std::max(registers, stages[i].registers);
        if (!replace && candidates)
            pool.emplace_back(stages[i].bytes, Group{static_cast<fusion::Id>(i)});
    }
    const Q bytes = peak + request.scheduler_bytes;
    const Q total_registers = registers + request.register_tax;
    ResourceWall<Q> result{
        bytes,
        registers,
        total_registers,
        {},
        {},
        basis,
        request.supported && !invalid_bytes && !(request.byte_limit < bytes),
        !(request.register_limit < total_registers),
        infeasible,
        replace
    };
    if (fused || !n)
        return result;
    Q verified = peak, upper = peak;
    if (replace || !candidates) {
        verified = upper = peak + (n == 1 ? peak : second);
    } else {
        // Unverified kernels compete with, rather than replace, heuristic
        // stages. Equal coverage is dominated by its largest footprint.
        std::sort(pool.begin(), pool.end(), [](const auto& a, const auto& b) {
            return b.first < a.first;
        });
        std::set<Group> seen;
        groups.clear();
        std::vector<Q> weights;
        bool unknown = false;
        for (std::size_t i = 0; i < pool.size(); ++i) {
            const auto& [weight, ids] = pool[i];
            if (ids.empty()) {
                if (!unknown && pool.size() > 1)
                    upper = std::max(upper, weight + pool[i == 0 ? 1 : 0].first);
                unknown = true;
            } else if (seen.emplace(ids).second) {
                groups.push_back(ids);
                weights.push_back(weight);
            }
        }
        for (const auto& [a, b] : resource_detail::partners(groups))
            verified = std::max(verified, weights[a] + weights[b]);
        if (n == 1)
            verified = std::max(verified, stages[0].bytes + stages[0].bytes);
        upper = std::max(upper, verified);
    }
    result.dual_bytes = upper + request.scheduler_bytes;
    if (!request.supported || request.byte_limit < verified + request.scheduler_bytes)
        result.dual_fits = false;
    else if (!(request.byte_limit < *result.dual_bytes))
        result.dual_fits = true;
    // A breach by unknown coverage alone leaves concurrent feasibility open.
    return result;
}
} // namespace proofline::kernels
