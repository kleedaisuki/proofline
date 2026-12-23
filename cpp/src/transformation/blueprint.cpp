#include "proofline/transformation/blueprint.hpp"
#include "proofline/transformation/partition.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace proofline::transformation {
namespace {
using fusion::Group;
using fusion::Id;
using Role = BlueprintRole;
using Kind = BlueprintKind;
using Slot = Partition::Slot;

struct Description {
    Kind kind;
    std::optional<std::size_t> manual;
    Group expansions;
};

bool
fits(const kernels::SpatialTile& tile, const PartitionLimits& limits) {
    return !tile.infeasible
           && tile.smem_kb <= limits.shared_kib
           && tile.registers <= limits.registers
           && tile.overhead_pct <= limits.overhead_pct
           && (!limits.halo || tile.radius <= *limits.halo);
}

} // namespace

Blueprint::Blueprint(
    semantics::Region region,
    std::vector<BlueprintFacts> facts,
    bool evaluation,
    bool backward
)
    : region_(std::move(region)) {
    if (region_.operations().size() != facts.size())
        throw std::invalid_argument("Expected blueprint facts for every region operation");
    facts_.reserve(facts.size());
    uses_.reserve(facts.size());
    active_.reserve(facts.size());
    // Topological propagation replaces the iterative pruning of candidates:
    // a nominal constant depending on an active input is still active.
    for (const auto& op : region_.operations()) {
        auto& node = facts[facts_.size()];
        if (node.id != op.id)
            throw std::invalid_argument("Blueprint facts must follow region order");
        const bool cacheable =
            evaluation
            && node.pure_internal
            && !op.barrier
            && (!backward || !node.trainable)
            && (node.invariant_source || !op.parents.empty())
            && std::ranges::none_of(op.parents, [&](Id id) { return uses_.contains(id); });
        if (!cacheable) {
            active_.push_back(op.id);
            uses_.emplace(op.id, 0);
            for (const Id parent : op.parents) {
                if (auto it = uses_.find(parent); it != uses_.end())
                    ++it->second;
            }
        }
        facts_.emplace(op.id, std::move(node));
    }
}

std::vector<BlueprintGroup>
Blueprint::partition(
    std::span<const Group> attention_patterns,
    const kernels::SpatialModel& spatial,
    const PartitionLimits& limits
) const {
    // A blueprint prices a dataflow alternative, not a schedule to execute.
    // E.g. an independent mask write may separate QK from masked_fill in the
    // original trace. FX emission retains the stricter execution fences.
    Partition state(region_, active_, semantics::DependencyScope::Dataflow);
    // Pattern recognition supplies operands, including optional expanded K/V.
    // Resolve overlap and expansion alternatives in reverse-anchor priority.
    std::unordered_map<Id, std::size_t> reserved;
    for (std::size_t i = 0; i < attention_patterns.size(); ++i) {
        const Group& pattern = attention_patterns[i];
        if (std::ranges::any_of(
                pattern,
                [&](Id id) {
                    return !uses_.contains(id) || reserved.contains(id) || region_.at(id).barrier;
                }
            )
            || !state.convex(pattern))
            continue;
        for (const Id id : pattern)
            reserved.emplace(id, i);
    }

    std::unordered_map<Slot, Description> descriptions;
    std::optional<Slot> closed;
    std::optional<Slot> open;
    const auto close = [&] {
        if (open)
            closed = std::exchange(open, std::nullopt);
    };
    const auto emit = [&](Id id, Kind kind, bool more = false) {
        const Slot slot = state.combine({id}).value();
        descriptions.emplace(slot, Description{kind, {}, {}});
        (more ? open : closed) = slot;
    };
    const auto extend = [&](std::optional<Slot>& group, Id id, bool tile) {
        if (tile) {
            Group proposal = state.members(*group);
            proposal.push_back(id);
            if (!fits(spatial.forward(proposal), limits))
                return false;
        }
        const auto slot = state.append(*group, id);
        if (!slot)
            return false;
        if (slot == group)
            return true;
        auto description = descriptions.extract(*group);
        description.key() = *slot;
        descriptions.insert(std::move(description));
        group = slot;
        return true;
    };
    const auto internal_use = [&](Id id) {
        return uses_.contains(id) && uses_.at(id) == 1 && !region_.at(id).observable;
    };

    for (const Id id : active_) {
        if (state.owner(id))
            continue;
        const BlueprintFacts& f = facts_.at(id);
        const auto& op = region_.at(id);
        const Role role = f.role;
        if (const auto it = reserved.find(id); it != reserved.end()) {
            close();
            const auto idx = it->second;
            const auto& pattern = attention_patterns[idx];
            if (const auto slot = state.combine(pattern)) {
                closed = *slot;
                descriptions.emplace(*slot, Description{Kind::Attention, idx, {}});
            } else {
                for (const Id member : pattern)
                    reserved.erase(member);
                emit(id, role == Role::Gemm ? Kind::Cublas : Kind::Fused);
            }
            continue;
        }

        if (role == Role::Attention) {
            close();
            Group candidate{id};
            for (const Id parent : f.expansions) {
                if (internal_use(parent)
                    && state.owner(parent)
                    && std::ranges::find(candidate, parent) == candidate.end())
                    candidate.push_back(parent);
            }
            if (candidate.size() > 1) {
                if (const auto slot = state.combine(candidate)) {
                    closed = *slot;
                    candidate.erase(candidate.begin());
                    descriptions.emplace(
                        *slot,
                        Description{Kind::Attention, {}, std::move(candidate)}
                    );
                    continue;
                }
            }
            emit(id, Kind::Attention);
            continue;
        }

        const bool small = f.output_bytes <= limits.small_tensor_bytes;
        const bool fft_open = open && descriptions.at(*open).kind == Kind::FFT;
        if (role == Role::Gemm) {
            if (fft_open && f.point_projection && small && extend(open, id, false)) {
                close();
                continue;
            }
            close();
            if (closed
                && descriptions.at(*closed).kind == Kind::Cublas
                && f.projection
                && facts_.at(state.members(*closed).front()).projection == f.projection
                && std::ranges::none_of(op.parents, [&](Id p) { return state.owner(p) == closed; })
                && extend(closed, id, false))
                continue;
            emit(id, Kind::Cublas);
            continue;
        }
        if (f.layout_copy
            && !op.barrier
            && closed
            && descriptions.at(*closed).kind == Kind::Attention
            && !op.parents.empty()
            && std::ranges::all_of(
                op.parents,
                [&](Id p) { return state.owner(p) == closed && internal_use(p); }
            )
            && extend(closed, id, false))
            continue;

        // Pooling opens a coarse-resolution block. A small FFT or pointwise
        // projection can stay there; global barriers and upsampling cut it.
        if (role == Role::Downsample
            || role == Role::Upsample
            || role == Role::Barrier
            || role == Role::FFT) {
            if (role == Role::FFT && fft_open && small && extend(open, id, false))
                continue;
            close();
            if (role == Role::Downsample)
                emit(id, Kind::FFT, true);
            else if (role == Role::Upsample)
                emit(id, Kind::Spatial, true);
            else if (role == Role::Barrier)
                emit(id, Kind::Barrier);
            else
                emit(id, Kind::FFT, small);
            continue;
        }

        if (fft_open) {
            if (small && (role == Role::Pointwise || role == Role::Norm) && extend(open, id, false))
                continue;
            close();
        }
        const bool stencil = role == Role::Stencil;
        if (open) {
            const Group& current = state.members(*open);
            const bool cut = stencil
                             && f.radius > 0
                             && current.size() >= 2
                             && std::ranges::any_of(current, [&](Id member) {
                                    return facts_.at(member).radius >= 3;
                                });
            if (!cut && extend(open, id, true)) {
                if (stencil)
                    descriptions.at(*open).kind = Kind::Spatial;
                continue;
            }
            close();
        }
        emit(id, stencil ? Kind::Spatial : Kind::Fused, true);
    }

    std::vector<BlueprintGroup> plan;
    for (const Slot slot : state.order()) {
        auto& description = descriptions.at(slot);
        plan.push_back(
            {description.kind,
             state.members(slot),
             description.manual,
             std::move(description.expansions)}
        );
    }
    return plan;
}

} // namespace proofline::transformation
