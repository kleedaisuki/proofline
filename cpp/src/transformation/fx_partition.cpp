#include "proofline/transformation/fx_partition.hpp"
#include "proofline/transformation/partition.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace proofline::transformation {
namespace {
using semantics::Id;
using Members = std::vector<Id>;
using Slot = std::size_t;

struct Match {
    const FxCapability& fact;
    bool reserved{};
};

bool
pointwise(FxRole role) {
    return role == FxRole::Pointwise || role == FxRole::Add;
}

// Keep anchored implementations separate from the open pointwise components.
// An epilogue must be a linear consumer chain; a pointwise kernel may expose
// several outputs and absorb more than one previously independent component.
class FxPlanner {
    const semantics::Region& region_;
    std::span<const FxCapability> facts_;
    std::unordered_map<Id, Match> matches_;
    Partition partition_;
    std::unordered_map<Slot, FxGroup> anchored_;

    const Match*
    available(Id id) const {
        const auto it = matches_.find(id);
        if (it == matches_.end() || region_.at(id).barrier)
            return nullptr;
        return &it->second;
    }

    bool
    escapes(Id id, Slot slot) const {
        const auto& operation = region_.at(id);
        return operation.observable || std::ranges::any_of(operation.users, [&](Id user) {
                   return !matches_.contains(user) || partition_.owner(user) != slot;
               });
    }

    void
    anchor(const FxCapability& seed) {
        const Members core = seed.core.empty() ? Members{seed.id} : seed.core;
        for (const Id id : core) {
            if (!available(id) || partition_.owner(id))
                return;
        }
        const auto initial = partition_.combine(core);
        if (!initial)
            return;

        Slot slot = *initial;
        FxGroup group{seed.role, seed.id, {}, {}, {}, {}};
        if (seed.reduction_input) {
            const Id input = *seed.reduction_input;
            const Match* match = available(input);
            if (match
                && !match->reserved
                && !partition_.owner(input)
                && match->fact.role == FxRole::Add
                && region_.at(input).shape == region_.at(seed.id).shape) {
                Members trial = core;
                trial.push_back(input);
                if (const auto next = partition_.combine(std::move(trial))) {
                    slot = *next;
                    group.residual = input;
                }
            }
        }

        Id tail = seed.id;
        while (true) {
            const auto& op = region_.at(tail);
            if (op.observable || op.users.size() != 1)
                break;
            const Id user = op.users.front();
            const Match* match = available(user);
            if (!match
                || match->reserved
                || !pointwise(match->fact.role)
                || region_.at(user).shape != region_.at(seed.id).shape
                || partition_.owner(user))
                break;
            // Another operand produced inside this group cannot also be
            // supplied as a launcher input (e.g. softmax(res) + res).
            if (std::ranges::any_of(region_.at(user).parents, [&](Id id) {
                    return id != tail && matches_.contains(id) && partition_.owner(id) == slot;
                }))
                break;
            const auto next = partition_.append(slot, user);
            if (!next)
                break;
            slot = *next;
            group.epilogue.push_back(user);
            tail = user;
        }
        group.outputs.push_back(tail);
        if (group.residual && escapes(*group.residual, slot))
            group.outputs.push_back(*group.residual);
        anchored_.emplace(slot, std::move(group));
    }

    void
    extend(const FxCapability& fact) {
        std::vector<Slot> parents;
        for (Id parent : region_.at(fact.id).parents) {
            const Match* match = available(parent);
            if (!match || region_.at(parent).shape != region_.at(fact.id).shape)
                continue;
            const auto slot = partition_.owner(parent);
            if (slot
                && !anchored_.contains(*slot)
                && std::ranges::find(parents, *slot) == parents.end())
                parents.push_back(*slot);
        }
        const auto merge = [&](std::span<const Slot> slots) {
            if (slots.size() == 1)
                return partition_.append(slots.front(), fact.id).has_value();
            Members trial{fact.id};
            for (const Slot slot : slots) {
                const Members& members = partition_.members(slot);
                trial.insert(trial.end(), members.begin(), members.end());
            }
            return partition_.combine(std::move(trial)).has_value();
        };
        if (!parents.empty() && merge(parents))
            return;
        if (parents.size() > 1) {
            for (const Slot parent : parents) {
                if (merge({&parent, 1}))
                    return;
            }
        }
        single(fact.id);
    }

    void
    single(Id id) {
        if (!partition_.combine({id}))
            throw std::logic_error("FX singleton contract failed");
    }

    static Members
    active(std::span<const FxCapability> facts) {
        Members ids;
        ids.reserve(facts.size());
        for (const FxCapability& fact : facts) {
            if (!ids.empty() && ids.back() >= fact.id)
                throw std::invalid_argument("FX IDs must follow graph order");
            ids.push_back(fact.id);
        }
        return ids;
    }

public:
    FxPlanner(const semantics::Region& region, std::span<const FxCapability> facts)
        : region_(region),
          facts_(facts),
          partition_(region, active(facts)) {
        matches_.reserve(facts.size());
        for (const FxCapability& fact : facts) {
            matches_.emplace(fact.id, Match{fact});
        }
        // Reserve decomposed reductions before selecting GEMM epilogues.
        for (const FxCapability& fact : facts) {
            if (fact.core.empty())
                continue;
            if (fact.role != FxRole::Reduction || fact.core.back() != fact.id)
                throw std::invalid_argument("FX reduction core must end at its anchor");
            for (const Id id : fact.core)
                matches_.at(id).reserved = true;
        }
    }

    std::vector<FxGroup>
    run() {
        for (const FxCapability& fact : facts_) {
            if (fact.role == FxRole::Product && !matches_.at(fact.id).reserved)
                anchor(fact);
        }
        for (const FxCapability& fact : facts_) {
            if (fact.role == FxRole::Reduction)
                anchor(fact);
        }
        for (const FxCapability& fact : facts_) {
            if (pointwise(fact.role) && !region_.at(fact.id).barrier && !partition_.owner(fact.id))
                extend(fact);
        }
        for (const FxCapability& fact : facts_) {
            if (!partition_.owner(fact.id))
                single(fact.id);
        }

        std::vector<FxGroup> result;
        for (Slot slot : partition_.order()) {
            Members members = partition_.members(slot);
            std::ranges::sort(members);
            const Id first = members.front();
            FxGroup group{FxRole::Reference, first, {}, {}, {}, {}};
            if (auto it = anchored_.find(slot); it != anchored_.end()) {
                group = std::move(it->second);
            } else if (pointwise(matches_.at(first).fact.role) && !region_.at(first).barrier) {
                group.role = FxRole::Pointwise;
                for (Id id : members) {
                    if (escapes(id, slot))
                        group.outputs.push_back(id);
                }
            }
            if (group.outputs.empty())
                group.outputs.push_back(members.back());
            group.members = std::move(members);
            result.push_back(std::move(group));
        }
        return result;
    }
};
} // namespace

std::vector<FxGroup>
partition_fx(const semantics::Region& region, std::span<const FxCapability> capabilities) {
    return FxPlanner(region, capabilities).run();
}

} // namespace proofline::transformation
