#include "proofline/transformation/partition.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace proofline::transformation {
Partition::Partition(
    const semantics::Region& region,
    std::span<const Id> active,
    semantics::DependencyScope scope
)
    : parents_(region.dependencies(active, scope)),
      graph_(Group(active.begin(), active.end()), parents_) {
    active_.reserve(active.size());
    groups_.reserve(active.size());
    for (const Id id : active)
        active_.emplace(id, Entry{active_.size(), std::nullopt});
}

std::optional<Partition::Slot>
Partition::owner(Id id) const {
    const auto it = active_.find(id);
    return it == active_.end() ? std::nullopt : it->second.group;
}

const Partition::Group&
Partition::members(Slot slot) const {
    return groups_.at(slot);
}

std::optional<Partition::Slot>
Partition::combine(Group members) {
    if (members.empty())
        throw std::invalid_argument("A fusion group requires at least one operation");
    const Slot slot = groups_.size();
    if (members.size() == 1) {
        Entry& entry = active_.at(members.front());
        if (!entry.group) {
            groups_.push_back(std::move(members));
            entry.group = slot;
            return slot;
        }
    }

    // Most append operations join adjacent intervals. Such contractions
    // preserve the original topological order, provided every touched group
    // is consumed in full. Arbitrary groups require a whole-quotient check:
    // even individually convex groups can close a cycle together.
    std::vector<Slot> positions;
    std::vector<Slot> displaced;
    positions.reserve(members.size());
    for (const Id id : members) {
        const Entry& entry = active_.at(id);
        positions.push_back(entry.position);
        if (entry.group)
            displaced.push_back(*entry.group);
    }
    std::sort(positions.begin(), positions.end());
    if (std::adjacent_find(positions.begin(), positions.end()) != positions.end())
        throw std::invalid_argument("Repeated operation in a fusion group");
    const Slot replaced = displaced.size();
    std::sort(displaced.begin(), displaced.end());
    displaced.erase(std::unique(displaced.begin(), displaced.end()), displaced.end());
    Slot occupied = 0;
    for (const Slot previous : displaced)
        occupied += groups_[previous].size();
    const bool intervals = intervals_only_
                           && occupied == replaced
                           && positions.back() - positions.front() + 1 == positions.size();

    if (intervals) {
        groups_.push_back(std::move(members));
        for (const Slot previous : displaced)
            groups_[previous] = Group{};
    } else {
        std::vector<Group> trial = groups_;
        for (const Slot previous : displaced) {
            std::erase_if(trial[previous], [&](Id id) {
                return std::binary_search(
                    positions.begin(),
                    positions.end(),
                    active_.at(id).position
                );
            });
        }
        trial.push_back(std::move(members));
        if (!graph_.quotient(trial))
            return std::nullopt;
        groups_ = std::move(trial);
        intervals_only_ = false;
    }
    for (const Id id : groups_.back())
        active_.at(id).group = slot;
    return slot;
}

std::optional<Partition::Slot>
Partition::append(Slot slot, Id consumer) {
    Entry& entry = active_.at(consumer);
    Group& group = groups_.at(slot);
    if (entry.group || group.empty())
        throw std::invalid_argument("Fusion append needs one open group and an unclaimed consumer");
    const auto& inputs = parents_[entry.position];
    // An external path from the group to the consumer would have to end
    // at a predecessor outside the group. With only internal predecessors
    // contraction is legal even for interleaved chains in the source order.
    if (!inputs.empty() && std::ranges::all_of(inputs, [&](Id id) { return owner(id) == slot; })) {
        if (intervals_only_) {
            // combine accepts arbitrary member order. Conservatively route
            // subsequent proposals to the general check for unordered groups.
            intervals_only_ = active_.at(group.back()).position + 1 == entry.position;
        }
        group.push_back(consumer);
        entry.group = slot;
        return slot;
    }
    Group proposal = group;
    proposal.push_back(consumer);
    return combine(std::move(proposal));
}

std::vector<Partition::Slot>
Partition::order() const {
    std::optional<fusion::Order> schedule = graph_.quotient(groups_);
    if (!schedule)
        throw std::logic_error("A committed fusion partition must be acyclic");
    std::erase_if(*schedule, [this](Slot slot) { return groups_[slot].empty(); });
    return std::move(*schedule);
}

} // namespace proofline::transformation
