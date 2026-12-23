#pragma once

#include "proofline/foundation/contraction.hpp"
#include "proofline/semantics/region.hpp"

#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace proofline::transformation {

// One request owns this contraction ledger. Unclaimed active operations remain
// singleton vertices throughout. IDs identify operations; slots identify accepted
// proposals. Submitting a new proposal leaves previous slots addressable.
class Partition {
public:
    using Id = fusion::Id;
    using Group = fusion::Group;
    using Slot = std::size_t;

    Partition(
        const semantics::Region& region,
        std::span<const Id> active,
        semantics::DependencyScope scope = semantics::DependencyScope::Execution
    );

    [[nodiscard]] std::optional<Slot> owner(Id id) const;
    [[nodiscard]] const Group& members(Slot slot) const;

    [[nodiscard]] bool
    convex(std::span<const Id> members) const {
        return graph_.convex(members);
    }

    // Move exactly these operations to a fresh group if the quotient stays
    // acyclic. A rejected proposal leaves both membership and order intact.
    [[nodiscard]] std::optional<Slot> combine(Group members);
    // Incremental common case: append an unclaimed consumer, returning the
    // updated slot. Complex contractions use the same transaction as combine.
    [[nodiscard]] std::optional<Slot> append(Slot slot, Id consumer);
    [[nodiscard]] std::vector<Slot> order() const;

private:
    struct Entry {
        Slot position;
        std::optional<Slot> group;
    };

    std::vector<Group> parents_;
    fusion::Graph graph_;
    std::unordered_map<Id, Entry> active_;
    std::vector<Group> groups_;
    bool intervals_only_{true};
};

} // namespace proofline::transformation
