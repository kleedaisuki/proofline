#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace proofline::fusion {
using Id = std::int64_t;
using Group = std::vector<Id>;
using Order = std::vector<std::size_t>;

// The caller supplies active operations in topological order. Edges from cached
// or external values disappear once, when this immutable graph is constructed.
class Graph {
public:
    Graph(const Group& ids, const std::vector<Group>& parents);
    [[nodiscard]] bool convex(std::span<const Id> members) const;
    [[nodiscard]] std::optional<Order> quotient(std::span<const Group> groups) const;

private:
    Group ids_;
    std::unordered_map<Id, std::size_t> index_;
    std::vector<Order> children_;
};
} // namespace proofline::fusion
