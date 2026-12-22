#pragma once

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace proofline::performance {

using NamedDependency = std::pair<std::string, std::vector<std::string>>;

// First reference establishes a node's ordinal, even for forward references.
// Ready nodes form a FIFO, matching the historic graphlib.TopologicalSorter
// order. This order affects frame slots and the critical path chosen on ties.
[[nodiscard]] inline std::vector<std::string>
dependency_order(std::span<const NamedDependency> edges) {
    using Index = std::size_t;

    struct Vertex {
        std::string name;
        std::vector<Index> parents;
        std::vector<Index> users;
        Index pending = 0;
    };

    std::vector<Vertex> nodes;
    std::unordered_map<std::string, Index> ordinals;
    const auto ensure = [&](const std::string& name) {
        const auto [it, added] = ordinals.emplace(name, nodes.size());
        if (added)
            nodes.push_back(Vertex{name, {}, {}});
        return it->second;
    };
    for (const auto& [name, parents] : edges) {
        const Index consumer = ensure(name);
        for (const std::string& parent : parents) {
            const Index producer = ensure(parent);
            nodes[producer].users.push_back(consumer);
            nodes[consumer].parents.push_back(producer);
            ++nodes[consumer].pending;
        }
    }
    std::vector<Index> ready;
    for (Index i = 0; i < nodes.size(); ++i)
        if (!nodes[i].pending)
            ready.push_back(i);
    std::vector<std::string> names;
    names.reserve(nodes.size());
    for (Index i = 0; i < ready.size(); ++i) {
        Vertex& current = nodes[ready[i]];
        names.push_back(std::move(current.name));
        for (Index user : current.users)
            if (!--nodes[user].pending)
                ready.push_back(user);
    }
    if (names.size() != nodes.size()) {
        // Every remaining node has an unresolved predecessor. Following any
        // such chain reaches a concrete cycle rather than just a blocked user.
        const auto blocked = [&](Index i) { return nodes[i].pending != 0; };
        Index i = 0;
        while (!blocked(i))
            ++i;
        std::vector<Index> seen(nodes.size(), nodes.size()), path;
        while (seen[i] == nodes.size()) {
            seen[i] = path.size();
            path.push_back(i);
            i = *std::ranges::find_if(nodes[i].parents, blocked);
        }
        std::string cycle = "cycle: " + nodes[i].name;
        for (Index j = path.size(); j > seen[i]; --j)
            cycle += " -> " + nodes[path[j - 1]].name;
        throw std::invalid_argument(cycle);
    }
    return names;
}
} // namespace proofline::performance
