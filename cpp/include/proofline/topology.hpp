#pragma once

#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace proofline::topology {
struct Order {
    // Both vectors use positions in the original array, not application IDs.
    std::vector<std::size_t> order;
    std::vector<std::vector<std::size_t>> parents;
};

// Preserve a valid user order (a different linearization can change peak memory).
// Otherwise resolve dependencies in deterministic FIFO order.
template <typename Nodes>
[[nodiscard]] Order
resolve(const Nodes& nodes) {
    using Id = std::remove_cvref_t<decltype(nodes[0].id)>;
    const std::size_t n = nodes.size();
    std::unordered_map<Id, std::size_t> index;
    index.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!index.emplace(nodes[i].id, i).second) {
            throw std::invalid_argument("duplicate DAG node id " + std::to_string(nodes[i].id));
        }
    }

    Order result;
    result.parents.resize(n);
    bool ordered = true;
    for (std::size_t i = 0; i < n; ++i) {
        for (const Id parent : nodes[i].parents) {
            const auto found = index.find(parent);
            if (found == index.end()) {
                throw std::invalid_argument(
                    "DAG node "
                    + std::to_string(nodes[i].id)
                    + " has missing parent "
                    + std::to_string(parent)
                );
            }
            ordered &= found->second < i;
            result.parents[i].push_back(found->second);
        }
    }
    if (ordered) {
        result.order.resize(n);
        std::iota(result.order.begin(), result.order.end(), std::size_t{0});
        return result;
    }
    std::vector<std::vector<std::size_t>> children(n);
    std::vector<std::size_t> unmet(n);
    result.order.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        unmet[i] = result.parents[i].size();
        if (unmet[i] == 0) {
            result.order.push_back(i);
        }
        for (const std::size_t parent : result.parents[i]) {
            children[parent].push_back(i);
        }
    }
    for (std::size_t next = 0; next < result.order.size(); ++next) {
        const std::size_t i = result.order[next];
        for (const std::size_t child : children[i]) {
            if (--unmet[child] == 0) {
                result.order.push_back(child);
            }
        }
    }
    if (result.order.size() != n) {
        throw std::invalid_argument("cycle in graph dependencies");
    }
    return result;
}
} // namespace proofline::topology
