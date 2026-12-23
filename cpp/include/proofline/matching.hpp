#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace proofline::witness {
using Vertex = std::ptrdiff_t;
using Adjacency = std::vector<std::vector<Vertex>>;
using Pairs = std::pair<std::vector<Vertex>, std::vector<Vertex>>;

// Both partitions have preferred.size() vertices. Unmatched endpoints are -1.
// Complete an ordered preferred matching by allowing additional edges in a
// second round. The order of neighbors and traversal resolves ambiguous ties.
[[nodiscard]] Pairs match(const Adjacency& preferred, const Adjacency& relaxed, bool left_first);
} // namespace proofline::witness
