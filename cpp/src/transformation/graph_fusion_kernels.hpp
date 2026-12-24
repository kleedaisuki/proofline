#pragma once

#include "proofline/transformation/graph_fusion.hpp"

#include <unordered_map>

namespace proofline::transformation::graph_fusion {

using Terms = std::unordered_map<semantics::Id, const semantics::Term*>;

// Compile the sub-DAG reaching root. Any tensor beyond the proposed cut is
// a kernel input; repeated uses still share one slot. Constants and axis
// metadata belong to the instruction, not the tensor ABI.
[[nodiscard]] std::optional<Kernel>
lower(const Terms& terms, semantics::Id root, std::span<const semantics::Id> members);

[[nodiscard]] std::pair<std::optional<machine::Cost>, std::optional<machine::Cost>>
price(const Terms& terms, const Options& options, const Launch& launch);

} // namespace proofline::transformation::graph_fusion
