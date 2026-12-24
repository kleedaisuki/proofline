#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::tail {

struct BoundCall;

struct AttentionCost {
    machine::Cost cost;    // Workspace excludes the Q/K/V boundary and the output edge.
    double output_bytes{}; // Backing allocation, even for a slice of the full result.
    bool approximate{};    // A dimension or option was estimated across an opaque operation.
    std::size_t query_length{}, value_width{};
    double heads{}; // Includes all broadcast batch axes.
};

[[nodiscard]] std::optional<AttentionCost>
price_sdpa(const Context&, const BoundCall&, const semantics::Term& call, std::size_t rows);

// Internal Q/K/V allocations from full-prefix layers that must run even
// if the final attention call only consumes a suffix.
[[nodiscard]] double prefix_workspace(const Context&);

} // namespace proofline::transformation::deploy::tail
