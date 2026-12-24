#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::decoding {

// Both arms cover the same generate request, including the initial prompt.
// raw_key and raw_value address [B,T,G,D] before any head replication.
struct CostPair {
    machine::Cost original, cached;
    std::optional<machine::Cost> graph;
    bool calibrated_graph{};
};

[[nodiscard]] std::optional<CostPair> price(
    const Context&,
    const semantics::Function& attention,
    const semantics::Term& sdpa,
    Id raw_key,
    Id raw_value,
    const std::string& window,
    bool grouped = false
);

} // namespace proofline::transformation::deploy::decoding
