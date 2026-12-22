#pragma once

#include <proofline/graph.hpp>

#include <optional>
#include <span>
#include <vector>

namespace proofline::liveness {
struct Allocation {
    graph::Id id;
    std::vector<graph::Id> parents;
    double bytes;
    bool consumes_inputs;
    bool retained;
};

struct Peak {
    double bytes;
    std::optional<graph::Id> node;
};

// Allocate before releasing inputs consumed for the last time. Output sinks,
// saved activations and inputs with no recorded consumer remain resident.
[[nodiscard]] Peak peak_live(std::span<const Allocation> nodes, graph::Boundary boundary);
} // namespace proofline::liveness
