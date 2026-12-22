#pragma once

#include <proofline/kernels/moe_search.hpp>
#include <proofline/resources/profile.hpp>

namespace proofline::kernels {

// Derive a reusable launch domain from the bundled policy and actual device
// limits. Empty dtype names select the schedule defaults from the snapshot.
[[nodiscard]] MoeSearch builtin_moe(
    const resources::ResourceProfile& profile,
    std::string_view dtype = {},
    std::string_view weight_dtype = {}
);

// One-shot native equivalent of the schedule command for a routed histogram.
[[nodiscard]] MoePlan search_moe(
    const resources::ResourceProfile& profile,
    const MoeProblem& problem,
    std::optional<std::size_t> top_k = {},
    std::string_view dtype = {},
    std::string_view weight_dtype = {}
);
} // namespace proofline::kernels
