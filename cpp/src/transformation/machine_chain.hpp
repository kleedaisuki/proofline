#pragma once

#include "proofline/transformation/rewrites.hpp"

namespace proofline::transformation::machine {

// Generic dispatchers can share one target-specific definition per file.
[[nodiscard]] bool chain_has_profile(const Target* target, const std::string& site);

// Each factor keeps its own leading dimensions. Broadcast multiplicity is
// a property of a *subchain*, not of the entire result or one call context.
[[nodiscard]] rewrites::ProductChoice price_source_chain(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    const semantics::Region& region,
    std::span<const semantics::Id> members,
    std::span<const semantics::Id> operands,
    std::span<const compiler::Dimension> dimensions,
    std::span<const compiler::Edge> original
);

} // namespace proofline::transformation::machine
