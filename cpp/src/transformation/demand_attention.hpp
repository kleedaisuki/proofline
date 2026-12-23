#pragma once

#include "demand_rows.hpp"

namespace proofline::transformation::deploy::tail {

// Narrow a suffix demand on the penultimate output axis of a self-attention
// graph. A zero count selects the original path. A zero rank means that the
// caller explicitly indexed relative to the end of the shape with ellipsis.
[[nodiscard]] bool attention(
    const Context& context,
    const semantics::Function& function,
    const Uses& uses,
    const semantics::Term& root,
    std::string_view count,
    std::size_t rank,
    Alternative& candidate,
    Id* attention_site = nullptr
);

} // namespace proofline::transformation::deploy::tail
