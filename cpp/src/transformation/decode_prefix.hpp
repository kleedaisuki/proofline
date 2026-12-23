#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::decoding {

[[nodiscard]] bool last_row(const Context&, const semantics::Term&);

// The current row must be computable from itself and the explicit history
// supplied to the causal attention. A scan would require another state.
[[nodiscard]] bool prefix_local(
    const Context&,
    const semantics::Function& decoder,
    const semantics::Term& layer,
    const semantics::Function& block,
    const semantics::Term& attention,
    bool caller_selects_last
);

[[nodiscard]] bool attention_local(
    const Context&,
    const semantics::Function&,
    const semantics::Term& sdpa,
    const semantics::Term& query,
    const semantics::Term& key,
    const semantics::Term& value
);

} // namespace proofline::transformation::deploy::decoding
