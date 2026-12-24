#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {

// Each selected index addresses the decision's variants, with slot zero
// reserved for retaining the program. Alternatives follow in family order.
void schedule(const Context&, Families&, Plan&);

// Keep linked Python definitions intact, but install accelerated bodies
// only for calls that remain on a selected execution path.
void prune_absorbed(const Context&, const Families&, std::vector<Selection>&);

} // namespace proofline::transformation::deploy::detail
