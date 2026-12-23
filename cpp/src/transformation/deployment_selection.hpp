#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {

// Each selected index addresses the decision's variants, with slot zero
// reserved for retaining the program. Alternatives follow in family order.
void schedule(const Context&, Families&, Plan&);

} // namespace proofline::transformation::deploy::detail
