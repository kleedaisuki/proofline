#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {
// A domain excluded by source predicates cannot compete for an interval
// or suppress an otherwise useful library implementation.
void specialize(const Context&, Families&);
// Link only installed calls, after scheduling and source reachability.
void route(const Context&, Families&, Plan&);
} // namespace proofline::transformation::deploy::detail
