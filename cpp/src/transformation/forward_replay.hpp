#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {

// Wrap the published entry, not each device region. A replay includes the
// selected kernels and library calls, never their Python dispatch paths.
[[nodiscard]] Alternative forward_replay(const Context&, Plan&);

} // namespace proofline::transformation::deploy::detail
