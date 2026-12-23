#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::graph_fusion {
void append_linear(
    const deploy::Context&,
    const semantics::Function& original,
    const tensor_ir::Function& ssa,
    deploy::Families& result
);
} // namespace proofline::transformation::graph_fusion
