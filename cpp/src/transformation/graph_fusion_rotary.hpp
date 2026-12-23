#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::graph_fusion {

[[nodiscard]] std::string rotary_launcher(const std::string& shared_key, kernels::Backend backend);
void append_rotary(
    const deploy::Context&,
    const semantics::Function& original,
    const tensor_ir::Function& ssa,
    deploy::Families& result
);

} // namespace proofline::transformation::graph_fusion
