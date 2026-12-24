#pragma once

#include "proofline/transformation/deployment.hpp"

#include <array>

namespace proofline::transformation::graph_fusion {

// The frequency ports often broadcast on batch and heads. Compile the
// dimension correspondence, while prefill and decode retain live extents.
struct RotaryAxes {
    struct Coordinate {
        std::size_t axis, stride;
    };

    std::size_t rank{};
    std::array<std::vector<Coordinate>, 4> inputs;
};

[[nodiscard]] std::string rotary_launcher(
    const std::string& shared_key,
    kernels::Backend backend,
    bool direct,
    const std::optional<RotaryAxes>& axes = {}
);
void append_rotary(
    const deploy::Context&,
    const semantics::Function& original,
    const tensor_ir::Function& ssa,
    deploy::Families& result
);

} // namespace proofline::transformation::graph_fusion
