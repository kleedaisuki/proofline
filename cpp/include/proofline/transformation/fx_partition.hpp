#pragma once

#include "proofline/semantics/region.hpp"

#include <optional>
#include <span>
#include <vector>

namespace proofline::transformation {

// The adapter describes target-supported shapes and matches. An Add has two
// full-width tensors, unit alpha and can also seed a reduction's residual.
enum class FxRole { Reference, Product, Reduction, Pointwise, Add };

struct FxCapability {
    semantics::Id id;
    FxRole role;
    std::vector<semantics::Id> core{};
    std::optional<semantics::Id> reduction_input{};
};

struct FxGroup {
    FxRole role;
    semantics::Id anchor;
    std::vector<semantics::Id> members;
    std::vector<semantics::Id> outputs;
    std::optional<semantics::Id> residual;
    std::vector<semantics::Id> epilogue;
};

// Supply one fact per compute operation in FX ordinal order. Inputs,
// parameters and the output tuple stay in Region as boundary values.
[[nodiscard]] std::vector<FxGroup>
partition_fx(const semantics::Region& region, std::span<const FxCapability> capabilities);

} // namespace proofline::transformation
