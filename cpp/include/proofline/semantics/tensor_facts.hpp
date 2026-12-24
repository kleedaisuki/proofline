#pragma once

#include "proofline/semantics/semantic_program.hpp"

#include <span>

namespace proofline::semantics {

// Keep tensor values, dimension tuples (x.shape) and integer dimensions
// (x.shape[i]) distinct. Quantities are conditional on the constraints;
// an empty work formula is unknown work, not a zero-cost instruction.
struct TensorFacts {
    ValueType type;
    std::optional<Shape> dimensions;
    std::optional<std::string> scalar;
    std::string flops;
    std::vector<std::string> constraints;
};

// One transfer rule per operation. No binding to a Python object, device
// profile or timing model. A multiply-accumulate counts as two operations.
[[nodiscard]] TensorFacts infer_tensor(
    const Term& term,
    std::span<const TensorFacts> operands,
    const Member* member = nullptr
);

} // namespace proofline::semantics
