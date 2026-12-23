#pragma once

#include "proofline/semantics/semantic_program.hpp"

#include <string_view>

namespace proofline::semantics::python {

struct Operator {
    std::string name;
    Effect effect = Effect::Pure;
    bool view = false;
    std::optional<std::size_t> inplace_slot;
};

// Only resolved torch functions or methods of a potential tensor qualify.
// Other Python calls retain their own symbolic target and an effect boundary.
[[nodiscard]] std::optional<Operator> torch_operator(std::string_view target, bool method);

} // namespace proofline::semantics::python
