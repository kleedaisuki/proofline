#pragma once

#include "proofline/expression.hpp"

#include <optional>
#include <string_view>

namespace proofline::semantics {

// Lower only the arithmetic subset emitted by the tensor rules. Unknown
// dimension spellings remain source data and never invoke a Python evaluator.
[[nodiscard]] std::optional<expression::Expression> dimension_expression(std::string_view source);

// Exact integral constant folding for shapes, indices and axes. Keep the
// spelling of symbolic expressions, invalid operations and large integers.
[[nodiscard]] std::string simplify_dimension(std::string_view source);

} // namespace proofline::semantics
