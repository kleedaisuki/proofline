#pragma once

#include "proofline/expression.hpp"
#include "proofline/semantics/linkage.hpp"

#include <optional>
#include <vector>

namespace proofline::performance {

using Dimensions = std::map<std::string, double>;

// Keep the original constraint even when it is outside the arithmetic
// vocabulary. A compiled tape may be rebound to a cost study's input frame.
struct Quantity {
    std::string source;
    std::optional<expression::Expression> tape;
    std::optional<double> value;
    std::string error;
};

struct WorkSite {
    std::string function;
    semantics::Id id, block;
    std::optional<Quantity> flops;
    std::vector<Quantity> constraints;
    std::string status;
};

// Conditional work per invocation, not the sum over branches or a count of
// loop iterations. A missing work expression never implies zero work.
[[nodiscard]] std::vector<WorkSite>
analyze_semantics(const semantics::Linkage& linked, const Dimensions& dimensions = {});

} // namespace proofline::performance
