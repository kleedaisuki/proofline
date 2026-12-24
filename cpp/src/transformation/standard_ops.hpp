#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy {

// Matches describe a semantic operation, independently of whether it is
// ultimately emitted as a library call or incorporated into a device kernel.
struct StandardOp {
    std::string op, symbol;
    semantics::Id root{};
    semantics::SourceSpan location;
    std::vector<semantics::Id> members, inputs;
    std::vector<std::string> operands;
    std::optional<double> epsilon;
    std::string expression;
    std::vector<TextEdit> consumed;
    std::string epsilon_expression;
    bool fp32_only{};
    // A module hook, an in-place gate or a boundary-specific derivative
    // requires dispatch at the original call site even on a device backend.
    bool requires_module_dispatch{};
    std::vector<Id> absorbed_calls;
    // Original expression with any private temporary bindings restored.
    std::string reference;
};

[[nodiscard]] std::vector<StandardOp> recognize_standard(const Context&);
[[nodiscard]] Family
library_family(const Context&, const StandardOp&, const graph_fusion::Kernel* kernel = nullptr);
// A concrete, unsupported device geometry rules out that launch. Symbolic
// geometry instead retains the shape-polymorphic, unpriced implementation.
[[nodiscard]] bool
price_standard(const Context&, const StandardOp&, const graph_fusion::Kernel*, Family&);
[[nodiscard]] bool
is_last_axis_norm(const semantics::Program& program, const semantics::Function& function);

} // namespace proofline::transformation::deploy
