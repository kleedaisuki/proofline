#pragma once

#include "proofline/semantics/linkage.hpp"
#include "refinement_strides.hpp"

namespace proofline::semantics::workload {

// A receiver is a set of facts on a call edge, never a cloned method.
// In particular, module constructor arguments live outside forward.inputs.
struct Receiver {
    Attributes bindings;
    InputTypes members;
};

// Aggregate values are transient analysis facts on call results. Carried
// members never own the FLOPs or constraints of their defining operation.
using Aggregates = std::map<Id, std::vector<TensorFacts>>;
void join_value(TensorFacts& common, const TensorFacts& incoming);
[[nodiscard]] std::vector<TensorFacts> returned_elements(
    const Function& function,
    std::span<const Id> outputs,
    const FunctionFacts& summary,
    const Aggregates& returned
);
[[nodiscard]] ValueType specialize(ValueType type, const Attributes& bindings);
[[nodiscard]] std::optional<refinement::Strides> project_selection(
    const Function& function,
    const std::map<Id, TensorFacts>& facts,
    const Aggregates& returned,
    const Term& term,
    std::span<const TensorFacts> operands,
    const std::optional<refinement::Strides>& source_strides,
    TensorFacts& result
);
[[nodiscard]] Receiver receiver(
    const Function* init,
    std::span<const Member* const> fields,
    const Member* actual,
    const FunctionFacts* caller,
    const Attributes& bindings,
    InputTypes members
);

} // namespace proofline::semantics::workload
