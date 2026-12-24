#pragma once

#include "proofline/transformation/deployment.hpp"
#include "proofline/transformation/train_memory.hpp"

namespace proofline::transformation::train_memory {

struct Summary {
    Block block;
    semantics::ValueType output;
};

// A region has one chain input; extra reads (parameters, frequencies, skip
// connections crossing the region) are resident throughout its execution.
[[nodiscard]] std::optional<Summary>
summarize(const deploy::Context&, const semantics::Function&, const semantics::ValueType& input);
[[nodiscard]] std::optional<Summary>
summarize(const deploy::Context&, const semantics::Member&, const semantics::ValueType& input);
[[nodiscard]] std::optional<Summary> summarize(
    const deploy::Context&,
    const semantics::Function&,
    std::span<const semantics::Id> members,
    const semantics::ValueType& input
);
[[nodiscard]] std::optional<Summary> summarize(
    const deploy::Context&,
    const semantics::python::Node& call,
    const semantics::ValueType& input,
    const semantics::Attributes& bindings
);

} // namespace proofline::transformation::train_memory
