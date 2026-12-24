#pragma once

#include "proofline/semantics/refinement.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <unordered_map>

namespace proofline::semantics::refinement {

// Keep the full-shape rule and its unranked counterpart in agreement.
[[nodiscard]] bool preserves_extents(std::string_view op);

[[nodiscard]] std::optional<std::size_t>
option_slot(std::size_t size, const Attributes& attrs, std::size_t position, std::string_view key);

[[nodiscard]] RefinedType transfer(
    const Term& term,
    const TensorFacts& result,
    std::span<const RefinedType* const> operands,
    const std::unordered_map<Id, const Term*>& terms,
    const Member* member
);

} // namespace proofline::semantics::refinement
