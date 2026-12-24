#pragma once

#include "proofline/semantics/semantic_program.hpp"

#include <set>
#include <utility>

namespace proofline::semantics {

// Each field is independent evidence, not a requirement on the caller.
// In particular, strided is a storage layout, not a contiguity guarantee.
struct RefinedType {
    ValueType type;
    std::optional<std::size_t> rank;
    std::optional<bool> tensor, contiguous, cuda, none;
    // Signed indices keep x.size(-1) usable even before the rank is known.
    // Once ranked, type.shape contains these extents and symbolic free axes.
    std::map<std::int64_t, std::string> axes;
    // A possible storage alias, not a claim that two views have equal shapes.
    std::optional<Id> storage;
    // Element strides under the static dense-input contract. Unspecified
    // argument layout is never a proof of actual contiguity.
    std::optional<std::vector<std::int64_t>> dense_input_strides;
    bool operator==(const RefinedType&) const = default;
};

struct Refinements {
    std::map<Id, RefinedType> values;
    // Only overrides at operand occurrences, not a copy of every live value
    // at every instruction. Identity remains local to one function body.
    std::map<std::pair<Id, Id>, RefinedType> uses;
    std::set<Id> unreachable_blocks;

    [[nodiscard]] const RefinedType* value(Id id) const;
    [[nodiscard]] const RefinedType* at_use(Id user, Id operand) const;
};

} // namespace proofline::semantics
