#pragma once

#include "proofline/semantics/tensor_facts.hpp"

#include <unordered_map>

namespace proofline::semantics::refinement {

enum class Property {
    Rank,
    Axis,
    Shape,
    Dtype,
    Device,
    ExactDevice,
    Contiguous,
    Tensor,
    None,
    Layout,
    DifferentSequence
};

struct Peer {
    Id subject;
    std::int64_t axis{};
    std::optional<Id> observation;
};

// The predicate always names the original value, not its metadata projection.
// Device denotes a backend (e.g. cuda); it never implies a device ordinal.
struct Predicate {
    Id subject;
    Property property;
    std::string expected;
    bool equal{true};
    std::int64_t axis{};
    // The metadata may have been cached before a later in-place mutation.
    std::optional<Id> observation;
    // Both endpoints read the same property, possibly on different axes.
    std::optional<Peer> peer;
    Shape dimensions;
};

[[nodiscard]] std::optional<Predicate> predicate(
    const std::unordered_map<Id, const Term*>& terms,
    const Term& test,
    const std::map<Id, TensorFacts>& facts = {}
);

} // namespace proofline::semantics::refinement
