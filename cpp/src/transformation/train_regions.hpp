#pragma once

#include "proofline/transformation/deployment.hpp"
#include "proofline/transformation/train_memory.hpp"

#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::train_memory {

// Keep source ownership separate from the activation lifetime problem.
// Both a symbolic loop and an explicit graph can realize the same schedule.
struct Region {
    semantics::SourceSpan anchor;
    std::vector<semantics::Id> origins;
    std::vector<Block> blocks;
    std::function<void(const Schedule&, deploy::Alternative&)> render;
};

// Reader ID -> immediate input IDs whose storage a later write can change.
using OverwrittenInputs = std::unordered_map<semantics::Id, std::unordered_set<semantics::Id>>;

[[nodiscard]] OverwrittenInputs overwritten_inputs(const semantics::Function&);

[[nodiscard]] std::vector<Region> explicit_regions(
    const deploy::Context&,
    const semantics::Function&,
    const OverwrittenInputs&,
    const std::unordered_set<semantics::Id>& claimed,
    const std::map<semantics::Id, semantics::ValueType>& actuals
);

} // namespace proofline::transformation::train_memory
