#pragma once

#include "demand_rows.hpp"

#include <set>

namespace proofline::transformation::deploy::tail {

// Keep the cost cut identical to the edit cut. "outer" is the row-local
// chain that can also be narrowed without changing the last attention call.
// The inner part includes only the selected final iteration, never all layers.
struct Region {
    struct Body {
        std::set<Id> active;
        std::map<Id, Id> attention; // head merge or branch result -> SDPA
    };

    std::map<std::string_view, Body> inner;
    std::set<Id> outer;
};

struct RowRange {
    Id source;
    std::optional<int> start, stop;
    int step{1};
    std::optional<int> count;
    std::string_view parameter;
    bool gather{}, replace_gather{};
};

void price(const Context&, const semantics::Function&, const Region&, RowRange, Family&);

struct BoundCall;

// Explicit row-separable functions use their original tensor terms. A
// loop over constructor-defined Sequential slots supplies the missing
// operator list, with one body for any number of identical slots.
struct RowLayer {
    std::string op;
    std::size_t width{}; // Zero preserves the incoming feature dimension.
    bool end_of_slot{};
};

struct RowProgram {
    std::vector<RowLayer> layers;
    std::size_t repetitions{1};
};

[[nodiscard]] std::optional<machine::Cost> price_rows(
    const Context&,
    const BoundCall&,
    const RowProgram&,
    const semantics::ValueType& input,
    std::size_t rows,
    bool copy
);

} // namespace proofline::transformation::deploy::tail
