#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {

using Index = std::size_t;
using Indices = std::vector<Index>;

struct Offer {
    Index family;
    Index variant;
    double gain;
    Indices conflicts;
    bool interval{};
};

struct Portfolio {
    Indices members;
    Storage storage;
};

// A region may rewrite many nonadjacent intervals. A conflict excludes the
// entire implementation, not just the individual edit that discovered it.
[[nodiscard]] Portfolio portfolio(
    const Context&,
    const Families&,
    const std::vector<Offer>&,
    const std::vector<Selection>&
);

} // namespace proofline::transformation::deploy::detail
