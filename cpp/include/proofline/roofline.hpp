#pragma once

#include <algorithm>

namespace proofline::roofline {

// All times are in seconds. Callers validate machine rates once, before traversing a graph.
struct Bound {
    double compute;
    double memory;
    double serial;
    double seconds;
};

[[nodiscard]] constexpr Bound
evaluate(
    double work,
    double traffic,
    double steps,
    double throughput,
    double bandwidth,
    double step_seconds
) noexcept {
    const double compute = work / throughput;
    const double memory = traffic / bandwidth;
    const double serial = steps * step_seconds;
    return {compute, memory, serial, std::max({compute, memory, serial})};
}

} // namespace proofline::roofline
