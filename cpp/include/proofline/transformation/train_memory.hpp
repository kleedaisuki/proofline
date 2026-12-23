#pragma once

#include "proofline/transformation/machine_plan.hpp"

#include <compare>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::transformation::train_memory {

// An ordered activation chain. The first input, the last output and
// parameter storage are common to all schedules and excluded from peak.
struct Block {
    double input_bytes{};
    double saved_bytes{};     // Private activations retained for backward, excluding input/output.
    double workspace_bytes{}; // Private live peak, including saved values, excluding input/output.
    machine::Cost cost;
    bool eligible{true};
    // Autograd pins the boundary if either adjacent ordinary block needs it.
    bool saves_input{true};
    bool saves_output{};
    bool aliases_input{}; // A storage-preserving operation, e.g. a view or identity.
    // At the end of an interval, the last saved tensor can be reached
    // before dispatching the final operation. Interior blocks execute in full.
    std::optional<machine::Cost> replay_prefix{};
};

struct Segment {
    std::size_t begin{}, end{}; // Half-open range replayed as one non-reentrant checkpoint.

    auto operator<=>(const Segment&) const = default;
};

struct Schedule {
    std::vector<Segment> segments;
    // Forward plus extra replay; peak_bytes includes the replay high-water mark.
    machine::Cost cost;
    double retained_bytes{}; // At the end of forward, before backward starts.
};

// Original schedule first, then the nondominated latency/peak alternatives.
// Segments may abut. Each crosses only replayable blocks and replays at most once.
[[nodiscard]] std::vector<Schedule> plan(std::span<const Block> blocks);

// Price the additional executions of a concrete checkpoint schedule.
// The caller owns its live storage, which depends on the interval boundaries.
[[nodiscard]] machine::Cost with_replay(
    machine::Cost forward,
    std::span<const Block> blocks,
    std::span<const Segment> segments
);

} // namespace proofline::transformation::train_memory
