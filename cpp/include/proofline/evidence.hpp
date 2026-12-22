#pragma once

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace proofline::evidence {

// Half-open intervals in a common clock domain. Invalid or empty samples contribute no time.
using Interval = std::pair<double, double>;
using Intervals = std::vector<Interval>;

[[nodiscard]] bool valid_interval(const Interval& interval) noexcept;
[[nodiscard]] Intervals merge_intervals(Intervals intervals);
[[nodiscard]] double union_duration(Intervals intervals);
[[nodiscard]] double overlap_duration(Intervals left, Intervals right);

struct Event {
    Interval interval;
    std::size_t label;
    bool selected;
};

struct Group {
    std::size_t label;
    std::size_t count;
    double duration;
};

struct Timeline {
    double wall = 0;
    double busy = 0;
    double selected = 0;
    double overlap = 0;
    bool clipped = false;
    bool windowed = false;
    // Original sample indices preserve the relation to payloads owned by the caller.
    std::vector<std::size_t> selected_indices;
    // Per-label durations include concurrent streams. Order follows first *visible* call.
    std::vector<Group> groups;
};

// Account for any two classes of activity, optionally constrained to a union of windows.
[[nodiscard]] Timeline summarize(std::span<const Event> events, Intervals windows);

struct Attribution {
    double floor;
    double redundancy;
    double residual;
    double excess;
};

[[nodiscard]] Attribution attribute(double measured, double staged, double canonical);

} // namespace proofline::evidence
