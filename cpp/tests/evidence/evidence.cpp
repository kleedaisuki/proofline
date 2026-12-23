#include "proofline/evidence.hpp"

#include <array>
#include <limits>

int
main() {
    using namespace proofline::evidence;
    constexpr double invalid = std::numeric_limits<double>::quiet_NaN();
    const Intervals intervals{{8, 14}, {0, 3}, {2, 5}, {5, 6}, {1, 1}, {invalid, 5}};
    if (merge_intervals(intervals) != Intervals{{0, 6}, {8, 14}}
        || union_duration(intervals) != 12
        || overlap_duration(intervals, {{2, 5}, {3, 11}}) != 7) {
        return 1;
    }
    constexpr std::array<Event, 4> events{
        {{{3, 12}, 0, true}, {{2, 7}, 1, false}, {{-5, 0}, 0, true}, {{9, 11}, 0, true}}
    };
    const Timeline timeline = summarize(events, {{0, 5}, {6, 8}, {9, 12}});
    if (!timeline.clipped
        || !timeline.windowed
        || timeline.wall != 10
        || timeline.busy != 8
        || timeline.selected != 7
        || timeline.overlap != 3
        || timeline.selected_indices.size() != 2
        || timeline.groups.size() != 2
        || timeline.groups.front().duration != 9) {
        return 2;
    }
    const Attribution projection = attribute(4, 6, 8);
    if (projection.floor != 4
        || projection.excess != 4
        || projection.redundancy != 0
        || projection.residual != 0) {
        return 3;
    }
    return 0;
}
