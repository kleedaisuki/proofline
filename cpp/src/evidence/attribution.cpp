#include "proofline/evidence/attribution.hpp"
#include "proofline/decimal.hpp"

#include <algorithm>

namespace proofline::evidence {
namespace {

std::vector<KernelActivity>
most_active(const Timeline& timeline, double steps, std::size_t limit) {
    // Rank at the published precision and preserve first visible occurrence
    // on ties. Order only the requested prefix, retaining every label in the
    // denominator: concurrent streams can account for more than wall time.
    struct Rank {
        std::size_t index;
        double duration;
    };

    const std::size_t count = std::min(limit, timeline.groups.size());
    if (count == 0)
        return {};
    std::vector<Rank> ranks;
    ranks.reserve(timeline.groups.size());
    double total = 0;
    for (const Group& group : timeline.groups) {
        total += group.duration;
        ranks.push_back({ranks.size(), decimal::round_scaled(group.duration / steps, 1000.)});
    }
    std::partial_sort(
        ranks.begin(),
        ranks.begin() + count,
        ranks.end(),
        [](const Rank& a, const Rank& b) {
            return a.duration == b.duration ? a.index < b.index : a.duration > b.duration;
        }
    );
    std::vector<KernelActivity> activities;
    activities.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const Group& group = timeline.groups[ranks[i].index];
        activities.push_back(
            {group.label,
             static_cast<double>(group.count) / steps,
             group.duration / steps,
             100. * group.duration / std::max(total, 1.e-9),
             group.duration / std::max(timeline.busy, 1.e-9)}
        );
    }
    return activities;
}

} // namespace

TraceAttribution
attribute_trace(TraceRequest request) {
    // Touching and overlapping windows count separately for step averaging.
    // The interval engine merges them for wall-time and concurrent coverage.
    std::erase_if(request.windows, [](const Interval& w) { return !valid_interval(w); });
    const std::size_t steps =
        std::max<std::size_t>(1, request.steps.value_or(request.windows.size()));
    const double divisor = static_cast<double>(steps);
    Timeline timeline = summarize(request.samples, std::move(request.windows));
    const double wall = timeline.wall / divisor;
    const double busy = timeline.busy / divisor;
    const double idle = std::max(0., wall - busy);
    std::optional<Attribution> gap;
    if (request.model) {
        gap = attribute(busy, request.model->staged_us, request.model->canonical_us);
    }
    return {
        steps,
        wall,
        busy,
        idle,
        timeline.windowed ? std::optional<double>(idle) : std::nullopt,
        {std::move(timeline.selected_indices),
         timeline.clipped,
         timeline.selected / divisor,
         timeline.overlap / divisor,
         std::max(0., timeline.selected - timeline.overlap) / divisor},
        most_active(timeline, divisor, request.kernel_limit),
        gap,
    };
}

LiveAttribution
attribute_live(LiveMeasurement sample) {
    const double measured = sample.replay_us.value_or(sample.eager_us);
    std::optional<double> dispatch;
    if (sample.replay_us) {
        dispatch = std::max(0., sample.eager_us - measured);
    }
    return {dispatch, attribute(measured, sample.model.staged_us, sample.model.canonical_us)};
}

FusionGap
estimate_fusion_gap(FusionObservation observation) {
    const std::size_t extra =
        observation.launches - std::min(observation.launches, observation.canonical_nodes);
    const double spill_mb =
        std::max(0., 2. * observation.intermediate_mb - observation.canonical_traffic_mb);
    return {
        extra,
        static_cast<double>(extra) * observation.launch_seconds * 1.e6,
        spill_mb * 1.e6 / std::max(observation.bytes_per_second, 1.e-9) * 1.e6
    };
}

} // namespace proofline::evidence
