#include "proofline/evidence/attribution.hpp"

#include <array>
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline::evidence;
    const std::array<Event, 4> events{{
        {{-8., -1.}, 3, true},
        {{1., 5.}, 2, false},
        {{4., 8.0001}, 4, false},
        {{0., 3.}, 3, true},
    }};
    const TraceAttribution trace =
        attribute_trace({events, {{0., 4.}, {4., 10.}, {5., 5.}}, {}, 1, ModelFloors{4., 3.}});
    assert(trace.steps == 2 && trace.wall_us == 5.);
    assert(trace.host_bubble_us == trace.idle_us);
    assert(trace.kernels.size() == 1 && trace.kernels.front().label == 2);
    assert(trace.kernels.front().share_pct < 37.);
    assert(trace.copies.sample_indices == std::vector<std::size_t>{3});
    assert(trace.copies.busy_us == 1.5 && trace.copies.exclusive_us == .5);
    assert(trace.model_gap && trace.model_gap->floor == 3. && trace.model_gap->redundancy == 1.);
    const TraceAttribution span = attribute_trace({events, {}, 5, 0, {}});
    assert(span.steps == 5 && !span.host_bubble_us && !span.model_gap && span.kernels.empty());
    const LiveAttribution replay = attribute_live({8., 4., {9., 7.}});
    assert(replay.dispatch_us == 4. && replay.model_gap.excess == 3.);
    const LiveAttribution eager = attribute_live({8., {}, {7., 4.}});
    assert(!eager.dispatch_us && eager.model_gap.residual == 1.);
    const FusionGap estimate = estimate_fusion_gap({7, 4, 4., 5., 1.e-6, 1.e12});
    assert(estimate.extra_launches == 3 && std::abs(estimate.total_us() - 6.) < 1.e-10);
    assert(estimate_fusion_gap({1, 4, 2., 5., 1.e-6, 1.e12}).total_us() == 0.);
}
