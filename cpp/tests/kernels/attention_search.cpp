#include "proofline/kernels/attention_search.hpp"
#include <array>
#include <cassert>

int
main() {
    using namespace proofline::kernels;
    const AttentionGrid grid{{{16, 1}, {32, 1}}, {16}, {1, 2}, 1, 64, 8, 2, 12, 32, 2, true};
    const std::vector<AttentionShape> shapes = attention_shapes(grid);
    assert(shapes.size() == 2 && shapes.back().packed == 8 && shapes.back().split == 2);
    const AttentionSearch request{
        {1e12, 1e11, 1e11, 1e10, 0., 4},
        {32, 64, 16, 1024, 255, 65536, 65536, 4, 256, 256, 0, 5000., 65536., true},
        {{1, 2}, {1, 4}, 28., 256., 2, 1, .35, .7, .35, .5, 1., 1.},
        100000.,
        128.,
        true,
        false,
        16,
        16,
        2,
        2,
        65536.,
        1024.,
        8192.,
        512.,
        0.
    };
    const AttentionTasks tasks{1., 1., 1., 4., 4., 1024.};
    const std::array<AttentionPopulation, 1> profile{AttentionPopulation{
        {16, 16, 1, 8, 0., 0., true},
        tasks,
        {},
        2048.,
        32.,
        128.,
        1.,
        256.,
        0.,
        1.,
        0.
    }};
    const AttentionPlan result = search_attention(request, profile, 3);
    assert(result.attempted == 4 && result.feasible == 2 && result.choices.size() == 2);
    assert(result.rejected[1] == 2);
    assert(result.choices.front().allocation.stages == 1);
    assert(result.choices.front().timing.traffic_bytes == 9216.);
    assert(result.choices.front().timing.binding == "hbm_kv_bandwidth");
    const AttentionExtent extent{257, 63, 16, 2, 4, 8, true, false};
    const AttentionPopulation prefill =
        attention_population(extent, {32, 16, 1, 1, 0., 0., true}).value();
    assert(prefill.paired && prefill.active_query_elements == 8 * 65 * 16);
    assert(prefill.valid_keys == 8 * (32 + 63 + 63));
    assert(prefill.issued_pairs == 8 * 10 * 32 * 16);
    const AttentionPopulation sharded =
        attention_population(extent, {32, 16, 4, 1, 0., 0., true}).value();
    assert(!sharded.paired && sharded.merge_rows == 8 * (32 * 2 + 32 * 4 + 4));
    assert(sharded.minimum_merge_per_sm == 128);
    const AttentionExtent wide{1ull << 38, 1ull << 38, 128, 2, 4, 8, true, false};
    assert(!attention_population(wide, {32, 16, 1, 1, 0., 0., true}));
    const AttentionGeometry geometry{
        {1, 64, 16, 2, 8, 4, true, true},
        {16, 32},
        {1, 2},
        {{16, 0., 0., true}},
        12.,
        32.,
        2.
    };
    const auto schedule = schedule_attention(request, geometry, 2);
    assert(schedule && schedule->shapes.size() == 2);
    assert(schedule->plan.attempted == 8 && schedule->plan.feasible == 4);
    assert(schedule->plan.choices.size() == 2);
    const auto wide_result = schedule_attention(
        request,
        AttentionGeometry{
            {1ull << 38, 1ull << 38, 16, 2, 4, 4, true, false},
            {32},
            {1},
            {{16, 0., 0., true}},
            12.,
            32.,
            2.
        },
        2
    );
    assert(!wide_result);
}
