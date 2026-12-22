#include <algorithm>
#include <cassert>
#include <proofline/transformation/layout_study.hpp>

int
main() {
    using namespace proofline::transformation::layouts;
    using proofline::layout::View;
    using Dims = std::vector<std::int64_t>;
    const Target policy{1.e12, 0.5, 32, 32, 16, 128., 2.};
    const Dims shape{1, 32, 16, 16};
    const View raw{shape, Dims{8192, 256, 16, 1}, 2, 0};
    const View transposed{shape, Dims{8192, 256, 1, 16}, 2, 0};
    Views views;
    const Operand dense = views.describe(raw);
    const Operand permuted = views.describe(transposed);
    const Access spatial = inspect(raw, dense, policy);
    const Access irregular = inspect(transposed, permuted, policy);
    std::vector<Node> graph{
        {.id = 0,
         .name = "conv2d",
         .kind = "conv",
         .input = dense,
         .output = dense,
         .access = spatial,
         .groups = 1,
         .depthwise = false},
        {.id = 3,
         .name = "group_norm",
         .parents = {0},
         .input = dense,
         .output = permuted,
         .access = spatial},
        {.id = 6,
         .name = "copy_",
         .parents = {0, 42},
         .traffic = 3.e6,
         .input = dense,
         .second = permuted,
         .output = dense},
        {.id = 9,
         .name = "contiguous",
         .parents = {3},
         .traffic = 2.e6,
         .input = permuted,
         .output = dense,
         .access = irregular},
        {.id = 12,
         .name = "sdpa",
         .kind = "sdpa",
         .parents = {6, 9},
         .input = dense,
         .bhsd = true,
         .qkv = {9}},
        {.id = 15, .name = "sdpa", .kind = "sdpa", .parents = {9}, .input = dense, .bhsd = true},
        {.id = 18, .name = "masked_fill", .parents = {9}, .traffic = 6.e6, .input = dense},
    };
    for (int i = 0; i < 2; ++i) {
        const Study result = analyze(graph, policy);
        assert(result.channels_last->affected == 2);
        assert(!result.channels_last->activation_bytes.has_value());
        assert(result.channels_last->savings.copies == Ids{9});
        assert(result.attention->savings.copies == Ids{9});
        assert(result.attention->unverified == Ids{6});
        assert(result.attention->savings.microseconds == 2.5);
        assert(result.risks.size() == 1 && result.copy_bytes == 5.e6);
        assert(result.hotspots.size() == 2);
        assert(result.alignment.size() == 1 && result.alignment[0].id == 9);
        std::ranges::reverse(graph);
    }
}
