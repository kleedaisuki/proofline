#include <cassert>
#include <proofline/kernels/moe_search.hpp>
#include <stdexcept>

int
main() {
    using namespace proofline::kernels;

    const MoeSearch query{
        {1e12, 1e12, 1e12, 1e10, 1e-6, 80},
        {32, 64, 16, 1024, 255, 65536, 65536, 4, 256, 256, 0, 65536, 65536, true},
        {16},
        {64},
        {32, 64},
        {4, 8},
        {2, 3, 200},
        44,
        255,
        2,
        2,
    };
    const MoeProblem domain{32, 32, true, {1, 1}};
    const MoePlan plan = search_moe(query, domain, 1);
    assert(plan.useful_flops == 2 * 2 * 32 * 96);
    assert(plan.weight_bytes == 2 * 32 * 96 * 2);
    assert(plan.compulsory_bytes == plan.weight_bytes + 2 * 2 * 64 * 2);
    assert(plan.floor_seconds == 2e-6);
    assert(plan.attempted() == 36 && plan.feasible == 24 && plan.shared_rejections == 12);
    assert(plan.choices.size() == 1 && plan.choices.front().strategy == MoeStrategy::Grouped);
    assert(plan.choices.front().block_k == 32 && plan.choices.front().warps == 4);
    assert(plan.best_by_strategy[2]->seconds == 2 * plan.choices.front().seconds);
    assert(search_moe(query, domain, 100).choices.size() == 3);
    MoeSearch small = query;
    small.register_cap = 1;
    const MoePlan rejected = search_moe(small, domain, 3);
    assert(rejected.register_rejections == 36 && rejected.choices.empty());
    assert(!rejected.best_by_strategy[0]);
    return 0;
}
