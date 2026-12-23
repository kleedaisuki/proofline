#include <cassert>
#include <proofline/kernels/moe_catalog.hpp>
#include <proofline/resources/catalog.hpp>

int
main() {
    using namespace proofline;
    const kernels::MoeProblem problem{256, 512, true, {17, 0, 16, 0}};
    const auto& h100 = resources::builtin_target("h100");
    const auto grouped = kernels::search_moe(h100, problem);
    assert(grouped.attempted() == 432 && grouped.feasible == 414);
    assert(grouped.choices.size() == 3);
    const auto& best = grouped.choices.front();
    assert(best.block_m == 16 && best.block_n == 64 && best.block_k == 32);
    assert(best.warps == 4 && best.stages == 2 && best.smem_bytes == 10240);
    assert(best.seconds == 2e-6 && best.waste == 31.25);
    const auto mixed = kernels::search_moe(h100, problem, 1, "torch.bfloat16", "INT4");
    assert(mixed.choices.size() == 1 && mixed.choices.front().smem_bytes == 4096);
    assert(mixed.weight_bytes * 4 == grouped.weight_bytes);
    const auto sync = kernels::search_moe(resources::builtin_target("v100"), problem);
    assert(sync.attempted() == 288 && sync.feasible == 276 && sync.choices.front().stages == 1);
}
