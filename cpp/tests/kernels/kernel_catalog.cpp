#include <cassert>
#include <cmath>
#include <proofline/decimal.hpp>
#include <proofline/kernels/kernel_catalog.hpp>

using namespace proofline;

int
main() {
    const auto& h100 = resources::builtin_target("h100");
    const auto& v100 = resources::builtin_target("v100");
    const kernels::GemmRequest work{192, 2304, 5120, 1, 255, 3};
    // Same physical question and bundled policy as solve_gemm_schedule.
    const auto first = kernels::builtin_gemm(h100).search(work);
    assert(first.ranking.attempted == 1744 && first.ranking.feasible == 1537);
    const auto& winner = first.ranking.candidates.at(0);
    assert(winner.tile.strategy.kind == schedule::Kind::stream);
    assert(decimal::round_scaled(winner.latency_us, 1000.) == 9.270);
    const auto second = kernels::builtin_gemm(v100, "torch.bfloat16").search(work);
    assert(second.ranking.attempted == 752 && second.ranking.feasible == 652);
    assert(second.ranking.candidates.at(0).tile.strategy.kind == schedule::Kind::split);
    assert(kernels::builtin_launch(h100, {1., 5}).recommended().wall_us == 10.2);
    assert(kernels::builtin_launch(v100, {1., 5}).recommended().wall_us == 16.);
}
