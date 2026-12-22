#include <cassert>
#include <cmath>
#include <proofline/kernels/gemm_search.hpp>
using namespace proofline::kernels;

int
main() {
    using namespace proofline::schedule;
    const Machine device{
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 128, 1024, 227 * 1024, 228 * 1024, true},
        132,
        3.35e12,
        285e-9,
        6.6e13,
        1e-6
    };
    const GemmTarget target{
        device,
        {16, 8, 16},
        2.,
        9e14,
        10e12,
        50e6,
        0.,
        false,
        true,
        true,
        true,
        true,
        32,
        4
    };
    const BankPolicy banks{16, 16, 4, {{"xor", {3, 4, 3}}}};
    GemmPolicy policy{
        {{16, 32}, {32, 32}},
        {8, 16, 64},
        {1},
        {1, 2},
        {4},
        {12},
        {2},
        {Kind::data, Kind::split, Kind::specialized},
        32,
        2,
        2,
        64,
        3,
        .96,
        .93,
        .97,
        {{1024, .75}},
        {{64, .91}},
        {{16, 16}, {64, 64}},
        {{2048, 64}},
        128,
        128,
        {Metric::workspace, Metric::latency},
        {{1, 2, 4, 8}, 64, 8, .75, .95, 1e-6},
        {32, 32, 36, 4, 80, 96},
        2,
        64,
        .35,
        .5,
        20,
        1e-6
    };
    const GemmPlanner planner(target, policy, banks);
    const auto& layouts = planner.audits();
    assert(layouts.size() == 2 && layouts[0].k == 16 && layouts[0].padding == 8);
    assert(layouts[1].k == 64 && layouts[1].mode == "xor" && !layouts[1].padding);
    GemmRequest q{64, 128, 512, 1, 255, 1};
    const auto top = planner.search(q);
    assert(top.reference_m == 64 && top.reference_n == 64);
    assert(top.ranking.attempted == 20 && top.ranking.selected == 1);
    assert(!top.dominated_split);
    q.top_k = 0;
    q.exhaustive = true;
    q.split = false;
    q.specialize = false;
    const auto all = planner.search(q);
    assert(all.ranking.attempted == 8);
    assert(all.ranking.candidates.size() == all.ranking.feasible);
    for (const auto& row : all.ranking.candidates)
        assert(row.tile.strategy.kind == Kind::data);
    const auto proof = planner.feasibility(q, {0., 0.});
    assert(proof.witness && proof.enumeration.attempted == all.ranking.attempted);
    const auto latency = proof.enumeration.candidates.at(*proof.witness).latency_us;
    assert(planner.feasibility(q, {0., 0., latency}).witness == proof.witness);
    assert(!planner.feasibility(q, {0., 0., std::nextafter(latency, 0.)}).witness);
    // A changed source policy does not alter a prepared search.
    policy.block_k = {8};
    assert(GemmPlanner(target, policy, banks).search(q).ranking.attempted == 0);
    assert(planner.search(q).ranking.attempted == 8);
}
