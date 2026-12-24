#include "proofline/graph.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace {
using namespace proofline::graph;
using namespace proofline::resources;

void
check(bool condition) {
    if (!condition) {
        throw std::runtime_error("graph cost invariant failed");
    }
}

void
malformed(std::vector<Node> nodes) {
    try {
        const Plan plan(nodes, {});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("malformed graph accepted");
}
} // namespace

int
main() {
    using namespace proofline::graph;
    const Machine device{1., 1., 1., 0.};
    const std::vector<Node> diamond{
        {0, {}, {}},
        {1, {.steps = 3., .gradient_steps = 1.}, {0}},
        {2, {.steps = 1., .gradient_steps = 6.}, {0}},
        {3, {}, {1, 2}},
    };
    const Plan model(diamond, {});
    const Estimate train = model.evaluate(device, Phase::TrainStore);
    check(train.forward_steps == 5. && train.backward_steps == 8. && train.steps == 13.);
    check(train.floor == 13. && train.stages == 15.);
    const std::vector<Node> reordered{
        {50, diamond[3].costs, {20, 40}},
        {10, diamond[0].costs, {}},
        {40, diamond[2].costs, {10}},
        {20, diamond[1].costs, {10}},
    };
    check(Plan(reordered, {}).evaluate(device, Phase::TrainStore).floor == train.floor);
    const std::array<Machine, 2> sweep{device, Machine{1., 1., 0.5, 0.}};
    const auto results = model.sweep(sweep, Phase::Forward);
    check(results[0].floor == 5. && results[1].floor == 2.5);
    check(model.evaluate(device, Phase::PersistentForward).floor == 1.);
    check(model.evaluate(device, Phase::PersistentTrain).floor == 2.);
    check(Plan({}, {}).evaluate(device, Phase::Forward).floor == 0.);

    const std::array<Node, 1> checkpoint{
        {{0, {.work = 4., .saved_bytes = 4., .recompute_work = 4.}, {}}}
    };
    const Plan plan(checkpoint, {});
    check(plan.evaluate(device, Phase::TrainRemat).work == 8.);
    check(plan.evaluate({1., 4., 1., 0.}, Phase::TrainRemat).work == 4.);
    // CE-10: TrainOptimal is always <= min(TrainStore, TrainRemat).
    const Estimate opt_est = plan.evaluate(device, Phase::TrainOptimal);
    check(opt_est.floor <= std::min(plan.evaluate(device, Phase::TrainStore).floor,
                                    plan.evaluate(device, Phase::TrainRemat).floor));

    // CE-1: Aliased GEMM (X @ X^T) vs distinct GEMM with exact -beta*P*M boundary.
    const GemmDesc distinct_gemm{.m = 32768., .n = 32768., .k = 32768., .batch = 1.,
                                 .b_a = 2., .b_b = 2., .b_c = 2., .aliased_ab = false};
    const GemmDesc aliased_gemm{.m = 32768., .n = 32768., .k = 32768., .batch = 1.,
                                .b_a = 2., .b_b = 2., .b_c = 2., .aliased_ab = true};
    const double q_distinct = gemm_io_exact(distinct_gemm, 96e6, 1.0, false, false);
    const double q_aliased = gemm_io_exact(aliased_gemm, 96e6, 1.0, false, false);
    check(q_aliased < 13.466e9); // Strictly below symmetric tiled actual (13.466 GB)
    check(q_distinct > 1.9 * q_aliased);

    // CE-2: Unmaterialized GEMM stream-B regime.
    const GemmDesc unmat_gemm{.m = 8860., .n = 8860., .k = 531., .batch = 1.,
                              .b_a = 2., .b_b = 2., .b_c = 2., .output_materialized = false};
    check(gemm_io_exact(unmat_gemm, 384. * 1024., 1.0, false, false) < 0.245e9);

    // CE-3 / CE-4 / CE-5 / CE-6: SDPA MLA, top-left causal, large-d unfused, and dV-only backward.
    const SdpaDesc mla{.batch = 1., .h_q = 32., .h_kv = 32., .n_q = 16384., .n_k = 16384.,
                       .d_q = 192., .d_v = 128., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.};
    check(sdpa_io_fwd_exact(mla, 384. * 1024., 1.0, false) < 9.395e9);
    const SdpaDesc tl_causal{.batch = 1., .h_q = 32., .h_kv = 4., .n_q = 1024., .n_k = 16384.,
                             .d_q = 128., .d_v = 128., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                             .causal = true, .bottom_right = false};
    check(sdpa_io_fwd_exact(tl_causal, 384. * 1024., 1.0, false) < 29.58e6);
    const SdpaDesc large_d{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 4096., .n_k = 4096.,
                           .d_q = 512., .d_v = 512., .b_q = 4., .b_k = 4., .b_v = 4., .b_o = 4.};
    check(sdpa_io_fwd_exact(large_d, 100. * 1024., 1.0, false) < 1.172e9);
    const SdpaDesc dv_only{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 4096., .n_k = 4096.,
                           .d_q = 64., .d_v = 64., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                           .g_q = false, .g_k = false, .g_v = true};
    const SdpaDesc full_bwd{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 4096., .n_k = 4096.,
                            .d_q = 64., .d_v = 64., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                            .g_q = true, .g_k = true, .g_v = true};
    const double q_dv = sdpa_io_bwd_exact(dv_only, 256. * 1024., 1.0, false, false);
    const double q_all = sdpa_io_bwd_exact(full_bwd, 256. * 1024., 1.0, false, false);
    check(q_dv < 0.4 * q_all); // Constant 4 vs 12 => ratio ~1/3

    // CE-7 / Unified K-tier GPU (Cold vs Warm) and CPU 3-level cache.
    const auto rtx5090_h = MemoryHierarchy::from_legacy_gpu(
        384. * 1024., 96e6, 6.5e12, 32. * 1024. * 1024. * 1024., 1.792e12, 170, 4.0, 56e9
    );
    const std::array<Node, 1> rmsnorm{
        {{0, {.work = 5. * 4096. * 1024., .traffic = 16777216., .steps = 1.}, {}}}
    };
    const Plan rms_plan(rmsnorm, {.inputs = 8388608., .parameters = 2048., .outputs = 8388608.});
    const Machine rtx_cold{209.5e12, 1.792e12, 0.93e-6, 10e-6, rtx5090_h, CacheRegime::Cold, true};
    const Machine rtx_warm{209.5e12, 1.792e12, 0.93e-6, 10e-6, rtx5090_h, CacheRegime::Warm, true};
    const Estimate e_cold = rms_plan.evaluate(rtx_cold, Phase::Forward);
    const Estimate e_warm = rms_plan.evaluate(rtx_warm, Phase::Forward);
    check(e_cold.binding_tier == "hbm" && std::abs(e_cold.floor * 1e6 - 9.363) < 0.05);
    check(e_warm.binding_tier == "l2" && std::abs(e_warm.floor * 1e6 - 2.581) < 0.05);

    const auto cpu_h = MemoryHierarchy::from_cpu_cache(
        96, 16. * 1024., 32. * 1024., 12e12, 1024. * 1024., 6e12, 32. * 1024. * 1024., 2e12, 12,
        512. * 1024. * 1024. * 1024., 460e9
    );
    const Machine epyc{5.5e12, 460e9, 2e-6, 15e-6, cpu_h, CacheRegime::Cold, true};
    const Estimate e_cpu = rms_plan.evaluate(epyc, Phase::Forward);
    check(e_cpu.tiers.size() == 4 && e_cpu.binding_tier == "dram");

    // CE-9: 6-field Boundary avoids 2*full on FrozenBackbone.
    const std::array<Node, 2> frozen_net{
        {
            {0, {.work = 1e9, .traffic = 34e6, .gradient_input = false, .gradient_parameter = false}, {}},
            {1, {.work = 1e6, .dx = 0., .dw = 1e6, .traffic = 1e6, .store_traffic = 1e6,
                 .remat_traffic = 1e6, .gradient_input = false, .gradient_parameter = true}, {0}},
        }
    };
    const Plan frozen_plan(
        frozen_net,
        {.inputs = 1e6, .parameters = 34.07e6, .outputs = 0.016e6,
         .diff_inputs = 0., .trainable_parameters = 0.52e6, .diff_outputs = 0.016e6,
         .has_grad_boundary = true}
    );
    const Estimate frozen_est = frozen_plan.evaluate(rtx_cold, Phase::TrainStore);
    check(frozen_est.compulsory < 37.6e6);

    malformed({{0, {}, {1}}, {1, {}, {0}}});
    malformed({{2, {}, {99}}});
    malformed({{1, {}, {}}, {1, {}, {}}});
    malformed({{0, {.work = -1.}, {}}});
}
