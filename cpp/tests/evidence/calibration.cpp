#include <array>
#include <cassert>
#include <cmath>
#include <proofline/calibration.hpp>
#include <proofline/decimal.hpp>
#include <proofline/resources/memory_tier.hpp>
#include <vector>

int
main() {
    using namespace proofline::calibration;
    using namespace proofline::resources;
    using proofline::decimal::round_scaled;
    assert(round_scaled(2.675, 100.) == 2.67);
    assert(round_scaled(0.125, 100.) == 0.12);
    assert(round_scaled(-0.375, 100.) == -0.38);
    assert(round_scaled(1e308, 1e6) == 1e308);
    constexpr Constraints policy{0.1, 20.0, 0.05, 20.0};
    const std::array<Sample, 4> affine{{{10, 15}, {20, 28}, {30, 41}, {40, 54}}};
    const Scores scores = cross_validate(affine, policy);
    assert(scores.affine.scale == 1.3);
    assert(scores.affine.offset == 2.0);
    assert(scores.affine.loo_mape < 1e-11);
    assert(scores.median.loo_mape > scores.affine.loo_mape);

    // Relative-WLS resists large-latency outliers that blow up raw-us OLS.
    const std::array<Sample, 5> skewed{
        {{3.0, 3.6}, {6.0, 7.2}, {10.0, 12.0}, {20.0, 24.0}, {1000.0, 1500.0}}
    };
    const Scores skewed_scores = cross_validate(skewed, policy);
    assert(skewed_scores.affine.loo_mape < 25.0);

    const std::array<Sample, 4> extreme{{{1e-200, 1e200}, {2e-200, 2e200}, {1e308, 1e308}, {1, 1}}};
    const Scores bounded = cross_validate(extreme, policy);
    assert(std::isfinite(bounded.affine.loo_mape));
    const std::array<Candidate, 5> partial{
        {{0, 1.0, 0.0},
         {0, 1.0, std::nullopt},
         {0, 2.0, std::nullopt},
         {1, 1.0, 1.0},
         {1, 1.0, std::nullopt}}
    };
    const Frontier frontier = classify(partial);
    assert(frontier.optimal == std::vector<std::size_t>{0});
    assert(frontier.dominated == std::vector<std::size_t>{2});

    // Phase 2C: K-Tier Log-MAP calibration, Laplace covariance, Group-LOO, and Tri-State Gate.
    const MemoryHierarchy gpu = MemoryHierarchy::from_legacy_gpu(
        128.0 * 1024.0, 4.0 * 1024.0 * 1024.0, 1120e9, 8.0 * 1024.0 * 1024.0 * 1024.0, 448e9, 46,
        1.0, 0.0, 90e-9, 300e-9, 0.0, false
    );
    const StepDemand s_l2 = step_from_hierarchy(
        gpu, 1.0, 1.0e6, 1.0e6, 1.0e6, 46.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        LaunchRegime::GraphReplay, CacheRegime::Warm
    );
    const StepDemand s_dram = step_from_hierarchy(
        gpu, 1.0, 64.0e6, 64.0e6, 64.0e6, 46.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        LaunchRegime::GraphReplay, CacheRegime::Warm
    );
    // 1 MB working set fits in 4 MB L2 (tiny DRAM traffic), 64 MB spills to DRAM.
    assert(s_l2.tier_t_us[2] < s_l2.tier_t_us[1]);
    assert(s_dram.tier_t_us[2] > s_dram.tier_t_us[1]);

    // CPU 3-level cache hierarchy also resolves cleanly through the exact same K-tier routine.
    const MemoryHierarchy cpu = MemoryHierarchy::from_cpu_cache(
        16, 16e3, 32e3, 2000e9, 1e6, 1000e9, 32e6, 500e9, 2, 128e9, 100e9
    );
    const StepDemand s_cpu = step_from_hierarchy(
        cpu, 5.0, 8.0e6, 8.0e6, 8.0e6, 16.0, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        LaunchRegime::EagerHost, CacheRegime::Warm
    );
    assert(s_cpu.tier_t_us[1] > 0.0 && s_cpu.tier_t_us[2] < s_cpu.tier_t_us[1]);

    // Fit synthetic ground truth with 5-DOF Log-MAP and verify tight Group-LOO recovery.
    CalibratedProfile truth;
    truth.theta = {std::log(1.30), std::log(1.12), std::log(1.25), std::log(1.05), std::log(1.10)};
    std::vector<ProgramDemand> progs;
    std::vector<double> obs;
    const std::array<std::array<double, 5>, 8> feats{{
        {40.0, 2.0, 3.0, 1.0, 1.0},
        {4.0, 35.0, 5.0, 1.0, 2.0},
        {3.0, 2.0, 28.0, 1.0, 1.0},
        {2.0, 1.0, 2.0, 6.0, 0.5},
        {1.5, 2.0, 2.0, 1.0, 20.0},
        {25.0, 22.0, 10.0, 2.0, 3.0},
        {15.0, 15.0, 18.0, 3.0, 8.0},
        {60.0, 45.0, 30.0, 2.0, 4.0},
    }};
    for (std::size_t i = 0; i < feats.size(); ++i) {
        StepDemand st;
        st.t_compute_us = feats[i][0];
        st.tier_t_us = {0.0, feats[i][2], feats[i][1], 0.0};
        st.launches = feats[i][3];
        st.launch_base_us = 1.0;
        st.t_span_us = feats[i][4];
        ProgramDemand pd{"shape_" + std::to_string(i), {st}};
        progs.push_back(pd);
        obs.push_back(predict(truth, pd).us);
    }
    const FitOptions opts{};
    const CalibratedProfile fitted = fit_log_map(progs, obs, opts);
    assert(fitted.converged);
    assert(fitted.n_samples == 8 && fitted.n_groups == 8);
    assert(fitted.train_mape_pct < 3.0);
    assert(fitted.group_loo_mape_pct < 5.0);
    assert(std::abs(std::exp(fitted.theta[0]) - 1.30) < 0.08);
    assert(std::abs(std::exp(fitted.theta[1]) - 1.12) < 0.08);

    // Tri-state uncertainty gate: clear win -> Accept, borderline -> ProbeRecommended, loss -> Reject.
    const ProgramDemand fast_ref{"g", {StepDemand{50.0, {0.0, 5.0, 5.0, 0.0}, 0.0, 0.0, 2.0, 1.0}}};
    const ProgramDemand clear_win{"g", {StepDemand{15.0, {0.0, 3.0, 3.0, 0.0}, 0.0, 0.0, 1.0, 1.0}}};
    const ProgramDemand tiny_diff{"g", {StepDemand{49.0, {0.0, 5.0, 5.0, 0.0}, 0.0, 0.0, 2.0, 1.0}}};
    const ProgramDemand clear_loss{"g", {StepDemand{95.0, {0.0, 10.0, 10.0, 0.0}, 0.0, 0.0, 2.0, 1.0}}};
    CalibratedProfile uncertain = fitted;
    uncertain.sigma_res = 0.15;
    assert(compare(uncertain, fast_ref, clear_win, 1.0).action == DecisionAction::Accept);
    assert(compare(uncertain, fast_ref, tiny_diff, 1.0).action == DecisionAction::ProbeRecommended);
    assert(compare(uncertain, fast_ref, clear_loss, 1.0).action == DecisionAction::Reject);
}
