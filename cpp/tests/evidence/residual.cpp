#include <proofline/evidence/residual.hpp>

#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

int
main() {
    using namespace proofline::evidence;
    using proofline::calibration::Sample;
    constexpr ResidualPolicy policy{{0.1, 20., 0.05, 20.}, 0., 0.};

    const ResidualModel cold = fit_residual({}, policy);
    assert(!cold.predicted_range_us);
    assert(cold.predict_us(1.e-300) == 1.e-300);

    const std::array<Sample, 2> ratio{{{20., 40.}, {10., 20.}}};
    const ResidualModel scale = fit_residual(ratio, policy);
    assert(scale.mode == ResidualMode::MedianScale);
    assert(scale.predict_us(2.) == 4.);
    assert(scale.predict_us(1.e308) == 1.e308);
    assert(scale.predicted_range_us == std::make_pair(10., 20.));
    assert(fit_residual(ratio, {policy.bounds, 0., 50.}).mode == ResidualMode::Identity);
    assert(fit_residual(ratio, {policy.bounds, 50., 0.}).mode == ResidualMode::Identity);

    const std::array<Sample, 4> affine{{{10., 15.}, {20., 28.}, {30., 41.}, {40., 54.}}};
    const ResidualModel model = fit_residual(affine, policy);
    assert(model.mode == ResidualMode::Affine);
    assert(model.predict_us(0.) == 2.);
    assert(model.predict_us(100.) == 132.);

    // Under relative-WLS, a single large-ratio observation can still make the full-sample
    // affine MAPE worse than raw even though affine wins LOO. The ranked-out median must
    // never be silently promoted when the LOO winner fails the full-sample training check.
    const std::array<Sample, 4> leverage{{{15., 75.}, {25., 27.5}, {40., 36.}, {50., 55.}}};
    const proofline::calibration::Scores scores =
        proofline::calibration::cross_validate(leverage, policy.bounds);
    assert(scores.median.train_mape < scores.raw_mape);
    assert(scores.affine.train_mape > scores.raw_mape);
    assert(
        scores.affine.loo_mape < scores.median.loo_mape && scores.median.loo_mape < scores.raw_mape
    );
    assert(fit_residual(leverage, policy).mode == ResidualMode::Identity);

    bool threw = false;
    try {
        (void)fit_residual(affine, {policy.bounds, 0., std::numeric_limits<double>::quiet_NaN()});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}
