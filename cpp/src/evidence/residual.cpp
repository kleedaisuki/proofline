#include <proofline/evidence/residual.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::evidence {

ResidualModel
fit_residual(std::span<const calibration::Sample> samples, ResidualPolicy policy) {
    if (!std::isfinite(policy.min_fit_gain_pct)
        || policy.min_fit_gain_pct < 0
        || !std::isfinite(policy.min_loo_gain_pct)
        || policy.min_loo_gain_pct < 0)
        throw std::invalid_argument("Residual gains must be finite and nonnegative");

    const calibration::Scores scores = calibration::cross_validate(samples, policy.bounds);
    const double raw = scores.raw_mape;
    const calibration::Fit identity{1., 0., raw, raw};
    ResidualModel result{ResidualMode::Identity, identity, raw, samples.size(), std::nullopt};
    if (samples.empty())
        return result;

    const auto [low, high] = std::minmax_element(
        samples.begin(),
        samples.end(),
        [](const calibration::Sample& a, const calibration::Sample& b) {
            return a.predicted < b.predicted;
        }
    );
    result.predicted_range_us.emplace(low->predicted, high->predicted);

    // In v2 sessions a challenger must beat the incumbent (including the minimum gain).
    // If the winner fails the training check, keep raw predictions, not the runner-up.
    if (samples.size() >= 2 && scores.median.loo_mape + policy.min_loo_gain_pct < raw) {
        result.mode = ResidualMode::MedianScale;
        result.fit = scores.median;
    }
    if (samples.size() >= 3
        && scores.affine.loo_mape + policy.min_loo_gain_pct < result.fit.loo_mape) {
        result.mode = ResidualMode::Affine;
        result.fit = scores.affine;
    }
    if ((result.fit.scale == 1. && result.fit.offset == 0.)
        || result.fit.train_mape + policy.min_fit_gain_pct >= raw) {
        result.mode = ResidualMode::Identity;
        result.fit = identity;
    }
    return result;
}

double
ResidualModel::predict_us(double raw_us) const {
    if (!std::isfinite(raw_us) || raw_us < 0.)
        throw std::invalid_argument("Predicted latency must be finite and nonnegative");
    if (mode == ResidualMode::Identity)
        return raw_us;
    // Keep the separate binary64 operations used by persisted Python sessions even
    // on targets where multiplication and addition normally contract into an FMA.
    const volatile double scaled = fit.scale * raw_us;
    const double adjusted = scaled + fit.offset;
    return std::isfinite(adjusted) ? std::max(0., adjusted) : 1e308;
}
} // namespace proofline::evidence
