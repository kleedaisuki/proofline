#pragma once

#include <proofline/calibration.hpp>

#include <cstddef>
#include <optional>
#include <span>
#include <utility>

namespace proofline::evidence {

struct ResidualPolicy {
    calibration::Constraints bounds;
    double min_fit_gain_pct;
    double min_loo_gain_pct;
};

enum class ResidualMode { Identity, MedianScale, Affine };

// Immutable prediction contract for a single revision of the observed samples.
// Training and leave-one-out errors describe this sample set, not future requests.
struct ResidualModel {
    ResidualMode mode;
    calibration::Fit fit;
    double raw_mape;
    std::size_t sample_count;
    std::optional<std::pair<double, double>> predicted_range_us;

    [[nodiscard]] double predict_us(double raw_us) const;
};

[[nodiscard]] ResidualModel
fit_residual(std::span<const calibration::Sample> samples, ResidualPolicy policy);

} // namespace proofline::evidence
