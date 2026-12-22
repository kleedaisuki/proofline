#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::calibration {
struct Sample {
    double predicted;
    double observed;
};

struct Constraints {
    double scale_min;
    double scale_max;
    double affine_min;
    double affine_max;
};

struct Fit {
    double scale;
    double offset;
    double train_mape;
    double loo_mape;
};

struct Scores {
    double raw_mape;
    Fit median;
    Fit affine;
};

// Each LOO fold predicts with the same six-decimal coefficients as a saved session.
[[nodiscard]] Scores cross_validate(std::span<const Sample> samples, Constraints bounds);

struct Candidate {
    std::size_t domain;
    double latency;
    std::optional<double> memory;
};

struct Frontier {
    std::vector<std::size_t> optimal;
    std::vector<std::size_t> dominated;
};

// Points omitted from both sets depend on how the unknown memory values are completed.
[[nodiscard]] Frontier classify(std::span<const Candidate> points);
} // namespace proofline::calibration
