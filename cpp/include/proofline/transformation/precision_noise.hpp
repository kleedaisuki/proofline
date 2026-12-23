#pragma once

#include "proofline/expression.hpp"

#include <optional>
#include <span>
#include <vector>

namespace proofline::transformation {

struct PrecisionNoise {
    double reduction;
    double accumulation_tile;
    double outlier_ratio;
    double crest;
    double tensor_penalty;
    double block_penalty;
    double svd_tail_scale;
    double svd_decay;
    double envelope_min;
    double envelope_max;
    double envelope_scale;
};

struct OperandNoise {
    double rms;
    bool quantized;
};

struct RecipeNoise {
    OperandNoise weight;
    OperandNoise activation;
    double block_size;
    double scale_multiplier;
    bool rotate;
    double accumulator_roundoff;
    double special_roundoff;
    bool kv_only;
    double amplification;
    double sparse_rms;
    std::optional<double> retained_rank_ratio;
    std::optional<double> rounding_bound;
};

struct ErrorEstimate {
    double rms;
    double envelope;
};

// Combine statistical noise with a separately derived rounding bound. The
// envelope is a model estimate, distinct from a certificate of that bound.
[[nodiscard]] std::vector<ErrorEstimate> estimate_noise(
    const PrecisionNoise& policy,
    const expression::Expression& variance,
    std::span<const RecipeNoise> recipes
);

} // namespace proofline::transformation
