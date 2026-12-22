#include "proofline/transformation/precision_noise.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace proofline::transformation {

std::vector<ErrorEstimate>
estimate_noise(
    const PrecisionNoise& policy,
    const expression::Expression& variance,
    std::span<const RecipeNoise> recipes
) {
    if (!(policy.crest > 0) || !(policy.accumulation_tile > 0) || !(policy.reduction > 0))
        throw std::invalid_argument("Precision crest, tile and reduction must be positive");
    const double excess = std::max(0., policy.outlier_ratio / policy.crest - 1.);
    const double depth = std::sqrt(std::max(1., policy.reduction / policy.accumulation_tile) / 6.);
    const double fallback = std::max(
        policy.envelope_min,
        std::min(policy.envelope_max, std::sqrt(policy.reduction) * policy.envelope_scale)
    );
    std::vector<ErrorEstimate> result;
    result.reserve(recipes.size());
    for (const RecipeNoise& recipe : recipes) {
        // The outlier penalty applies only to activations. Microscaling
        // localizes it to the fraction of a reduction sharing a scale.
        const double block = recipe.block_size;
        const double penalty =
            block > 0 ? policy.block_penalty * std::sqrt(block / std::max(block, policy.reduction))
                      : policy.tensor_penalty;
        const double stretch = recipe.rotate ? 1. : 1. + excess * penalty;
        const double weight = recipe.weight.quantized ? recipe.weight.rms * recipe.scale_multiplier
                                                      : recipe.weight.rms;
        const double activation = recipe.activation.quantized
                                      ? recipe.activation.rms * stretch * recipe.scale_multiplier
                                      : recipe.activation.rms;
        const std::array<double, 5> frame{
            weight,
            activation,
            depth * recipe.accumulator_roundoff,
            recipe.special_roundoff,
            recipe.kv_only ? 1. : 0.
        };
        const double squared = variance.evaluate(frame);
        if (!std::isfinite(squared) || squared < 0)
            throw std::invalid_argument(
                "Invalid error variance at recipe " + std::to_string(result.size())
            );
        const double amplification = std::max(1., recipe.amplification);
        double rms = std::sqrt(squared) * amplification;
        std::optional<double> bound = recipe.rounding_bound;
        if (bound)
            *bound *= amplification;
        const auto truncate = [&](double tail) {
            rms = std::sqrt(rms * rms + tail * tail);
            if (bound)
                *bound = std::max(*bound, tail);
        };
        if (recipe.sparse_rms > 0)
            truncate(recipe.sparse_rms);
        if (recipe.retained_rank_ratio) {
            const double fraction = *recipe.retained_rank_ratio;
            truncate(
                std::sqrt(std::max(0., (1. - fraction) / (1. + policy.svd_decay * fraction)))
                * policy.svd_tail_scale
            );
        }
        double envelope = rms * fallback;
        if (bound) {
            envelope = recipe.weight.quantized || recipe.activation.quantized
                           ? *bound + std::sqrt(3.) * rms
                           : std::max(*bound, rms);
        }
        result.push_back({rms, envelope});
    }
    return result;
}

} // namespace proofline::transformation
