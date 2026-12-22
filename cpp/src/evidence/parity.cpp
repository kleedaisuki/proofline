#include "proofline/parity.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::parity {

Result
compare(
    std::span<const double> reference,
    std::span<const double> candidate,
    Tolerances tolerance
) {
    if (reference.size() != candidate.size()) {
        throw std::invalid_argument("parity requires equal sample counts");
    }
    if (!std::isfinite(tolerance.relative)
        || tolerance.relative < 0
        || !std::isfinite(tolerance.absolute)
        || tolerance.absolute < 0
        || !std::isfinite(tolerance.relative_denominator_floor)
        || tolerance.relative_denominator_floor <= 0) {
        throw std::invalid_argument(
            "expected finite nonnegative tolerances and positive relative denominator floor"
        );
    }

    Result result;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double r = reference[i];
        const double c = candidate[i];
        if (!std::isfinite(r) || !std::isfinite(c)) {
            return {.finite_inputs = false, .close = false};
        }
        if (r == c) {
            continue;
        }
        const double difference = std::abs(c - r);
        const double scale = std::abs(r);
        // PyTorch isclose rounds the multiplication before adding atol. FMA fusion
        // changes the verdict exactly on the acceptance boundary.
        const volatile double product = tolerance.relative * scale;
        const double allowed = tolerance.absolute + product;
        const double relative = difference / std::max(scale, tolerance.relative_denominator_floor);
        const double normalized =
            allowed > 0 ? difference / allowed : std::numeric_limits<double>::infinity();
        result.close &= std::isfinite(difference) && difference <= allowed;
        result.max_absolute = std::max(result.max_absolute, difference);
        result.max_relative = std::max(result.max_relative, relative);
        result.max_normalized = std::max(result.max_normalized, normalized);
    }
    return result;
}

} // namespace proofline::parity
