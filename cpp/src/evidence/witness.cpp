#include "proofline/witness.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace proofline::witness {
namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();

bool
same_component(double a, double b) noexcept {
    return a == b || (std::isnan(a) && std::isnan(b));
}

template <bool Complex>
double
magnitude(double real, double imaginary) noexcept {
    if constexpr (Complex) {
        return std::hypot(real, imaginary);
    }
    return std::abs(real);
}

template <bool Complex>
Result
scan(
    std::span<const double> reference,
    std::span<const double> candidate,
    Tolerances tolerances,
    std::size_t tail_rank,
    const Refine& refine
) {
    constexpr std::size_t stride = Complex ? 2 : 1;
    const std::size_t count = reference.size() / stride;
    const std::size_t middle = count / 2;
    if (tail_rank < middle || tail_rank >= count) {
        throw std::invalid_argument("tail_rank must be between the median and the last index");
    }

    Result result;
    // Matching elements implicitly contribute a zero. Deterministic replay
    // produces identical outputs frequently; a clean scan needs no scratch.
    std::vector<double> errors;
    const auto record_error = [&](double value) {
        if (errors.empty()) {
            errors.reserve(count);
        }
        errors.push_back(value);
    };
    for (std::size_t i = 0; i < count; ++i) {
        const double r = reference[stride * i];
        const double c = candidate[stride * i];
        const double ri = Complex ? reference[stride * i + 1] : 0.0;
        const double ci = Complex ? candidate[stride * i + 1] : 0.0;
        const bool ref_finite = std::isfinite(r) && std::isfinite(ri);
        const bool cand_finite = std::isfinite(c) && std::isfinite(ci);
        if (!ref_finite || !cand_finite) {
            result.ref_nan_count += std::isnan(r) || std::isnan(ri);
            result.ref_inf_count += std::isinf(r) || std::isinf(ri);
            result.nan_count += std::isnan(c) || std::isnan(ci);
            result.inf_count += std::isinf(c) || std::isinf(ci);
            result.ref_finite_cand_nonfinite_count += ref_finite;
            if (!same_component(r, c) || !same_component(ri, ci)) {
                record_error(infinity);
                // The first mismatching nonfinite outranks even an infinite finite-pair violation.
                if (result.nonfinite_mismatch_count++ == 0) {
                    result.max_abs_index = result.worst_index = i;
                    result.worst_abs_diff = infinity;
                    result.max_abs_diff = result.max_rel_diff = result.max_norm_violation =
                        infinity;
                }
            }
            continue;
        }
        if (r == c && ri == ci) {
            continue;
        }
        const double scale = magnitude<Complex>(r, ri);
        const double diff = magnitude<Complex>(c - r, ci - ri);
        const double tolerance = tolerances.absolute + tolerances.relative * scale;
        Metrics m;
        // Exact comparison matters where either side overflows or rounding of
        // subtraction, magnitude and multiply-add could change the inequality.
        constexpr double margin = 1e-13;
        if (!std::isfinite(diff)
            || !std::isfinite(tolerance)
            || !std::isfinite(scale)
            || (diff >= tolerance * (1.0 - margin) && diff <= tolerance * (1.0 + margin))) {
            m = refine(r, ri, c, ci);
        } else {
            m = {
                diff > tolerance,
                diff,
                scale > 0 ? diff / scale : infinity,
                tolerance > 0 ? diff / tolerance : infinity
            };
        }

        record_error(m.absolute);
        result.n_fail_finite += m.failed;
        result.underflow_flush_count +=
            m.failed && scale > 0 && scale < tolerances.min_normal && c == 0 && ci == 0;
        result.max_rel_diff = std::max(m.relative, result.max_rel_diff);
        if (m.absolute > result.max_abs_diff) {
            result.max_abs_index = i;
            result.max_abs_diff = m.absolute;
        }
        if (m.violation > result.max_norm_violation) {
            result.worst_index = i;
            result.worst_abs_diff = m.absolute;
            result.max_norm_violation = m.violation;
        }
    }

    if (result.max_norm_violation == 0) {
        result.worst_index = result.max_abs_index;
        result.worst_abs_diff = result.max_abs_diff;
    }
    const std::size_t zeros = count - errors.size();
    if (tail_rank < zeros) {
        return result;
    }
    const std::vector<double>::iterator tail = errors.begin() + (tail_rank - zeros);
    std::vector<double>::iterator first = errors.begin();
    if (middle >= zeros) {
        const std::vector<double>::iterator median = first + (middle - zeros);
        std::nth_element(first, median, errors.end());
        result.median_abs_diff = *median;
        first = median + 1;
    }
    if (tail_rank > middle) {
        std::nth_element(first, tail, errors.end());
    }
    result.tail_abs_diff = *tail;
    return result;
}
} // namespace

Result
compare(
    std::span<const double> reference,
    std::span<const double> candidate,
    bool complex_values,
    Tolerances tolerances,
    std::size_t tail_rank,
    const Refine& refine
) {
    if (reference.size() != candidate.size()
        || reference.empty()
        || (complex_values && reference.size() % 2 != 0)) {
        throw std::invalid_argument("expected nonempty equal-length buffers of whole values");
    }
    for (const double v : {tolerances.absolute, tolerances.relative, tolerances.min_normal}) {
        if (!std::isfinite(v) || v < 0) {
            throw std::invalid_argument("expected finite nonnegative tolerance parameters");
        }
    }
    if (!refine) {
        throw std::invalid_argument("exact arithmetic resolver is required");
    }
    return complex_values ? scan<true>(reference, candidate, tolerances, tail_rank, refine)
                          : scan<false>(reference, candidate, tolerances, tail_rank, refine);
}
} // namespace proofline::witness
