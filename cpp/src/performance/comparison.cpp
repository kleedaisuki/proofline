#include "proofline/performance/comparison.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace proofline::performance {
namespace {

// Only the products needed for a cross multiplication and subtraction.
// Multipliers are bounded by binary64 scales or a finite budget, even for
// arbitrary-precision counters. No division or normalization by GCD is needed.
void
trim(Magnitude& n) {
    while (!n.empty() && n.back() == 0)
        n.pop_back();
}

Magnitude
shift(std::uint64_t value, unsigned bits) {
    if (!value)
        return {};
    Magnitude result(bits / 8, 0);
    value <<= bits % 8; // At most a 54-bit significand.
    while (value) {
        result.push_back(static_cast<std::uint8_t>(value));
        value >>= 8;
    }
    return result;
}

Magnitude
multiply(const Magnitude& a, const Magnitude& b) {
    if (a.empty() || b.empty())
        return {};
    if (b.size() == 1 && b.front() == 1)
        return a;
    Magnitude product(a.size() + b.size());
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (!b[i])
            continue;
        unsigned carry = 0;
        for (std::size_t j = 0; j < a.size(); ++j) {
            unsigned next = product[i + j] + a[j] * b[i] + carry;
            product[i + j] = static_cast<std::uint8_t>(next);
            carry = next >> 8;
        }
        product[i + a.size()] = static_cast<std::uint8_t>(carry);
    }
    trim(product);
    return product;
}

int
order(const Magnitude& a, const Magnitude& b) {
    if (a.size() != b.size())
        return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i > 0; --i) {
        if (a[i - 1] != b[i - 1])
            return a[i - 1] < b[i - 1] ? -1 : 1;
    }
    return 0;
}

int
order(const SignedRatio& a, const SignedRatio& b) {
    if (a.negative != b.negative)
        return a.negative ? -1 : 1;
    const int magnitude =
        order(multiply(a.numerator, b.denominator), multiply(a.denominator, b.numerator));
    return a.negative ? -magnitude : magnitude;
}

Magnitude
difference(Magnitude greater, const Magnitude& lesser) {
    unsigned borrow = 0;
    for (std::size_t i = 0; i < greater.size(); ++i) {
        const unsigned subtrahend = borrow + (i < lesser.size() ? lesser[i] : 0u);
        borrow = greater[i] < subtrahend;
        greater[i] = static_cast<std::uint8_t>(greater[i] - subtrahend);
    }
    trim(greater);
    return greater;
}

bool
overflows(const SignedRatio& value) {
    // The binary64 midpoint between the maximum finite number and 2^1024
    // rounds upward (ties to even). Ratios of either sign use the same test.
    if (value.numerator.size() < value.denominator.size() + 127)
        return false;
    static const Magnitude midpoint = shift((1ull << 54) - 1, 970);
    return order(value.numerator, multiply(value.denominator, midpoint)) >= 0;
}

MetricChange
change(std::size_t index, const SignedRatio& a, const SignedRatio& b) {
    Magnitude left = multiply(a.numerator, b.denominator);
    Magnitude right = multiply(b.numerator, a.denominator);
    const bool negative = order(right, left) < 0;
    Magnitude magnitude = negative ? difference(left, right) : difference(std::move(right), left);
    SignedRatio delta{std::move(magnitude), multiply(a.denominator, b.denominator), negative};
    if (left.empty() && !delta.numerator.empty())
        return {index, std::move(delta), std::nullopt, ChangeStatus::ZeroBaseline};
    SignedRatio percent{
        multiply(delta.numerator, {100}),
        left.empty() ? Magnitude{1} : std::move(left),
        negative
    };
    if (overflows(percent))
        return {index, std::move(delta), std::nullopt, ChangeStatus::Overflow};
    return {index, std::move(delta), std::move(percent), ChangeStatus::Defined};
}

bool
valid_pair(const MetricPair& metric) {
    return metric.baseline
           && metric.candidate
           && metric.baseline->value()
           && metric.candidate->value()
           && !metric.baseline->value()->negative
           && !metric.candidate->value()->negative;
}

bool
precedes(std::size_t priority, std::size_t incumbent) {
    return priority != 0 && (incumbent == 0 || priority < incumbent);
}
} // namespace

Reading::Reading(double value) {
    static_assert(
        std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53
    );
    if (!std::isfinite(value))
        return;
    if (value == 0) {
        value_.emplace();
        return;
    }
    int exponent = 0;
    const double mantissa = std::frexp(std::abs(value), &exponent);
    std::uint64_t significand = static_cast<std::uint64_t>(std::ldexp(mantissa, 53));
    exponent -= 53;
    while ((significand & 1) == 0) {
        significand >>= 1;
        ++exponent;
    }
    value_ = SignedRatio{
        shift(significand, std::max(0, exponent)),
        shift(1, std::max(0, -exponent)),
        value < 0
    };
}

Reading::Reading(Magnitude integer, bool negative) {
    trim(integer);
    negative = negative && !integer.empty();
    value_ = SignedRatio{std::move(integer), {1}, negative};
}

ComparisonResult
compare(const ComparisonRequest& request) {
    const SignedRatio* limit = request.limit_pct ? request.limit_pct->value() : nullptr;
    if (request.limit_pct && (!limit || overflows(*limit)))
        throw std::invalid_argument("max_regression_pct must be finite");

    ComparisonResult result;
    result.gated = limit != nullptr;
    if (request.baseline_error || request.candidate_error) {
        result.reason = GateReason::IncompleteTrace;
        return result;
    }
    // A configured gate anchors to the baseline before rejecting values:
    // dropping the winning metric must not promote a cheaper secondary one.
    std::optional<std::size_t> primary;
    const auto& metrics = request.metrics;
    for (std::size_t i = 0; i < metrics.size(); ++i) {
        const MetricPair& metric = metrics[i];
        if (!metric.baseline || (!metric.candidate && !limit))
            continue;
        if (request.primary) {
            if (metric.key == *request.primary)
                primary = i;
        } else if (!primary || precedes(metric.priority, metrics[*primary].priority)) {
            primary = i;
        }
    }

    result.primary = primary ? std::optional(metrics[*primary].key) : request.primary;
    if (result.primary)
        result.reason = GateReason::MissingPrimary;
    std::unordered_set<std::string> labels;
    if (primary && valid_pair(metrics[*primary]))
        labels.insert(metrics[*primary].label);
    for (std::size_t i = 0; i < metrics.size(); ++i) {
        const MetricPair& metric = metrics[i];
        if (!metric.baseline || !metric.candidate)
            continue;
        if (!valid_pair(metric)) {
            result.rejected.push_back(i);
            if (primary == i)
                result.reason = GateReason::InvalidPrimary;
            continue;
        }
        if (primary != i && !labels.insert(metric.label).second)
            continue;
        const MetricChange& row = result.changes.emplace_back(
            change(i, *metric.baseline->value(), *metric.candidate->value())
        );
        if (primary != i)
            continue;
        if (!row.percent) {
            result.reason = row.status == ChangeStatus::Overflow ? GateReason::Overflow
                                                                 : GateReason::ZeroBaseline;
            continue;
        }
        result.reason = GateReason::Comparable;
        result.regression_pct = row.percent;
        SignedRatio& regression = *result.regression_pct;
        if (metric.higher_is_better && !regression.numerator.empty())
            regression.negative = !regression.negative;
        if (limit)
            result.ordering = order(regression, *limit);
    }
    result.passed = !limit || (result.ordering && *result.ordering <= 0);
    return result;
}

} // namespace proofline::performance
