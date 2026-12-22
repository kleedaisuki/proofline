#include "proofline/evidence/paired.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace proofline::evidence::paired {
namespace {

double
residual(double a, double b, double sum) noexcept {
    if (a < b)
        std::swap(a, b);
    return b - (sum - a); // FastTwoSum, with nonnegative operands.
}

int
compare_block(double a, double b, double c, double d) noexcept {
    const double ab = a + b;
    const double cd = c + d;
    if (ab != cd)
        return ab > cd ? 1 : -1;
    // Both sums overflowed. Both addends on each side must then be large
    // enough that dividing by two is exact, even for the smaller addend.
    if (!std::isfinite(ab))
        return compare_block(a / 2, b / 2, c / 2, d / 2);
    const double x = residual(a, b, ab);
    const double y = residual(c, d, cd);
    return (x > y) - (x < y);
}

// Sign-test numerator: sum of binomial coefficients. Only small-integer
// multiply/divide and accumulation are needed; round once, even when the
// numerator is larger than binary64's maximum exponent.
using Words = std::vector<std::uint32_t>;

void
next_coefficient(Words& coefficient, std::uint32_t factor, std::uint32_t divisor) {
    std::uint64_t carry = 0;
    for (std::uint32_t& word : coefficient) {
        const std::uint64_t product = static_cast<std::uint64_t>(word) * factor + carry;
        word = static_cast<std::uint32_t>(product);
        carry = product >> 32;
    }
    if (carry)
        coefficient.push_back(static_cast<std::uint32_t>(carry));
    carry = 0;
    for (std::size_t i = coefficient.size(); i-- > 0;) {
        const std::uint64_t current = (carry << 32) + coefficient[i];
        coefficient[i] = static_cast<std::uint32_t>(current / divisor);
        carry = current % divisor;
    }
    if (coefficient.back() == 0)
        coefficient.pop_back();
}

void
accumulate(Words& total, const Words& term) {
    total.resize(std::max(total.size(), term.size()));
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < total.size(); ++i) {
        carry += total[i];
        if (i < term.size())
            carry += term[i];
        total[i] = static_cast<std::uint32_t>(carry);
        carry >>= 32;
    }
    if (carry)
        total.push_back(static_cast<std::uint32_t>(carry));
}

double
two_sided_tail(const Words& sum, std::uint32_t n) noexcept {
    const std::size_t bits = (sum.size() - 1) * 32 + std::bit_width(sum.back());
    // The true p-value is sum * 2^(1-n). Both mantissa width and subnormal
    // spacing set a lower bound on the number of bits to discard.
    const std::size_t drop =
        std::max(bits > 53 ? bits - 53 : 0, n > 1075 ? std::size_t(n - 1075) : 0);
    if (drop > bits)
        return 0.;
    const auto bit = [&](std::size_t i) -> unsigned { return (sum[i / 32] >> (i % 32)) & 1u; };
    std::uint64_t head = 0;
    for (std::size_t i = bits; i > drop; --i)
        head = (head << 1) | bit(i - 1);
    if (drop && bit(drop - 1)) {
        const std::size_t index = (drop - 1) / 32;
        const std::uint32_t mask = (1u << ((drop - 1) % 32)) - 1;
        const bool sticky = (sum[index] & mask)
                            || std::any_of(sum.begin(), sum.begin() + index, [](std::uint32_t w) {
                                   return w != 0;
                               });
        if (sticky || (head & 1))
            ++head;
    }
    return std::ldexp(static_cast<double>(head), 1 - static_cast<int>(n - drop));
}
} // namespace

Signs
block_signs(std::span<const double> baseline, std::span<const double> candidate) {
    if (baseline.size() != candidate.size() || baseline.size() % 2)
        throw std::invalid_argument("AB/BA sign test requires complete pairs of observations");
    Signs signs;
    for (std::size_t i = 0; i < baseline.size(); i += 2) {
        const double a = baseline[i];
        const double b = baseline[i + 1];
        const double c = candidate[i];
        const double d = candidate[i + 1];
        if (!(a > 0
              && b > 0
              && c > 0
              && d > 0
              && std::isfinite(a)
              && std::isfinite(b)
              && std::isfinite(c)
              && std::isfinite(d)))
            throw std::invalid_argument("paired latencies must be finite and positive");
        const int order = compare_block(a, b, c, d);
        signs.positive += order > 0;
        signs.negative += order < 0;
        signs.tied += order == 0;
    }
    return signs;
}

double
Signs::probability() const {
    const std::size_t k = std::min(positive, negative);
    if (std::max(positive, negative) - k <= 1)
        return 1.;
    if (positive > std::numeric_limits<std::uint32_t>::max()
        || negative > std::numeric_limits<std::uint32_t>::max() - positive)
        throw std::length_error("sign test exceeds 32-bit block index space");
    const auto n = static_cast<std::uint32_t>(positive + negative);
    Words term{1};
    Words total{1};
    for (std::uint32_t i = 1; i <= k; ++i) {
        next_coefficient(term, n - i + 1, i);
        accumulate(total, term);
    }
    return two_sided_tail(total, n);
}
} // namespace proofline::evidence::paired
