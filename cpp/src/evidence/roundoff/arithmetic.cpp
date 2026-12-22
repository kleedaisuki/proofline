#include "arithmetic.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace proofline::evidence::roundoff {
namespace {
using Word = std::uint32_t;
using Carry = std::uint64_t;
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53);
constexpr double infinity = std::numeric_limits<double>::infinity();

// A positive dyadic coefficient in radix 2^32. Even with 31 leading zero
// bits we retain 161 significant bits. A product of two binary64 inputs
// needs at most 106; only the accumulation study can lose low digits.
struct Dyadic {
    static constexpr int width = 6;
    std::array<Word, width> words{};
    int scale{}; // exponent in radix 2^32 of words[0]

    template <std::size_t N>
    static Dyadic
    normalize(const std::array<Word, N>& digits, int exponent) {
        int end = static_cast<int>(N);
        while (end && !digits[end - 1])
            --end;
        if (!end)
            return {};
        const int offset = end - width;
        Dyadic result;
        result.scale = exponent + offset;
        for (int i = std::max(offset, 0); i < end; ++i)
            result.words[i - offset] = digits[i];
        // Round discarded bits upward, including a carry past the leading word.
        for (int i = 0; i < offset; ++i) {
            if (!digits[i])
                continue;
            for (Word& word : result.words)
                if (++word)
                    return result;
            result.words.back() = 1;
            ++result.scale;
            break;
        }
        return result;
    }

    static Dyadic
    magnitude(double x) {
        int e;
        const double frac = std::frexp(std::abs(x), &e);
        const Carry m = static_cast<Carry>(std::ldexp(frac, 53));
        e -= 53;
        const int shift = e & 31;
        return normalize(
            std::array<Word, 3>{
                Word(m << shift),
                Word(m >> (32 - shift)),
                shift ? Word(m >> (64 - shift)) : 0
            },
            e >> 5
        );
    }

    friend Dyadic
    operator*(const Dyadic& a, const Dyadic& b) {
        std::array<Word, width * 2> digits{};
        for (int i = 0; i < width; ++i) {
            if (!a.words[i])
                continue;
            Carry carry = 0;
            for (int j = 0; j < width; ++j) {
                carry += Carry(a.words[i]) * b.words[j] + digits[i + j];
                digits[i + j] = Word(carry);
                carry >>= 32;
            }
            digits[i + width] = Word(carry);
        }
        return normalize(digits, a.scale + b.scale);
    }

    friend Dyadic
    operator+(const Dyadic& a, const Dyadic& b) {
        if (!a.words.back())
            return b;
        if (!b.words.back())
            return a;
        if (b.scale > a.scale)
            return b + a;
        const int offset = std::min(width, a.scale - b.scale);
        std::array<Word, width + 1> digits{};
        Carry carry = 0;
        for (int i = 0; i < offset; ++i)
            carry |= b.words[i] != 0;
        for (int i = 0; i < width; ++i) {
            carry += a.words[i];
            if (i + offset < width)
                carry += b.words[i + offset];
            digits[i] = Word(carry);
            carry >>= 32;
        }
        digits[width] = Word(carry);
        return normalize(digits, a.scale);
    }
};

// The least nonzero exact product is 2^-2148, and a sum of two maximal
// products and two addends is below 2^2050. Keep that entire range until
// subtraction: two near-identical overflowing sums can differ by one
// subnormal. This also handles a fused product whose residual underflows.
constexpr int base = -68;
using Digits = std::array<Word, 133>;

void
accumulate(Digits& sum, const Dyadic& term) {
    Carry carry = 0;
    for (int j = 0; j < Dyadic::width || carry; ++j) {
        if (j < Dyadic::width)
            carry += term.words[j];
        if (!carry)
            continue;
        Word& word = sum[term.scale - base + j];
        carry += word;
        word = Word(carry);
        carry >>= 32;
    }
}

struct Rounded {
    double lower, upper, nearest;
};

template <std::size_t N>
Rounded
round_magnitude(const std::array<Word, N>& digits, int scale) {
    int top = int(N) - 1;
    while (top >= 0 && !digits[top])
        --top;
    if (top < 0)
        return {};
    const int bits = top * 32 + int(std::bit_width(digits[top]));
    const int exponent = scale * 32;
    if (exponent + bits > 1024)
        return {std::numeric_limits<double>::max(), infinity, infinity};
    // Keep the 53 most significant bits, or fewer in the subnormal range.
    const int drop = std::max({bits - 53, -1074 - exponent, 0});
    const int first = drop / 32;
    const int shift = drop % 32;
    Carry m = 0;
    for (int j = top; j >= first; --j)
        m |=
            j == first ? Carry(digits[j]) >> shift : Carry(digits[j]) << ((j - first) * 32 - shift);
    const double lo = std::ldexp(double(m), exponent + drop);
    if (!drop)
        return {lo, lo, lo};
    const int halfway = (drop - 1) / 32;
    const Word mask = Word(1) << ((drop - 1) % 32);
    const bool high = halfway <= top && (digits[halfway] & mask);
    bool sticky = halfway <= top && (digits[halfway] & (mask - 1));
    for (int j = 0; j < halfway && j <= top && !sticky; ++j)
        sticky = digits[j] != 0;
    const double hi = high || sticky ? std::nextafter(lo, infinity) : lo;
    return {lo, hi, high && (sticky || (m & 1)) ? hi : lo};
}

struct ExactSum {
    Digits positive{}, negative{};

    void
    append(double x, double y = 1.) {
        if (x != 0. && y != 0.)
            accumulate(
                std::signbit(x) == std::signbit(y) ? positive : negative,
                y == 1. ? Dyadic::magnitude(x) : Dyadic::magnitude(x) * Dyadic::magnitude(y)
            );
    }

    std::pair<int, Rounded>
    finish() {
        int i = int(positive.size()) - 1;
        while (i >= 0 && positive[i] == negative[i])
            --i;
        if (i < 0)
            return {};
        const bool neg = negative[i] > positive[i];
        Digits& larger = neg ? negative : positive;
        const Digits& smaller = neg ? positive : negative;
        Carry borrow = 0;
        for (int j = 0; j <= i; ++j) {
            const Carry diff = Carry(larger[j]) - smaller[j] - borrow;
            larger[j] = Word(diff);
            borrow = diff >> 63;
        }
        // Equal high words cancel completely.
        std::fill(larger.begin() + i + 1, larger.end(), 0);
        return {neg ? -1 : 1, round_magnitude(larger, base)};
    }
};
} // namespace

Interval
fma(double x, double y, double z) {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        const double v = std::fma(x, y, z);
        return {v, v};
    }
    ExactSum sum;
    sum.append(x, y);
    sum.append(z);
    const auto [sign, rounded] = sum.finish();
    return sign < 0 ? Interval{-rounded.upper, -rounded.lower}
                    : Interval{rounded.lower, rounded.upper};
}

Interval
add(double x, double y) {
    return roundoff::fma(x, 1., y);
}

Interval
multiply(double x, double y) {
    return roundoff::fma(x, y, 0.);
}

Interval
sum_range(Interval a, Interval b) {
    return {add(a.lo, b.lo).lo, add(a.hi, b.hi).hi};
}

Interval
product_range(Interval a, Interval b, Interval c) {
    // Keep x*y+z fused until the directed conversion. In particular,
    // (1+2^-27)*(1-2^-27)-1 is exactly -2^-54, not zero.
    Interval result{infinity, -infinity};
    for (double x : {a.lo, a.hi}) {
        for (double y : {b.lo, b.hi}) {
            const Interval low = roundoff::fma(x, y, c.lo);
            const Interval high = c.lo == c.hi ? low : roundoff::fma(x, y, c.hi);
            result.lo = std::min(result.lo, low.lo);
            result.hi = std::max(result.hi, high.hi);
            if (b.lo == b.hi)
                break;
        }
        if (a.lo == a.hi)
            break;
    }
    return result;
}

Difference
margin(double a, double b, double x, double c, double d, double y) {
    for (const double value : {a, b, x, c, d, y})
        if (!std::isfinite(value))
            throw std::invalid_argument("roundoff margin requires finite coefficients");
    ExactSum sum;
    sum.append(a);
    sum.append(b, x);
    sum.append(-c);
    sum.append(-d, y);
    const auto [sign, rounded] = sum.finish();
    return {sign, sign < 0 ? -rounded.nearest : rounded.nearest};
}

std::optional<double>
accumulation_factor(std::uint64_t n, double unit) {
    if (!n || !unit)
        return 0.;
    const double log_est = double(n) * std::log1p(unit);
    if (unit < 0. || !std::isfinite(log_est) || log_est > 709.)
        return std::nullopt;
    // Compose excess factors directly: (1+a)(1+b)-1 = a+b+ab.
    // The usual pow(1+unit,n)-1 loses the entire fp64 unit at the first add.
    const Dyadic u = Dyadic::magnitude(unit);
    Dyadic theta = u;
    for (std::uint64_t mask = std::bit_floor(n) >> 1; mask; mask >>= 1) {
        theta = (theta + theta) + theta * theta;
        if (n & mask)
            theta = (theta + u) + theta * u;
    }
    return round_magnitude(theta.words, theta.scale).upper;
}
} // namespace proofline::evidence::roundoff
