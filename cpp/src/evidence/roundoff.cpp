#include "proofline/evidence/roundoff.hpp"
#include "roundoff/arithmetic.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace proofline::evidence::roundoff {
namespace {

using Count = std::uint64_t;
using std::to_string;
constexpr double infinity = std::numeric_limits<double>::infinity();

std::string
number(double x, int digits = 6) {
    char text[64];
    const auto converted =
        std::to_chars(text, text + sizeof(text), x, std::chars_format::general, digits);
    return std::string(text, converted.ptr);
}

std::optional<double>
finite(double x) {
    if (std::isfinite(x))
        return x;
    return {};
}

void
validate(const Format& format) {
    if (format.significand_bits < 1
        || format.significand_bits > 1074
        || format.min_normal_exponent < -1074
        || format.min_normal_exponent > 1023
        || !std::isfinite(format.maximum)
        || format.maximum < std::ldexp(1., format.min_normal_exponent))
        throw std::invalid_argument("Invalid floating-point format " + format.name);
}

Bound
invalid(
    const Format& format,
    std::string issue,
    bool overflow = true,
    bool proved = false,
    double lo = infinity,
    double hi = infinity
) {
    return {format.name, Failure{std::move(issue), overflow, proved, finite(lo), finite(hi)}};
}

Bound
rounded(const Format& format, const Envelope& raw, double ulps = 1.) {
    if (!std::isfinite(raw.lo)
        || !std::isfinite(raw.hi)
        || !std::isfinite(raw.absolute)
        || !std::isfinite(raw.relative))
        return invalid(format, "non-finite intermediate value or error in " + format.name);
    const double limit = format.maximum;
    const double perturbed = raw.magnitude() * (1. + raw.relative) + raw.absolute;
    if (perturbed > limit || raw.magnitude() > limit) {
        const double minimum =
            raw.lo <= 0. && raw.hi >= 0. ? 0. : std::min(std::abs(raw.lo), std::abs(raw.hi));
        // Compare the exact distance to max, not max + half ULP rounded
        // down to max (possible when the output itself is binary64).
        const double half_ulp = std::ldexp(1., std::ilogb(limit) - format.significand_bits);
        const bool proved = minimum > limit && minimum - limit >= half_ulp;
        return invalid(
            format,
            "overflow: perturbed magnitude "
                + number(perturbed)
                + " exceeds "
                + format.name
                + " max_val ("
                + number(limit)
                + ")",
            true,
            proved,
            raw.lo,
            raw.hi
        );
    }
    const double u = format.unit() * ulps;
    const double absolute = (1. + u) * raw.absolute + format.subnormal_floor();
    const double relative = raw.relative + u + raw.relative * u;
    if (!std::isfinite(absolute) || !std::isfinite(relative))
        return invalid(
            format,
            "error bound overflow in " + format.name,
            true,
            false,
            raw.lo,
            raw.hi
        );
    return {format.name, Envelope{raw.lo, raw.hi, absolute, relative}};
}

Bound
convert(const Bound& value, const Format& source, const Format& destination) {
    if (value.failure() || source.name == destination.name)
        return value;
    if (destination.covers(source))
        return {destination.name, *value.envelope()};
    return rounded(destination, *value.envelope());
}

Bound
product(const Format& fmt, const Envelope& a, const Envelope& b) {
    const auto [lo, hi] = product_range({a.lo, a.hi}, {b.lo, b.hi});
    const double ma = a.magnitude(), mb = b.magnitude();
    const double da = a.absolute, db = b.absolute;
    return rounded(
        fmt,
        {lo,
         hi,
         da * mb + db * ma + da * db + da * b.relative * mb + db * a.relative * ma,
         a.relative + b.relative + a.relative * b.relative}
    );
}

Bound
sum(const Format& fmt, const Envelope& a, const Envelope& b, bool subtract = false) {
    const auto [lo, hi] =
        sum_range({a.lo, a.hi}, subtract ? Interval{-b.hi, -b.lo} : Interval{b.lo, b.hi});
    return rounded(fmt, {lo, hi, a.error() + b.error()});
}

Bound
exponential(const Envelope& x, const Format& output, const Format& work, bool approximate) {
    const std::string op = approximate ? "ex2_approx" : "exp";
    const double log_base = approximate ? std::numbers::ln2 : 1.;
    const double limit = std::log(work.maximum) / log_base;
    const double argument = x.hi + x.error();
    if (argument > limit)
        return invalid(
            output,
            op
                + " upper argument "
                + number(argument)
                + " overflows "
                + work.name
                + " (limit "
                + number(limit, 4)
                + ")"
        );
    if (log_base * x.error() > 700.)
        return invalid(output, op + " error amplification overflows");
    // All named softmax transfers subtract a maximum first. Their ideal
    // upper endpoint is exactly exp(0) = 1, including for the base-2 path.
    double lo = 0.;
    if (x.lo == 0.)
        lo = 1.;
    else if (approximate) {
        if (x.lo >= -1074. && std::floor(x.lo) == x.lo)
            lo = std::ldexp(1., static_cast<int>(x.lo));
        else if (x.lo > -1074.)
            lo = std::nextafter(std::pow(2., x.lo), -infinity);
    } else if (x.lo > -745.)
        lo = std::nextafter(std::exp(x.lo), -infinity);
    const double error = std::expm1(log_base * x.error());
    return convert(
        rounded(work, {std::max(0., lo), 1., error}, approximate ? 2. : 1.),
        work,
        output
    );
}

Bound
inverse_std(const Envelope& variance, const Format& output, const Format& work, bool approximate) {
    const double lower = variance.lo - variance.error();
    if (lower <= 0.) {
        const std::string op = approximate ? "rsqrt_approx" : "rsqrt";
        return invalid(
            output,
            op + " perturbed lower bound " + number(lower) + " is not strictly positive",
            lower == 0.,
            variance.hi <= 0.
        );
    }
    const Envelope raw{
        1. / std::sqrt(variance.hi),
        1. / std::sqrt(variance.lo),
        (.5 * (variance.error() / lower)) / std::sqrt(lower)
    };
    return convert(rounded(work, raw, approximate ? 2. : 1.), work, output);
}

Bound
normalize(const Format& fmt, const Envelope& numerator, const Bound& denominator) {
    if (const Failure* failure = denominator.failure())
        return invalid(fmt, failure->issue, failure->may_overflow, failure->proved_invalid);
    const Envelope& d = *denominator.envelope();
    const double lower = d.lo - d.error();
    if (lower <= 0.)
        return invalid(
            fmt,
            "div denominator perturbed interval ["
                + number(lower)
                + ", "
                + number(d.hi + d.error())
                + "] contains zero"
        );
    // Both operands are nonnegative, and d.lo >= 1 from the maximum term.
    const double absolute =
        numerator.error() / lower + (numerator.magnitude() / d.lo) * (d.error() / lower);
    return rounded(fmt, {numerator.lo / d.hi, numerator.hi / d.lo, absolute});
}

// Each study owns the trace emitted by the selected template. A split
// reuses the same score and PV transfers without interpreting trace labels.
class Model {
    const Request& request;
    const Format& acc;
    const Format& work;
    const Count length;
    const double n, u, floor, b;
    std::vector<Step> trace;

    Bound
    record(std::string name, Bound result) {
        trace.push_back({std::move(name), result});
        return result;
    }

    Bound
    exponent(const Envelope& shifted) {
        if (!request.approximate)
            return record("exp_exact", exponential(shifted, acc, work, false));
        constexpr double scale = std::numbers::log2e;
        const Bound scaled = record("mul_log2e", product(acc, shifted, {scale, scale}));
        if (const Failure* f = scaled.failure())
            return record("ex2_approx", invalid(acc, f->issue, f->may_overflow, f->proved_invalid));
        return record("ex2_approx", exponential(*scaled.envelope(), acc, work, true));
    }

    Bound
    softmax(double input) {
        const Envelope row{-input, input};
        record("row_max", {acc.name, row});
        const Bound diff = record("sub_max", sum(acc, row, row, true));
        if (diff.failure())
            return diff;
        Envelope shifted = *diff.envelope();
        shifted.hi = 0.;
        const Bound p = exponent(shifted);
        if (p.failure())
            return p;
        const auto theta = accumulation_factor(std::max<Count>(1, length - 1), u);
        if (!theta)
            return invalid(
                acc,
                "softmax denominator accumulation overflows for n=" + to_string(length)
            );
        const double error = n * p.envelope()->error() + *theta * n + n * floor;
        const Bound denominator =
            record("sum_exp_n" + to_string(length), rounded(acc, {1., n, error}, 0.));
        return record("div_norm", normalize(acc, *p.envelope(), denominator));
    }

    Bound
    layer_norm() {
        const auto theta = accumulation_factor(length, u);
        if (!theta)
            return invalid(acc, "layernorm reduction overflows for n=" + to_string(length));
        const Bound mean = record(
            "mean_n" + to_string(length),
            rounded(acc, {-b, b, *theta * b + n * floor, u}, 0.)
        );
        if (const Failure* failure = mean.failure())
            return record(
                "sub_mean",
                invalid(acc, failure->issue, failure->may_overflow, failure->proved_invalid)
            );
        const Bound centered = record("sub_mean", sum(acc, {-b, b}, *mean.envelope(), true));
        if (centered.failure())
            return centered;
        const Bound sq =
            record("sq_centered", product(acc, *centered.envelope(), *centered.envelope()));
        if (sq.failure())
            return sq;
        constexpr double epsilon = 1.e-5;
        const Envelope& square = *sq.envelope();
        const double upper = square.hi + epsilon;
        const double err = square.absolute + square.relative * upper + *theta * upper + n * floor;
        const Bound variance = record("var_plus_eps", rounded(acc, {epsilon, upper, err, u}, 0.));
        if (const Failure* failure = variance.failure())
            return record(
                "rsqrt_var",
                invalid(acc, failure->issue, failure->may_overflow, failure->proved_invalid)
            );
        const Bound inv =
            record("rsqrt_var", inverse_std(*variance.envelope(), acc, work, request.approximate));
        if (inv.failure())
            return inv;
        const Bound raw =
            record("mul_inv_std", product(acc, *centered.envelope(), *inv.envelope()));
        if (raw.failure())
            return raw;
        // A standardized row with unit variance has |y_i| <= sqrt(n-1).
        Envelope result = *raw.envelope();
        const double limit = std::sqrt(n - 1.);
        result.lo = std::max(result.lo, -limit);
        result.hi = std::min(result.hi, limit);
        return {acc.name, result};
    }

    Bound
    dot(bool bias) {
        const std::string kind = bias ? "conv2d" : "gemm";
        const std::string step = kind + "_dot_k" + to_string(length);
        const auto theta = accumulation_factor(length, u);
        if (!theta)
            return record(
                step,
                invalid(acc, kind + " accumulation factor overflows for K=" + to_string(length))
            );
        const double m = b * b * n;
        const Bound value = record(step, rounded(acc, {-m, m, *theta * m + n * floor}, 0.));
        if (!bias || value.failure())
            return value;
        return record("conv_bias_add", sum(acc, *value.envelope(), {-b, b}));
    }

    Bound
    reduction() {
        if (length == 1)
            return record("identity", {acc.name, Envelope{-b, b}});
        const std::string step = "sum_n" + to_string(length);
        const auto theta = accumulation_factor(length - 1, u);
        if (!theta)
            return record(step, invalid(acc, "reduction overflows for n=" + to_string(length)));
        const double m = b * n;
        return record(step, rounded(acc, {-m, m, *theta * m + n * floor}, 0.));
    }

    Bound
    rotation() {
        const Bound left = record("mul_cos", product(acc, {-b, b}, {-1., 1.}));
        record("mul_sin", left);
        if (const Failure* f = left.failure())
            return record("sub_rot", invalid(acc, f->issue, f->may_overflow, f->proved_invalid));
        return record("sub_rot", sum(acc, *left.envelope(), *left.envelope(), true));
    }

    Bound
    run() {
        switch (request.pattern) {
        case Pattern::Gemm:
            return dot(false);
        case Pattern::Conv2d:
            return dot(true);
        case Pattern::Reduction:
            return reduction();
        case Pattern::Rope:
            return rotation();
        case Pattern::Elementwise: {
            const double upper = roundoff::fma(b, b, b).hi;
            return record("fma_elem", rounded(acc, {-upper, upper}));
        }
        case Pattern::LayerNorm:
            return layer_norm();
        case Pattern::OnlineSoftmax:
            return softmax(b);
        case Pattern::LseReduce:
            return merge(b, b, 0.);
        case Pattern::FlashAttention: {
            const Count width = request.head_dimension.value_or(length);
            const double scale =
                std::abs(request.score_scale.value_or(1. / std::sqrt(static_cast<double>(width))));
            return attention(score(width, scale));
        }
        }
        throw std::invalid_argument("Unknown numerical study");
    }

public:
    explicit Model(const Request& r)
        : request(r),
          acc(r.accumulator),
          work(r.approximate ? r.auxiliary : r.accumulator),
          length(r.reduction_length),
          n(static_cast<double>(length)),
          u(acc.unit()),
          floor(acc.subnormal_floor()),
          b(r.input_bound) {
        validate(acc);
        validate(request.output);
        validate(work);
        if (!length || !request.atomic_writers || !request.head_dimension.value_or(1))
            throw std::invalid_argument("Lengths and writer counts must be positive");
        if (!(b >= 0. && std::isfinite(b) && std::isfinite(request.score_scale.value_or(1.))))
            throw std::invalid_argument("Invalid input bound or score scale");
    }

    Bound
    score(Count width, double scale) {
        const auto theta = accumulation_factor(width, acc.unit());
        if (!theta)
            return invalid(acc, "QK^T dot product overflows for d_head=" + to_string(width));
        const double m = b * b * static_cast<double>(width) * scale;
        return record(
            "qk_dot_d" + to_string(width),
            rounded(
                acc,
                {-m,
                 m,
                 *theta * m + static_cast<double>(width) * acc.subnormal_floor(),
                 acc.unit()},
                0.
            )
        );
    }

    Bound
    attention(const Bound& score) {
        if (score.failure())
            return score;
        const Envelope& logits = *score.envelope();
        const double shift = (1. + u) * 2. * logits.error() + floor;
        const Bound p = exponent({-2. * logits.hi, 0., shift, u});
        if (p.failure())
            return p;
        const auto theta = accumulation_factor(length, u);
        if (!theta)
            return invalid(acc, "PV accumulation overflows for n_kv=" + to_string(length));
        const Envelope& probability = *p.envelope();
        const double absolute = probability.error() * b * n + *theta * b + n * floor;
        const double relative = probability.relative + *theta + u;
        return record(
            "pv_online_accum_n" + to_string(length),
            rounded(acc, {-b, b, absolute, relative}, 0.)
        );
    }

    Bound
    merge(double lse_magnitude, double writer_magnitude, double upstream) {
        const Bound weights = softmax(lse_magnitude);
        if (weights.failure())
            return weights;
        const auto theta = accumulation_factor(std::max<Count>(1, length - 1), u);
        if (!theta)
            return invalid(
                acc,
                "lse_reduce accumulation overflows for split_kv=" + to_string(length)
            );
        const double weight_error = weights.envelope()->absolute + weights.envelope()->relative;
        const double local =
            n * weight_error * writer_magnitude + (*theta + u) * writer_magnitude + n * floor;
        return record(
            "lse_weighted_sum_s" + to_string(length),
            rounded(acc, {-b, b, local + upstream}, 0.)
        );
    }

    Study
    evaluate() {
        Bound out = run();
        if (request.atomic_writers > 1 && out.envelope())
            out = record(
                "atomic_add_x" + to_string(request.atomic_writers),
                sum_writers(*out.envelope(), request.atomic_writers, acc)
            );
        if (out.envelope() && acc.name != request.output.name)
            out = record("cvt_out_" + request.output.name, convert(out, acc, request.output));
        return {std::move(out), std::move(trace)};
    }
};
} // namespace

Format
Format::binary32() {
    using IEEE = std::numeric_limits<float>;
    return {"fp32", IEEE::digits, IEEE::min_exponent - 1, IEEE::max()};
}

double
Format::unit() const {
    validate(*this);
    return std::ldexp(1., -significand_bits);
}

double
Format::subnormal_floor() const {
    validate(*this);
    return std::ldexp(1., std::max(-1074, min_normal_exponent - significand_bits));
}

bool
Format::covers(const Format& other) const {
    return significand_bits >= other.significand_bits
           && maximum >= other.maximum
           && min_normal_exponent <= other.min_normal_exponent;
}

double
Envelope::magnitude() const {
    return std::max(std::abs(lo), std::abs(hi));
}

double
Envelope::error() const {
    return absolute + relative * magnitude();
}

const Envelope*
Bound::envelope() const noexcept {
    return std::get_if<Envelope>(&value);
}

const Failure*
Bound::failure() const noexcept {
    return std::get_if<Failure>(&value);
}

Bound
sum_writers(const Envelope& writer, Count count, const Format& acc) {
    if (!count)
        throw std::invalid_argument("Writer count must be positive");
    if (count == 1)
        return {acc.name, writer};
    const auto theta = accumulation_factor(count - 1, acc.unit());
    if (!theta)
        return invalid(
            acc,
            "atomic accumulation factor overflows for m=" + to_string(count) + " in " + acc.name
        );
    // Charge summation against machine writer magnitudes, even when
    // cancellation makes the final mathematical result close to zero.
    const double m = static_cast<double>(count);
    const double machine = m * (writer.magnitude() + writer.error());
    const double error =
        m * writer.error() + *theta * machine + m * acc.subnormal_floor() * (1. + *theta);
    const double lo = writer.lo * m, hi = writer.hi * m;
    if (!std::isfinite(lo)
        || !std::isfinite(hi)
        || !std::isfinite(error)
        || m * writer.magnitude() + error > acc.maximum)
        return invalid(
            acc,
            "atomic reduction overflows " + acc.name + " max_val (" + number(acc.maximum) + ")",
            true,
            false,
            lo,
            hi
        );
    return {acc.name, Envelope{lo, hi, error}};
}

Study
estimate(const Request& request) {
    return Model(request).evaluate();
}

Assessment
assess(const Bound& result, const Tolerance& tolerance, bool proved_inexact) {
    if (const Failure* f = result.failure())
        return {f->proved_invalid ? Verdict::Refuted : Verdict::Unproved, {}};
    const Envelope& e = *result.envelope();
    const double maximum = e.magnitude();
    const double minimum = e.lo <= 0 && e.hi >= 0 ? 0. : std::min(std::abs(e.lo), std::abs(e.hi));
    const auto nonnegative = [](double x) {
        if (!(x >= 0. && std::isfinite(x)))
            throw std::invalid_argument("Tolerance must be finite and nonnegative");
        return x;
    };
    Difference delta;
    if (const AllClose* check = std::get_if<AllClose>(&tolerance)) {
        // The signed margin is affine in |y|, so its slope identifies
        // the worst endpoint without rounding either candidate margin.
        const double magnitude = check->relative >= e.relative ? minimum : maximum;
        delta = margin(
            nonnegative(check->absolute),
            nonnegative(check->relative),
            magnitude,
            e.absolute,
            e.relative,
            magnitude
        );
    } else if (const Scaled* scaled = std::get_if<Scaled>(&tolerance)) {
        delta = margin(
            nonnegative(scaled->floor),
            nonnegative(scaled->tolerance),
            nonnegative(scaled->scale),
            e.absolute,
            e.relative,
            maximum
        );
    } else {
        if (e.absolute == 0. && e.relative == 0.)
            return {Verdict::Proved, 0.};
        delta = margin(0., 0., 0., e.absolute, e.relative, maximum);
        return {proved_inexact ? Verdict::Refuted : Verdict::Unproved, finite(delta.value)};
    }
    return {delta.sign >= 0 ? Verdict::Proved : Verdict::Unproved, finite(delta.value)};
}

SplitAttentionBounds
split_attention(const AttentionWindow& window, const Format& acc) {
    const auto [keys, width, b, approximate, scale] = window;
    const Request
        request{Pattern::FlashAttention, acc, acc, keys, b, approximate, 1, width, scale, acc};
    Model model(request);
    const double effective = std::abs(scale.value_or(1. / std::sqrt(static_cast<double>(width))));
    const Bound score = model.score(width, effective);
    const Bound partial = model.attention(score);
    if (score.failure())
        return {acc, effective, score, partial, score};
    const Envelope& logits = *score.envelope();
    const double n = static_cast<double>(keys);
    const double u = acc.unit();
    // LogSumExp is 1-Lipschitz in the infinity norm. Use the same QK
    // error as PV, including the scale multiplication and subnormal floor.
    const Envelope lse{
        -logits.hi,
        logits.hi + std::log(n),
        logits.error() + (n + (approximate ? 4. : 2.)) * u,
        2. * u
    };
    if (!(std::isfinite(lse.error()) && lse.magnitude() + lse.error() <= acc.maximum))
        return {acc, effective, score, partial, invalid(acc, "LSE exceeds " + acc.name + " range")};
    return {acc, effective, score, partial, {acc.name, lse}};
}

Bound
SplitAttentionBounds::aggregate() const {
    if (output.failure())
        return output;
    if (lse.failure())
        return lse;
    const Envelope& a = *output.envelope();
    const Envelope& b = *lse.envelope();
    return {
        accumulator.name,
        Envelope{
            std::min(a.lo, b.lo),
            std::max(a.hi, b.hi),
            std::max(a.absolute, b.absolute),
            std::max(a.relative, b.relative)
        }
    };
}

std::optional<double>
SplitAttentionBounds::max_total_error() const {
    if (output.failure() || lse.failure())
        return {};
    return finite(std::max(output.envelope()->error(), lse.envelope()->error()));
}

Bound
merge_attention(
    const SplitAttentionBounds& partials,
    Count splits,
    const Format& output,
    bool approximate
) {
    if (partials.output.failure())
        return partials.output;
    if (partials.lse.failure())
        return partials.lse;
    const Envelope& vector = *partials.output.envelope();
    const Envelope& lse = *partials.lse.envelope();
    const Format& acc = partials.accumulator;
    const double b = vector.magnitude();
    const Request request{Pattern::LseReduce, output, acc, splits, b, approximate, 1, {}, {}, acc};
    Model model(request);
    // p = softmax(l). Its differential on h has L1 norm
    // E_p |h - E_p h| <= sqrt(Var_p h) <= ||h||_inf. Weights also have
    // L1 diameter 2. Bound upstream perturbation separately from the local
    // merge, which operates on the perturbed LSE and partial vectors.
    const double upstream = vector.error() + b * std::min(2., lse.error());
    const Bound merged = model.merge(lse.magnitude() + lse.error(), b + vector.error(), upstream);
    return convert(merged, acc, output);
}
} // namespace proofline::evidence::roundoff
