#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace proofline::evidence::roundoff {

// Binary format policy belongs to the study. A storage bit width alone
// cannot tell us whether a conversion to another format is lossless.
struct Format {
    std::string name;
    int significand_bits;
    int min_normal_exponent;
    double maximum;

    [[nodiscard]] static Format binary32();
    [[nodiscard]] double unit() const;
    [[nodiscard]] double subnormal_floor() const;
    [[nodiscard]] bool covers(const Format& other) const;
};

// For an ideal result y in [lo, hi], |error| <= absolute + relative * |y|.
struct Envelope {
    double lo, hi;
    double absolute{}, relative{};

    [[nodiscard]] double magnitude() const;
    [[nodiscard]] double error() const;
};

struct Failure {
    std::string issue;
    bool may_overflow{};
    bool proved_invalid{};
    std::optional<double> lo, hi;
};

struct Bound {
    std::string dtype;
    std::variant<Envelope, Failure> value;

    [[nodiscard]] const Envelope* envelope() const noexcept;
    [[nodiscard]] const Failure* failure() const noexcept;
};

enum class Pattern {
    Gemm,
    Conv2d,
    Reduction,
    Rope,
    Elementwise,
    LayerNorm,
    OnlineSoftmax,
    FlashAttention,
    LseReduce
};

struct Request {
    Pattern pattern;
    Format output;
    Format accumulator;
    std::uint64_t reduction_length;
    double input_bound;
    bool approximate{};
    std::uint64_t atomic_writers{1};
    std::optional<std::uint64_t> head_dimension;
    std::optional<double> score_scale;
    Format auxiliary{Format::binary32()}; // hardware approximation precision
};

struct Step {
    std::string name;
    Bound result;
};

struct Study {
    Bound output;
    std::vector<Step> trace;
};

[[nodiscard]] Study estimate(const Request& request);

// Arbitrary operation DAGs may also submit a complete writer envelope.
[[nodiscard]] Bound
sum_writers(const Envelope& writer, std::uint64_t count, const Format& accumulator);

struct Equal {};

struct AllClose {
    double absolute, relative;
};

struct Scaled {
    double floor, tolerance, scale;
};

using Tolerance = std::variant<Equal, AllClose, Scaled>;
enum class Verdict { Proved, Unproved, Refuted };

struct Assessment {
    Verdict verdict;
    std::optional<double> margin;
};

// An exceedance of an upper bound is inconclusive. A counterexample on
// equality requires a separate fact about inexactness (e.g. a rational literal).
[[nodiscard]] Assessment
assess(const Bound& result, const Tolerance& tolerance, bool proved_inexact = false);

// Every nonempty split writes an output vector and a log normalizer in
// accumulator precision. A mask allowing an empty split has no finite LSE.
struct AttentionWindow {
    std::uint64_t keys;
    std::uint64_t head_dimension;
    double input_bound;
    bool approximate{};
    std::optional<double> score_scale;
};

struct SplitAttentionBounds {
    Format accumulator;
    double score_scale;
    Bound score;
    Bound output;
    Bound lse;
    [[nodiscard]] Bound aggregate() const;
    [[nodiscard]] std::optional<double> max_total_error() const;
};

[[nodiscard]] SplitAttentionBounds
split_attention(const AttentionWindow& window, const Format& accumulator = Format::binary32());

// Unlike the standalone LSE pattern, this request consumes observed
// partial-result bounds, including their upstream rounding errors.
[[nodiscard]] Bound merge_attention(
    const SplitAttentionBounds& partials,
    std::uint64_t splits,
    const Format& output,
    bool approximate = false
);
} // namespace proofline::evidence::roundoff
