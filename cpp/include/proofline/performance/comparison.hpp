#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace proofline::performance {

// An exact ratio of unsigned integers (little-endian bytes, zero = empty)
// with an independent sign. Keep very large counters and binary64 inputs
// comparable without decimal parsing or intermediate floating-point rounding.
using Magnitude = std::vector<std::uint8_t>;

struct SignedRatio {
    Magnitude numerator;
    Magnitude denominator{1};
    bool negative{};
};

class Reading {
public:
    Reading() = default; // Present but invalid; absence is modeled by std::nullopt.
    Reading(double value);
    Reading(bool) = delete;

    template <std::integral T>
    Reading(T value) {
        using U = std::make_unsigned_t<T>;
        U absolute = static_cast<U>(value);
        const bool negative = value < 0;
        if (negative)
            absolute = U{0} - absolute;
        Magnitude bytes;
        while (absolute) {
            bytes.push_back(static_cast<std::uint8_t>(absolute));
            absolute = static_cast<U>(absolute / 256u);
        }
        value_ = SignedRatio{std::move(bytes), {1}, negative};
    }

    explicit Reading(Magnitude integer, bool negative = false);

    [[nodiscard]] const SignedRatio*
    value() const noexcept {
        return value_ ? &*value_ : nullptr;
    }

private:
    std::optional<SignedRatio> value_;
};

struct MetricPair {
    std::string key;
    std::string label;
    std::size_t priority{}; // Zero denotes a fallback. Ties follow request order.
    bool higher_is_better{};
    std::optional<Reading> baseline;
    std::optional<Reading> candidate;
};

struct ComparisonRequest {
    std::vector<MetricPair> metrics;
    std::optional<Reading> limit_pct;
    std::optional<std::string> primary;
    std::optional<std::string> baseline_error;
    std::optional<std::string> candidate_error;
};

enum class ChangeStatus { Defined, ZeroBaseline, Overflow };

struct MetricChange {
    std::size_t index;
    SignedRatio delta;
    std::optional<SignedRatio> percent;
    ChangeStatus status;
};

enum class GateReason {
    Comparable,
    IncompleteTrace,
    MissingPrimary,
    InvalidPrimary,
    NoMetrics,
    ZeroBaseline,
    Overflow
};

struct ComparisonResult {
    std::vector<MetricChange> changes;
    std::vector<std::size_t> rejected;
    std::optional<std::string> primary;
    std::optional<SignedRatio> regression_pct;
    std::optional<int> ordering; // -1, 0, +1 relative to the exact limit
    GateReason reason{GateReason::NoMetrics};
    bool passed{};
    bool gated{};
};

[[nodiscard]] ComparisonResult compare(const ComparisonRequest& request);

} // namespace proofline::performance
