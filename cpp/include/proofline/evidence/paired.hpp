#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>

namespace proofline::evidence::paired {

// bench.v2 repeats the two treatments in alternating orders. Adjacent AB and
// BA trials form one unit of inference; a lone extra observation is descriptive.
inline constexpr std::size_t minimum_blocks = 6;
inline constexpr std::size_t minimum_pairs = 2 * minimum_blocks;

struct Signs {
    std::size_t positive{};
    std::size_t negative{};
    std::size_t tied{};

    [[nodiscard]] double probability() const;
};

[[nodiscard]] Signs
block_signs(std::span<const double> baseline, std::span<const double> candidate);

enum class Reference { Verified, Unavailable, Failed };
enum class Parity { Skipped, Failed, SameDtype, BaselineDrift, Passed };
enum class Binding { Unbound, Baseline, Both };
enum class Tier {
    Unverified,
    ParityFailed,
    InvalidTiming,
    Unisolated,
    Unbound,
    BaselineOnly,
    SameDtype,
    BaselineDrift,
    Measured
};

struct Checks {
    bool same_dtype;
    bool warm;
    bool timed;
    bool effects;
    Reference reference;
    bool baseline_drift;
};

[[nodiscard]] Parity classify_parity(const Checks& checks) noexcept;

struct Provenance {
    Parity parity;
    bool isolated;
    Binding binding;
};

[[nodiscard]] Tier classify(const Provenance& origin, bool timing_valid) noexcept;

enum class Exclusion {
    None,
    CrossDevice,
    DeviceAudit,
    SideStream,
    DelayedMutation,
    TimedMutation,
    HistoryAudit,
    RandomState
};

struct TimingAudit {
    bool device_escape;
    bool device_audit;
    bool stream_escape;
    bool delayed_mutation;
    bool timed_mutation;
    bool history_audit;
    bool random_state_restored;
};

[[nodiscard]] Exclusion exclusion(const TimingAudit& audit) noexcept;

// A limit is a binary64 percentage. For exact rational observations, submit
// the smallest representable limit which includes the observation (round up).
// This encodes every <= comparison, including exact endpoint equality.
using Bounds = std::array<double, 2>;

struct Regression {
    double point;
    std::optional<Bounds> interval;
};

struct Confidence {
    Bounds speedup;
    Bounds mean_delta;
    double sign_p;
    std::size_t positive;
    std::size_t negative;
    // Legacy callers may supply a reconciled conflict rather than the mean interval.
    bool conflicting = false;

    [[nodiscard]] bool
    significant() const noexcept {
        return sign_p <= 0.05;
    }
};

enum class Verdict {
    Faster,
    Slower,
    Noise,
    Conflicting,
    InvalidTiming,
    Insufficient,
    Unbalanced,
    ParityFailed,
    RegressionExceeded
};

[[nodiscard]] Verdict interpret(const Confidence& confidence) noexcept;

enum class Gate { Unset, InvalidTiming, PointPass, PointFail, Pass, Fail, Inconclusive };

struct Study {
    Provenance origin;
    std::size_t pairs;
    // Missing regression denotes invalid timing. Missing confidence is
    // expected for short or odd histories.
    std::optional<Regression> regression;
    std::optional<Confidence> confidence;
    std::optional<double> max_regression;
};

struct Decision {
    Verdict performance;
    Verdict verdict;
    Tier tier;
    Gate gate;
    bool point_ok;
    bool confidence_ok;
    bool speedup_valid;
    bool point_passed;
    bool confidence_passed;
    bool passed;
};

// Apply the same decision to a newly measured pair or independently
// reconstructed observations. The reporter owns spelling, not precedence.
[[nodiscard]] Decision assess_pair(const Study& study);

} // namespace proofline::evidence::paired
