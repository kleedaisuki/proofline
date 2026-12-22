#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::evidence::diagnosis {

// Keep the reference, target-precision baseline, candidate and promoted
// candidate distinct. Missing replay evidence is different from disagreement.
struct Replays {
    std::optional<bool> reference;
    std::optional<bool> baseline;
    std::optional<bool> candidate;
    std::optional<bool> promoted;
    bool opaque;
    bool repeats_match;
};

struct Contrast {
    bool vs_reference;
    bool vs_baseline;
    bool vs_promoted;
    bool structural;
    bool shared_nonfinite;
    bool reference_nonfinite;
    bool candidate_nonfinite;
    bool nonfinite_mismatch;
    bool only_underflow;
    bool promoted_reference_nonfinite;
    bool independent_promoted_mismatch;
};

struct StaticEvidence {
    bool bound_exceeded;
    bool high_severity;
    bool incomplete;
};

enum class Tf32Probe { Unconfirmed, Confirmed, Failed };

struct Study {
    Replays runs;
    Contrast comparisons;
    StaticEvidence artifact;
    Tf32Probe tf32;
    bool allow_matching_nonfinite;
};

enum class Cause {
    ReferenceInstability,
    CandidateInstability,
    PromotionInstability,
    Opaque,
    Mutation,
    UnresolvedPromotion,
    Formula,
    Structure,
    Tf32,
    IndeterminateTf32,
    UnresolvedReference,
    Overflow,
    Underflow,
    Precision,
    BaselineInstability,
    BaselineDrift,
    SharedNonfinite,
    StaticBound,
    StaticIncomplete
};

enum class Comparison { Reference, Baseline, Promoted };

struct Diagnosis {
    bool passed;
    std::vector<Cause> causes;
    Comparison witness;
};

[[nodiscard]] Diagnosis diagnose(const Study& study);

// Indices refer to aligned layer invocations, not modules. A repeatedly
// invoked module can amplify at one site and originate an error at another.
using Index = std::size_t;

struct Layer {
    Index order;
    bool root;
    bool unpaired;
    bool inputs_passed;
    bool inputs_match;
    bool outputs_passed;
    bool outputs_changed;
    bool captured_arguments;
    bool reference_available;
    std::optional<double> amplification;
    std::optional<double> change;
};

struct Probe {
    Index invocation;
    bool verified;
    bool upstream;
    bool failed;
    bool substitution_failed_parity;
    std::optional<double> reduction;
    std::optional<double> nonfinite_reduction;
};

enum class Origin { Unknown, Substitution, Divergence, Upstream, Amplifier };

struct Localization {
    Origin source{Origin::Unknown};
    Index index{}; // probe index for Substitution, layer index otherwise
};

class ProbePlan {
public:
    explicit ProbePlan(std::vector<Layer> layers, std::size_t budget);

    [[nodiscard]] std::optional<Index>
    first() const noexcept {
        return first_;
    }

    [[nodiscard]] std::optional<Index>
    amplifier() const noexcept {
        return amplifier_;
    }

    [[nodiscard]] std::span<const Index>
    bypasses() const noexcept {
        return bypasses_;
    }

    [[nodiscard]] std::span<const Index> substitutions(std::size_t bypasses_used) const;
    [[nodiscard]] std::vector<Index>
    backtrack(std::size_t bypasses_used, std::span<const Probe> probes) const;
    [[nodiscard]] Localization
    locate(std::optional<Index> first, std::span<const Probe> probes) const;

private:
    std::vector<Layer> layers_;
    std::size_t budget_;
    std::optional<Index> first_, amplifier_;
    std::vector<Index> bypasses_, substitutions_;
};

} // namespace proofline::evidence::diagnosis
