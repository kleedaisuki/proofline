#pragma once

#include "proofline/transformation/assessment.hpp"

#include <optional>

namespace proofline::transformation {

// Keep a missing legacy declaration distinct from an explicitly malformed one.
enum class PersistentClaim { Absent, Yes, No, Invalid };

struct PersistentFacts {
    bool applicable{};
    bool multiple_stages{};
    PersistentClaim work{};
    PersistentClaim raw_feasible{};
    PersistentClaim certified_feasible{};
    PersistentClaim certified_bounds{};
    PersistentClaim certified_sequential{};
    std::optional<double> latency_us;
    std::optional<double> hbm_mb;
    std::optional<double> sequential_us;
    std::optional<double> floor_us;
    bool invalid_floor{};
    bool null_display_floor{};
    bool certified_ratio_declared{};
    SpeedupClaims speedups;
};

struct PersistentScope {
    double floor_us;
    bool has_work;
    bool valid_work;
    bool inference;
    bool budget_active;
    bool kernel_depth;
};

struct PersistentDecision {
    bool applicable{};
    bool include{};
    bool structural{};
    bool certified{};
    bool bounds{};
    bool sequential_bounds{};
    bool upstream_veto{};
    bool has_work{};
    std::optional<double> floor_us;
    std::optional<double> latency_us;
    std::optional<double> hbm_mb;
    std::optional<double> sequential_us;
    std::optional<double> speedup;
};

// Replay an existing published assessment; a legacy record alone cannot
// establish certification without its original whole-graph scope.
[[nodiscard]] PersistentDecision certify_persistent(const PersistentFacts& facts);

// Judge a kernel for the requested whole-program scope. Also returns the
// sequential baseline verdict for diagnostics when the candidate is excluded.
[[nodiscard]] PersistentDecision
assess_persistent(const PersistentFacts& facts, PersistentScope scope);

} // namespace proofline::transformation
