#pragma once

#include <optional>
#include <string_view>
#include <vector>

namespace proofline::transformation {

[[nodiscard]] bool bounds_consistent(double value_us, double floor_us, bool has_work) noexcept;
[[nodiscard]] double budget_tolerance_mb(double mb) noexcept;
[[nodiscard]] std::optional<double>
positive_ratio(std::optional<double> numerator, std::optional<double> denominator) noexcept;
[[nodiscard]] bool
matches_serialized_ratio(double declared, double recomputed, bool is_raw, int digits = 3);

struct BudgetFacts {
    std::optional<double> caller_mb;
    std::optional<double> blueprint_mb;
    std::optional<double> upstream_mb;
    std::optional<double> training_mb;
    bool invalid_upstream{};
    bool upstream_budget_present{};
    bool forward_only{};
    bool step_present{};
    bool step_complete{};
    bool flagged_exceeded{};
    std::optional<double> planned_mb;
    std::optional<double> baseline_mb;
};

enum class BudgetStatus {
    NotApplicable,
    Unknown,
    Satisfied,
    Exceeded,
    Invalid,
    Inconsistent,
    InconsistentUpstream
};

[[nodiscard]] std::string_view budget_status_name(BudgetStatus status) noexcept;

struct BudgetAssessment {
    bool any_budget{};
    bool upstream_budget_present{};
    std::optional<double> upstream_mb;
    bool upstream_budget_contradiction{};
    bool candidate_budget_ok{};
    bool baseline_budget_ok{};
    BudgetStatus budget_status{};
};

[[nodiscard]] BudgetAssessment assess_budget(const BudgetFacts& facts);

// A withheld speedup and an explicitly conflicting one are independent observations.
struct SpeedupClaims {
    std::vector<double> raw;
    std::vector<double> displayed;
    std::vector<double> legacy;
    bool withheld{};
    bool invalid{};
};

struct SpeedupAssessment {
    bool ok;
    bool withheld;
};

[[nodiscard]] SpeedupAssessment
assess_speedup(const SpeedupClaims& claims, std::optional<double> recomputed);

struct BlueprintClaims {
    bool whole_plan_feasible{};
    bool has_work{};
    bool include_backward{};
    bool certified_feasible{};
    bool bounds_consistent{};
    bool fwd_bounds_consistent{true};
    bool unfused_time_declared{};
    bool unfused_hbm_declared{};
    std::optional<double> unfused_us;
    std::optional<double> fused_us;
    std::optional<double> unfused_mb;
    std::optional<double> fused_mb;
    std::optional<double> step_unfused_us;
    std::optional<double> step_fused_us;
    std::optional<double> hbm_reduction_x;
    BudgetFacts budget;
    SpeedupClaims forward;
    SpeedupClaims step;
};

struct BlueprintAssessment {
    bool whole_plan_feasible;
    bool certified;
    std::optional<double> fwd_speedup_x;
    bool fwd_certified;
    std::optional<double> step_speedup_x;
    bool step_certified;
    std::optional<double> hbm_reduction_x;
    bool hbm_reduction_verified;
    BudgetAssessment budget;
    bool fwd_bounds_consistent;
    SpeedupAssessment forward;
    SpeedupAssessment step;
};

[[nodiscard]] BlueprintAssessment certify_blueprint(const BlueprintClaims& claims);
} // namespace proofline::transformation
