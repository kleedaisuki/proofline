#pragma once

#include <proofline/evidence/residual.hpp>

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace proofline::evidence::autoloop {
using Metric = std::optional<double>;
using Interval = std::pair<double, double>;

// An incumbent keeps the original unrounded measurements across session restarts.
struct Incumbent {
    Metric baseline_us;
    bool is_baseline;
    double speedup;
    double upper_bound;
    Metric candidate_us;
};

struct Measurement {
    bool verified_timing;
    bool require_parity;
    std::optional<bool> parity;
    bool distinguishable;
    Metric baseline_us;
    Metric candidate_us;
    Metric speedup;
    std::optional<Interval> interval;
};

enum class Verdict { Invalid, MissingParity, ParityFailure, Unchecked, Promote, Retain };

struct Judgment {
    Verdict verdict;
    bool pin_baseline;
    Metric speedup;
    std::optional<Interval> interval;

    [[nodiscard]] bool
    trusted() const noexcept {
        return verdict == Verdict::Promote || verdict == Verdict::Retain;
    }
};

// Input timing has already been checked against the session's workload and target.
[[nodiscard]] Judgment adjudicate(const Incumbent& incumbent, const Measurement& trial);

struct Demand {
    Metric work;
    Metric traffic;
    Metric operations;
};

enum class Bottleneck { Other, Launch, Memory, Compute };

struct Baseline {
    double estimated_us;
    Demand demand;
    Bottleneck bound;
};

struct Estimate {
    std::string id;
    double estimated_us;
    Metric memory_mb;
    Metric budget_mb;
    // Module working sets and launch workspaces are separate Pareto domains.
    std::optional<Demand> module;
};

struct Screening {
    std::size_t top_k;
    double min_speedup;
    double reduction_ratio;
    bool require_bottleneck_gain;
    bool prune_dominated;
};

enum class Exclusion {
    None,
    UnknownMemory,
    OverBudget,
    OffBottleneck,
    BelowSpeedup,
    Dominated,
    Overflow
};

struct Assessment {
    double calibrated_us;
    Metric speedup;
    Exclusion exclusion = Exclusion::None;
    bool optimal = false;
    bool less_work = false;
    bool less_traffic = false;
};

struct Shortlist {
    double baseline_us;
    std::vector<Assessment> assessments; // input order
    std::vector<std::size_t> ranked;     // Includes overflow so clients can explain top-k cuts.
};

// Screen only candidates that the frontend could price for a comparable workload.
[[nodiscard]] Shortlist shortlist(
    const Baseline& baseline,
    std::span<const Estimate> candidates,
    const Screening& policy,
    const std::optional<ResidualModel>& model = std::nullopt
);

enum class Stop { Continue, Recalibrate, Efficient, Headroom, Patience };

struct Goal {
    double floor_ratio;
    double target_efficiency;
    double min_headroom;
    std::size_t patience;
};

struct Progress {
    double floor_us;
    double reference_us;
    double gap_us;
    Metric efficiency;
    Metric headroom;
    Stop reason;
};

[[nodiscard]] Progress assess_progress(
    Metric stage_us,
    Metric absolute_us,
    Metric eager_us,
    Metric measured_us,
    std::size_t no_gain_streak,
    const Goal& goal
);
} // namespace proofline::evidence::autoloop
