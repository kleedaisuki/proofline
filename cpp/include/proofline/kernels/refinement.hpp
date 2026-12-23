#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::kernels::refinement {

// Evidence types cross the boundary once. Source names, diagnostics and
// report formatting stay with the host and use the emitted source ordinal.
struct CompiledKernel {
    bool spills;
    int registers;
};

struct Evidence {
    std::size_t ptx_errors{};
    bool verifier_failed{};
    bool benchmark_failed{};
    bool diagnosed_error{};
    bool nondeterministic{};
    std::vector<CompiledKernel> compiled;
    bool local_memory{};
    std::optional<double> vector_share_pct;
    bool bank_conflicts{};
    std::optional<double> sectors;
    std::optional<double> long_scoreboard_pct;
    std::optional<double> mio_throttle_pct;
    std::optional<double> wave_efficiency;
    std::optional<double> measured_us;
};

// Projection of two regimes from plan_launch, in microseconds.
struct LaunchReview {
    double current_us;
    double current_tax_pct;
    double recommended_us;
    bool switch_regime;
    bool persistent;
};

struct Policy {
    double target_efficiency;
    double upgrade_ratio;
    double launch_tax_pct;
    int register_limit;
    std::vector<int> register_cliffs;
};

struct Schedule {
    std::optional<int> rows;
    std::optional<int> registers;
    std::optional<int> stages;
    std::optional<int> split_k;
};

enum class Goal { Correctness, Converged, Apply, Measure };
enum class Action {
    Ptx,
    Parse,
    Numerics,
    Locate,
    Launch,
    CompiledSpill,
    Occupancy,
    LocalSpill,
    Vectorize,
    Swizzle,
    Coalesce,
    Pipeline,
    FastMath,
    Split
};

struct Step {
    Action action;
    int priority;
    std::size_t source;
    double saved_us;
    // Values before and after each move support compound corrections, e.g.
    // reducing stage depth on spill, then increasing it after a long stall.
    Schedule before, after;
};

struct Plan {
    Goal goal;
    std::optional<double> efficiency;
    std::optional<double> headroom;
    std::vector<Step> steps;
    bool blocked_by_ptx;
    bool deterministic_reduction;
    bool persistent;
};

[[nodiscard]] Plan refine(
    const Evidence& evidence,
    const LaunchReview& launch,
    const Policy& policy,
    Schedule seed = {}
);
} // namespace proofline::kernels::refinement
