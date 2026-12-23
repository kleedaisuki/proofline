#pragma once

#include "proofline/kernels/gemm_search.hpp"
#include "proofline/performance/analysis.hpp"
#include "proofline/pipeline.hpp"

#include <array>
#include <optional>
#include <span>
#include <vector>

namespace proofline::transformation::advice {

using Count = schedule::Count;
using Shape = std::array<Count, 4>; // M, N, K, batch

struct Projection {
    graph::Id id;
    std::optional<graph::Id> shared_input;
    double input_bytes;
    double work;
    // Convolutions and opaque matrix shapes can share activation traffic
    // but do not provide a dense problem to the tile search.
    std::optional<Shape> shape;
};

struct Panel {
    graph::Id id;
    Count serial_steps;
    std::optional<Count> rank;
};

struct Scatter {
    double fan_in;
    double bytes;
};

struct Observations {
    std::vector<Projection> projections;
    std::vector<Panel> panels;
    std::vector<Scatter> scatters;
    std::size_t kernels{}, reuse_steps{}, sync_calls{};
};

struct Changes {
    std::size_t attention_groups{}, algebraic_ops{};
    double attention_mb{}, algebraic_gflops{}, copy_us{};
    bool layout_issues{}, layout_events{};
};

struct WavePolicy {
    Count small_rows, middle_rows, large_rows, narrow_columns, wide_columns, wide_after;
    double efficiency_floor, skinny_below, min_penalty_us, min_schedule_gain_us, fallback_recovery;
};

struct Policy {
    WavePolicy wave;
    double min_gain_us, layout_floor_us;
    std::size_t reuse_steps;
    double panel_factor;
    Count small_rank;
    double panel_floor_us, scatter_fan_in, scatter_extra_transfers, scatter_floor_us;
    Count max_registers;
};

enum class Change {
    Epilogue,
    Siblings,
    Attention,
    Algebraic,
    Retile,
    Layout,
    Reuse,
    Panel,
    Scatter,
    Gradient
};

struct Recommendation {
    Change change;
    std::size_t index; // sibling or gradient row, otherwise zero
    double saved_us;
    double share_percent{};
};

struct Siblings {
    std::vector<graph::Id> nodes;
    double saved_bytes;
    double wave_seconds;
};

struct Starved {
    graph::Id node;
    Shape shape;
    pipeline::Wave wave;
    double recovered_us;
    std::optional<schedule::Candidate> best;
};

struct Advice {
    Changes changes;
    std::vector<Recommendation> ranked;
    double current_us{}, headroom_us{}, speedup{}, denominator_us{}, spill_bytes{};
    std::vector<Siblings> siblings;
    std::vector<Starved> starved;
    std::size_t small_panels{}, scatters{};
    double max_fan_in{};
};

struct Request {
    const performance::TraceCheck& checked;
    const Observations& observed;
    const Changes& changes;
    const graph::Estimate& canonical;
    graph::Machine machine;
    Count sms;
    bool eager;
    std::span<const double> gradient_savings_us{};
    double joint_headroom_us{};
};

// Reuse K's search machinery for narrow projections. Consumers without a
// hardware planner get the policy's analytical wave-recovery estimate.
[[nodiscard]] Advice recommend(
    const Request& request,
    const Policy& policy,
    const kernels::GemmPlanner* planner = nullptr
);
} // namespace proofline::transformation::advice
