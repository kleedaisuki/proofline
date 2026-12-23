#pragma once

#include "proofline/graph.hpp"
#include "proofline/resources/profile.hpp"
#include "proofline/stages.hpp"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace proofline::performance {

[[nodiscard]] double builtin_sram_ratio() noexcept;
[[nodiscard]] stages::Policy builtin_stage_policy() noexcept;

// A device can supply both projections, but step costs and cache accounting
// differ between DAG bounds and a captured stage model.
[[nodiscard]] graph::Machine
dag_target(const resources::ResourceProfile& profile, std::string_view format);
[[nodiscard]] stages::Machine
stage_target(const resources::ResourceProfile& profile, std::string_view format);

struct Analysis {
    graph::Estimate estimate;
    std::string_view binding;
    double backward_to_forward_work;
    double maximum_throughput;
    double stage_throughput;
};

// The SRAM threshold labels near ties; it never changes the physical floor.
[[nodiscard]] Analysis analyze(
    const graph::Plan& plan,
    const graph::Machine& machine,
    graph::Phase phase,
    double sram_ratio
);
[[nodiscard]] std::vector<Analysis> sweep(
    const graph::Plan& plan,
    std::span<const graph::Machine> machines,
    graph::Phase phase,
    double sram_ratio
);

// A failed capture retains the cost of the observed prefix. Its diagnostics
// remain reportable, but it can never supply the reference for a comparison.
struct TraceCheck {
    stages::Estimate estimate;
    std::optional<std::string> trace_error;
    std::size_t stage_count;
    double fusion_gain;

    [[nodiscard]] bool
    complete() const noexcept {
        return !trace_error;
    }
};

[[nodiscard]] TraceCheck check(
    const stages::Trace& trace,
    const stages::Machine& machine,
    const stages::Policy& policy,
    std::optional<std::string> trace_error = {}
);
[[nodiscard]] std::vector<TraceCheck> check_targets(
    const stages::Trace& trace,
    std::span<const stages::Machine> machines,
    const stages::Policy& policy,
    const std::optional<std::string>& trace_error = {}
);

enum class RankingMetric { Forward, Train, Eager, Absolute };

// The caller owns captures for the duration of a batch. Different input
// precisions can project the same device into different rates.
struct CheckInput {
    const stages::Trace& trace;
    stages::Machine machine;
    std::optional<std::string> trace_error{};
};

struct RankedCheck {
    std::size_t index;
    TraceCheck result;
    double seconds;
    std::optional<double> relative_to_best;
};

[[nodiscard]] std::vector<RankedCheck> check_models(
    std::span<const CheckInput> inputs,
    const stages::Policy& policy,
    RankingMetric metric = RankingMetric::Forward
);

} // namespace proofline::performance
