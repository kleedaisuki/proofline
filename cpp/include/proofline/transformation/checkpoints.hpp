#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace proofline::transformation::checkpoints {

// A block is one independent checkpoint region. The caller counts shared
// storage once in fixed_bytes and supplies the incremental costs here.
struct Block {
    std::uint64_t saved_bytes;
    std::uint64_t checkpoint_bytes;
    double recompute_seconds;
    bool eligible;
};

enum class Reason { BaselineFits, BudgetSatisfied, BudgetInfeasible, MinimumMemory };

struct Plan {
    std::uint64_t baseline_bytes{};
    std::uint64_t selected_bytes{};
    double recompute_seconds{};
    std::vector<std::size_t> indices;
    Reason reason{Reason::BaselineFits};

    [[nodiscard]] bool
    feasible() const noexcept {
        return reason != Reason::BudgetInfeasible;
    }
};

// Minimize extra work subject to a retained-activation budget. Infeasible
// requests return the minimum-memory witness with the true size and status.
[[nodiscard]] Plan plan(
    std::span<const Block> blocks,
    std::optional<std::uint64_t> memory_budget_bytes,
    bool minimize_memory,
    std::uint64_t fixed_bytes = 0
);

} // namespace proofline::transformation::checkpoints
