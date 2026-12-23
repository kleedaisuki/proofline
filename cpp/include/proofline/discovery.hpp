#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace proofline::discovery {
struct Machine {
    double element_bytes;
    double throughput;
    double bandwidth;
    double step_seconds;
};

struct Cost {
    double work{};
    double traffic{};
    double wall_us{};
};

// Operands have IDs [0,n); the output of step i has ID n+i.
struct Step {
    std::size_t lhs;
    std::optional<std::size_t> rhs;
    std::string output;
    Cost cost;
};

struct Path {
    std::vector<Step> steps;
    Cost total;
    double intermediate_bytes{};
    int width{};
};

// Returns the left fold, least arithmetic, and least latency paths. The caller
// selects exhaustive subset DP vs pairwise greedy according to its work budget.
std::array<Path, 3> contract(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    bool exact
);

// Balance an optimal log-tile vector while respecting projected memory budgets.
std::vector<double> balance_tiles(
    std::vector<double> tiles,
    const std::vector<double>& limits,
    const std::vector<std::vector<std::size_t>>& projections,
    const std::vector<double>& budgets,
    std::size_t fill_rounds,
    std::size_t balance_rounds,
    double tolerance
);
} // namespace proofline::discovery
