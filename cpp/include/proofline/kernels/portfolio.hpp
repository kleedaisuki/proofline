#pragma once

#include "proofline/occupancy.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::kernels::portfolio {

// Host-generated code and reports stay at the caller. The caller defines
// configuration identity via signatures; indices refer to input positions.
struct Candidate {
    std::string signature;
    double predicted_us;
    double shared_bytes;
    occupancy::Count registers;
    std::optional<occupancy::Count> warps; // absent for a framework implementation
    bool syntax_valid = true;
    bool stable = true;
    bool accuracy_recipe = false;
};

enum class Rejection {
    Syntax,
    SharedMemory,
    Registers,
    Stability,
    Residency,
    Duplicate,
    OutsideBudget
};

struct Assessment {
    std::optional<double> occupancy_pct;
    std::vector<Rejection> reasons;
};

struct Selection {
    std::vector<Assessment> assessments;
    std::vector<std::size_t> retained;
    std::vector<std::size_t> rejected;
};

// Keep the fastest feasible, distinct candidates within the experiment
// budget. Error-constrained recipes have priority when slots are scarce.
[[nodiscard]] Selection
select(const occupancy::Limits& limits, std::span<const Candidate> candidates, std::size_t budget);

struct Recipe {
    std::string id;
    double predicted_us;
    std::optional<double> active_error;
    bool overflow_risk;
};

// Choose a second implementation for the requested precision budget before
// generating code. The primary recipe can come from outside the frontier.
[[nodiscard]] std::optional<std::size_t> alternate(
    std::span<const Recipe> frontier,
    const std::optional<std::string>& primary,
    double error_budget
);
} // namespace proofline::kernels::portfolio
