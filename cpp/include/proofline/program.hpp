#pragma once

#include "proofline/expression.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace proofline::program {

using expression::Expression;
using Index = std::size_t;
using Formula = std::pair<std::string, Expression>;
using Axis = std::vector<double>;

enum class Unit { PerSecond, SecondsPerUnit };

struct Capacity {
    std::string name;
    Expression amount;
    Unit unit = Unit::PerSecond;
};

// The frontend resolves names to slots and orders producers before consumers.
// Resources measure *any* work unit per second, including user-defined links.
struct Stage {
    std::string name;
    std::vector<Index> after;
    std::vector<std::pair<Index, Expression>> demand;
    std::optional<Expression> latency;
    std::optional<Expression> repeat;
    std::optional<Expression> when;
};

struct Objective {
    Index slot;
    bool maximize;
};

struct Model {
    Index parameters;
    std::vector<Formula> definitions;
    std::vector<Formula> requirements;
    std::vector<Capacity> rates;
    std::vector<Stage> stages;
    std::vector<Formula> metrics;
    std::vector<Formula> constraints;
    std::vector<Objective> objectives;
};

// Output layout appended to the parameters and definitions, before user metrics.
// This table is the only correspondence between public names and result slots.
std::vector<std::string>
result_names(std::span<const std::string> resources, std::span<const std::string> stages);

struct Record {
    Index id;
    std::vector<double> frame;
    std::vector<Index> violations;
    std::vector<Index> critical_path;
    std::optional<Index> binding_resource;
    std::vector<std::optional<Index>> stage_bindings;
};

struct Solution {
    Index evaluated{};
    Index feasible{};
    std::vector<Index> rejected;
    std::vector<Index> frontier;
    std::vector<Record> rows;
};

class Plan {
public:
    explicit Plan(Model model);

    // Enumerate contexts × the Cartesian product of axes, last column fastest.
    // Context rows can encode correlated inputs such as a machine and its price.
    // All mutable state belongs to this invocation, including the VM scratch.
    [[nodiscard]] Solution
    run(std::span<const Axis> contexts,
        std::span<const Axis> axes,
        bool frontier_only = false) const;

private:
    Model model_;
};

} // namespace proofline::program
