#pragma once

#include "proofline/program.hpp"

#include <memory>
#include <string_view>

namespace proofline::performance {

using StudyNames = std::vector<std::string>;
using StudyAxes = std::vector<std::pair<std::string, program::Axis>>;
using StudyFormulas = std::vector<program::Formula>;

// Correlation is explicit: columns of a sample move together, whereas input
// axes and the two sample sets are crossed. An empty set omits that dimension.
struct MachineSample {
    std::string device;
    std::string dtype;
    program::Axis values;
};

struct StudyStage {
    std::string name;
    StudyNames after;
    StudyFormulas demand;
    std::optional<expression::Expression> latency;
    std::optional<expression::Expression> repeat;
    std::optional<expression::Expression> when;
};

enum class Goal { Minimize, Maximize };

struct ResourceProgram {
    std::string name;
    StudyNames machine_fields;
    std::vector<MachineSample> machines;
    StudyNames case_fields;
    StudyAxes cases;
    StudyAxes inputs;
    StudyFormulas definitions;
    StudyFormulas requirements;
    std::vector<program::Capacity> resources;
    std::vector<StudyStage> stages;
    StudyFormulas metrics;
    StudyFormulas constraints;
    std::vector<std::pair<std::string, Goal>> objectives;
};

struct Scenario {
    std::optional<std::string> device;
    std::optional<std::string> dtype;
    std::optional<std::string> case_name;
};

// Slot names for the existing numeric interpreter. A precondition failure
// ends the record before the results columns, even on a reused plan.
struct StudyLayout {
    std::string name;
    StudyNames machine_fields, case_fields, inputs, definitions, results;
    StudyNames resources, stages, predicates;
    std::vector<std::pair<std::string, program::Objective>> objectives;
    std::vector<Scenario> scenarios;

    // Resolve once when consuming multiple positional records. A slot past
    // the end of a record denotes a metric skipped by a failed requirement.
    [[nodiscard]] std::optional<program::Index> slot(std::string_view column) const noexcept;
};

class StudyResult {
public:
    [[nodiscard]] const StudyLayout&
    layout() const noexcept {
        return *layout_;
    }

    [[nodiscard]] const program::Solution&
    points() const noexcept {
        return points_;
    }

    [[nodiscard]] const Scenario& scenario(program::Index id) const;

private:
    friend class ResourceStudy;

    StudyResult(std::shared_ptr<const StudyLayout> layout, program::Solution points)
        : layout_(std::move(layout)),
          points_(std::move(points)) {}

    std::shared_ptr<const StudyLayout> layout_;
    program::Solution points_;
};

// Compile symbolic dependencies, names and hardware/case snapshots once.
// Solves are independent, including their input overrides and VM scratch.
class ResourceStudy {
public:
    explicit ResourceStudy(ResourceProgram source);

    [[nodiscard]] const StudyLayout&
    layout() const noexcept {
        return *layout_;
    }

    [[nodiscard]] StudyResult
    solve(const StudyAxes& overrides = {}, bool frontier_only = false) const;

private:
    std::shared_ptr<const StudyLayout> layout_;
    std::vector<program::Axis> contexts_;
    std::vector<program::Axis> axes_;
    program::Plan plan_;
    struct Linked;
    explicit ResourceStudy(Linked linked);
};
} // namespace proofline::performance
