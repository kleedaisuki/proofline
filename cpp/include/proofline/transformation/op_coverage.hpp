#pragma once

#include "proofline/semantics/region.hpp"

#include <optional>
#include <unordered_set>
#include <vector>

namespace proofline::transformation {

struct CoverageScope {
    bool has_work{};
    bool allow_hoist{};
    std::optional<std::size_t> declared;
    std::optional<std::unordered_set<semantics::Id>> required;
    std::optional<std::unordered_set<semantics::Id>> universe;
};

// A null member marks an undecodable reference. It terminates that group's
// manifest prefix: a later, valid member cannot make the lost reference valid.
using OperationGroups = std::vector<std::vector<std::optional<semantics::Id>>>;

enum class CoverageError { Empty, Invalid, OutsideGraph, Duplicate };

struct GroupFailure {
    std::size_t group;
    CoverageError reason;
    std::optional<semantics::Id> operation;
};

struct OperationCoverage {
    std::vector<GroupFailure> cached_errors;
    std::vector<GroupFailure> forward_errors;
    std::vector<semantics::Id> overlap;
    std::vector<semantics::Id> missing;
    bool cache_forbidden{};
    bool missing_forward{};
    bool missing_declaration{};
    bool size_mismatch{};
    std::size_t covered{};

    [[nodiscard]] bool complete() const noexcept;
};

[[nodiscard]] OperationCoverage assess_coverage(
    const CoverageScope& scope,
    const OperationGroups& cached,
    const OperationGroups& forward
);
} // namespace proofline::transformation
