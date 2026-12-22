#include "proofline/transformation/op_coverage.hpp"

#include <algorithm>

namespace proofline::transformation {
namespace {
using IdSet = std::unordered_set<semantics::Id>;

IdSet
collect(
    const CoverageScope& scope,
    const OperationGroups& groups,
    std::vector<GroupFailure>& errors
) {
    IdSet seen;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        if (groups[i].empty())
            errors.push_back({i, CoverageError::Empty, {}});
        for (const auto& id : groups[i]) {
            if (!id || *id < 0)
                errors.push_back({i, CoverageError::Invalid, {}});
            else if (scope.universe && !scope.universe->contains(*id))
                errors.push_back({i, CoverageError::OutsideGraph, id});
            else if (!seen.insert(*id).second)
                errors.push_back({i, CoverageError::Duplicate, id});
            else
                continue;
            break;
        }
    }
    return seen;
}
} // namespace

bool
OperationCoverage::complete() const noexcept {
    return cached_errors.empty()
           && forward_errors.empty()
           && overlap.empty()
           && missing.empty()
           && !cache_forbidden
           && !missing_forward
           && !missing_declaration
           && !size_mismatch;
}

OperationCoverage
assess_coverage(
    const CoverageScope& scope,
    const OperationGroups& cached,
    const OperationGroups& forward
) {
    OperationCoverage result;
    result.cache_forbidden = !scope.allow_hoist && !cached.empty();
    IdSet seen = collect(scope, forward, result.forward_errors);
    if (!result.cache_forbidden && !cached.empty()) {
        const IdSet hoisted = collect(scope, cached, result.cached_errors);
        // Precomputed nodes earn credit as one unit: malformed provenance
        // invalidates the entire cache, not the live forward partition.
        if (result.cached_errors.empty()) {
            for (const semantics::Id id : hoisted)
                if (!seen.insert(id).second)
                    result.overlap.push_back(id);
            std::sort(result.overlap.begin(), result.overlap.end());
        }
    }
    result.covered = seen.size();
    result.size_mismatch = scope.declared && *scope.declared != seen.size();
    if (scope.has_work) {
        if (scope.required) {
            for (const semantics::Id id : *scope.required)
                if (!seen.contains(id))
                    result.missing.push_back(id);
            std::sort(result.missing.begin(), result.missing.end());
        } else if (!forward.empty())
            result.missing_declaration = !scope.declared;
        if (forward.empty()) {
            const bool proven =
                scope.required ? result.missing.empty() : (scope.declared && !result.size_mismatch);
            result.missing_forward = seen.empty() || !proven;
        }
    }
    return result;
}
} // namespace proofline::transformation
