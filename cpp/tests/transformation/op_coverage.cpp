#include "proofline/transformation/op_coverage.hpp"
#include <cassert>
using namespace proofline::transformation;

int
main() {
    const std::unordered_set<proofline::semantics::Id> work{3, 5, 8};
    CoverageScope scope{true, true, 3, work, work};
    assert(assess_coverage(scope, {{3, 5, 8}}, {}).complete());
    assert(assess_coverage(scope, {{3}}, {{5, 8}}).complete());
    assert(assess_coverage(scope, {{3, 5}}, {{5, 8}}).overlap.front() == 5);
    const auto duplicate = assess_coverage(scope, {{3}, {3, 5}}, {{8}});
    assert(!duplicate.complete() && duplicate.covered == 1 && duplicate.missing.size() == 2);
    const auto partial = assess_coverage(scope, {}, {{3, 5}, {8, 10}});
    assert(
        !partial.complete() && partial.forward_errors.front().reason == CoverageError::OutsideGraph
    );
    scope.allow_hoist = false;
    assert(assess_coverage(scope, {{3, 5, 8}}, {}).cache_forbidden);
    scope.required.reset();
    scope.declared.reset();
    assert(assess_coverage(scope, {}, {{3, 5, 8}}).missing_declaration);
}
