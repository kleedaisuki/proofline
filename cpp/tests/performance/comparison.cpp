#include "proofline/performance/comparison.hpp"

#include <cassert>
#include <cmath>
#include <limits>

using namespace proofline::performance;

int
main() {
    ComparisonRequest request;
    request.metrics = {
        {"fallback", "Latency", 0, false, 100, 200},
        {"target", "Latency", 1, false, 100, 105},
        {"throughput", "Throughput", 2, true, 100, 96},
    };
    request.limit_pct = 5;
    ComparisonResult result = compare(request);
    assert(result.passed && result.ordering == 0 && result.primary == "target");
    assert(result.changes.size() == 2 && result.changes.front().index == 1);

    request.metrics[1].candidate = std::nextafter(105., 106.);
    result = compare(request);
    assert(!result.passed && result.ordering == 1);
    request.metrics[1].candidate = std::nullopt;
    result = compare(request);
    assert(!result.passed && result.reason == GateReason::MissingPrimary);
    request.metrics[1].candidate = -1;
    result = compare(request);
    assert(!result.passed && result.reason == GateReason::InvalidPrimary);
    assert(result.rejected.size() == 1 && result.changes.front().index == 0);

    request.primary = "throughput";
    request.limit_pct = 4;
    result = compare(request);
    assert(result.passed && result.ordering == 0 && !result.regression_pct->negative);
    request.metrics[2].candidate = 110;
    request.limit_pct = -10;
    result = compare(request);
    assert(result.passed && result.ordering == 0 && result.regression_pct->negative);

    // Every integer bit remains observable even when both counters round
    // to the same binary64. Missing and zero have distinct verdicts.
    request.metrics = {{"work", "Work", 1, false, 1ull << 63, (1ull << 63) + 1}};
    request.primary.reset();
    request.limit_pct = 0;
    result = compare(request);
    assert(!result.passed && result.ordering == 1);
    request.metrics[0].baseline = 0;
    result = compare(request);
    assert(!result.passed && result.reason == GateReason::ZeroBaseline);
    request.metrics[0].candidate = 0;
    result = compare(request);
    assert(result.passed && result.ordering == 0);
    request.metrics[0].baseline = std::numeric_limits<double>::denorm_min();
    request.metrics[0].candidate = std::numeric_limits<double>::max();
    result = compare(request);
    assert(!result.passed && result.reason == GateReason::Overflow);
    request.baseline_error = "partial";
    request.limit_pct.reset();
    result = compare(request);
    assert(!result.passed && result.reason == GateReason::IncompleteTrace);
    assert(result.changes.empty() && result.rejected.empty() && !result.primary);
}
