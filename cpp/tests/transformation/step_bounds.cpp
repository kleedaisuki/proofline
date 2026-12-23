#include "proofline/transformation/step_bounds.hpp"
#include <cassert>
#include <limits>
using namespace proofline::transformation;

int
main() {
    StepBounds facts{
        .has_work = true,
        .forward = {{2., true}, 3., 4., 5.},
        .step = {{6., true}, 9., 12., 16.},
        .backward = {{4., true}, {5., true}, {2., true}, {3., true}, 2, 0, 3., 3., 5.},
    };
    assert(verify_step_bounds(facts).empty());
    // Each phase individually fits, but the sequential step still cannot
    // be shorter than its forward work plus overlapped backward duration.
    facts.step.fused.us = 5.998;
    const auto issues = verify_step_bounds(facts);
    assert(
        issues.size() == 1
        && issues.front().code == "training_step_fused_below_fwd_plus_bwd_overlapped"
    );
    assert(*issues.front().required == 6.);
    facts.step.fused.raw = false;
    assert(verify_step_bounds(facts).empty());
    facts.backward.serial.us = 4.997;
    assert(verify_step_bounds(facts).front().code == "bwd_serial_below_bwd_kernels_sum");
    facts.backward.displayed_kernels = 1;
    assert(verify_step_bounds(facts).empty());
    facts.backward.sum_us.reset();
    assert(verify_step_bounds(facts).front().code == "bwd_kernels_sum_overflow");
}
