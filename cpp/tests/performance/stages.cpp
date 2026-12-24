#include "proofline/stages.hpp"

#include <cmath>
#include <stdexcept>

namespace {
void
check(bool value) {
    if (!value) {
        throw std::runtime_error("stage estimate mismatch");
    }
}
} // namespace

int
main() {
    using namespace proofline::stages;
    const Machine m{100, 10, 1, 3, 200, 40};
    const Policy p{2, 2, 0.8};
    Trace trace{};
    trace.costs = {{400, 20}, {100, 80}};
    trace.serial_steps = {1, 2};
    trace.backward_ratios = {0.5, 2};
    trace.cache_hits = {0, 40};
    trace.max_reuse = 2;
    trace.parameter_bytes = 40;
    trace.peak_activation_bytes = 80;
    trace.kernels = 4;
    trace.minimum_io = 60;
    trace.unfused_bytes = 180;
    const Estimate normal = evaluate(trace, m, p);
    check(normal.forward == 12 && normal.train == 32 && normal.floor == 6);
    check(normal.eager == 24 && normal.unfused == 18 && normal.binding == "memory");
    // CE-8 fix: Stage 1 has miss=40 (40/10=4) and total L2 traffic=80 (80/40=2) concurrently:
    // max(4, 2) = 4 instead of unsound serial sum 4 + 1 = 5 -> cached_forward = 4 + 4 = 8.
    check(normal.resident && normal.cached_forward == 8 && normal.cached_floor == normal.floor);
    trace.weight_scale = 0.25;
    trace.parameter_reads = {20, 20, 40};
    const Estimate packed = evaluate(trace, m, p);
    check(packed.minimum_io == 30 && packed.unfused_bytes == 120 && packed.repeated_bytes == 10);
    check(std::abs(packed.fused_bytes - 40) < 1e-10);
    const Estimate phase = evaluate_phase(trace.costs, m, p, 60, 40, 120);
    check(phase.resident && phase.cached_forward == 6 && phase.cached_floor == 5);
    // Theorem 3.3 Pigeonhole warm floor above L2 capacity: minimum_io=500, L2=200 =>
    // warm HBM = max(0, 500 - 2*200) = 100 (10s), L2 = 500/40 = 12.5s => simultaneous max = 12.5s.
    const Estimate partial = evaluate_phase({{0, 500}}, m, p, 500, 250, 250);
    check(std::abs(partial.cached_floor - 12.5) < 1e-9);
    check(evaluate(Trace{}, m, p).forward == 0);
    trace.cache_hits.resize(1);
    try {
        (void)evaluate(trace, m, p);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 1;
}
