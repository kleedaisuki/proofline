#include "proofline/inference.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

namespace {
using namespace proofline::inference;

bool
close(double a, double b) {
    return std::abs(a - b) <= 1e-11 * std::max(std::abs(a), std::abs(b));
}

// Independently replay the demand stream used by the formal backend. Exercise
// sliding eviction, compressed-cache staircases, and multiple binding resources.
void
compare(const Plan& plan, Count batch) {
    const Estimate estimate = plan.evaluate(batch);
    double time = 0, bytes = 0, work = 0;
    Count step = 0;
    for (const Demand& demand : plan.decode_steps(batch)) {
        const double duration = std::max({
            demand.tensor_flops / plan.device.tensor_rate,
            demand.scalar_flops / plan.device.scalar_rate,
            demand.traffic_bytes / plan.device.bandwidth,
            demand.stages * plan.device.launch_seconds,
        });
        if (step == 0) {
            assert(close(estimate.first_time, duration));
        }
        if (++step == plan.request.generated) {
            assert(close(estimate.last_time, duration));
        }
        time += duration;
        bytes += demand.traffic_bytes;
        work += demand.tensor_flops + demand.scalar_flops;
    }
    assert(step == plan.request.generated);
    assert(close(time, estimate.decode_time));
    assert(close(bytes, estimate.decode_bytes));
    assert(close(work, estimate.decode_flops));
}

} // namespace

int
main() {
    using namespace proofline::inference;
    const FeedForward ff{3, 384, 256, 256, 2, 8, 2, 1};
    const Embedding embedding{1024, 0, 0, 0, false, false};
    for (const Count budget : {0, 23, 1000}) {
        const Mixer mixer{5, 1, 3, 65, budget, 128, 8, 2, 16, 16, 32, 64, 40960, 1, 64, 1024};
        const Architecture model{mixer, ff, embedding};
        for (const Count stride : {1, 7, 32, 512}) {
            const Coefficients coeff{5, 6, 6, 6, 6, 4, stride, 128};
            const Precision format{0.5625, 2, 1, 2, 1.05, false};
            for (const Count steps : {0, 1, 32, 65, 123, 4095}) {
                const Request request{16, steps, 3, 0, Routing::Independent};
                for (const Machine& machine : std::array{
                         Machine{300e12, 1e12, 800e9, 0.3e-6},
                         Machine{30e12, 15e12, 70e9, 1.0e-6},
                     }) {
                    const Plan plan{model, machine, format, coeff, request};
                    for (Count batch : {1, 17, 256}) {
                        compare(plan, batch);
                    }
                    if (!steps) {
                        const Replica replica{2e-6, 1e-8, 1, 4, 13};
                        const std::array<Count, 3> sizes{1, 17, 256};
                        for (const BatchPoint& point : plan.sweep(replica, sizes)) {
                            const double prefill = plan.evaluate(point.batch).prefill_time;
                            const double communication = 2e-6 + 13e-8 * point.batch;
                            assert(close(point.ttft_ms, (prefill + communication) * 1e3));
                            assert(point.tpot_ms == 0 && point.pure_tpot_ms == 0);
                            assert(point.throughput == 0);
                        }
                    }
                }
            }
        }
    }
}
