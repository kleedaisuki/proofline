#include "proofline/occupancy.hpp"
#include <stdexcept>
using namespace proofline::occupancy;

int
main() {
    // The closed-form solution must match a descending search on architectures
    // including non-power-of-two partitions and odd numbers of warps.
    for (const Count partitions : {1, 3, 4}) {
        const Limits limits{
            32,
            64,
            32,
            1024,
            255,
            65536,
            65536,
            partitions,
            256,
            128,
            1024,
            101376,
            102400,
            true
        };
        for (const Count threads : {32, 96, 128, 191, 1024, 1025}) {
            for (const double bytes : {0.0, 0.1, 10240.0, 101376.0, 101377.0}) {
                Count prior = 0;
                Count cliff = 0;
                for (Count regs = 1; regs <= 260; ++regs) {
                    const Result r = evaluate(limits, {regs, threads, bytes});
                    if (r.resident_ctas < prior)
                        cliff = regs - 1;
                    if (r.resident_ctas > prior && regs > 1)
                        throw std::logic_error("nonmonotone occupancy");
                    if (r.next_reg_cliff != cliff || primary_limiter(limits, r).empty())
                        throw std::logic_error("incorrect limiter or cliff");
                    prior = r.resident_ctas;
                }
            }
        }
    }
    if (!inflight(2000., 1e12, 200e-9, 100).sufficient)
        throw std::logic_error("inflight boundary");
}
