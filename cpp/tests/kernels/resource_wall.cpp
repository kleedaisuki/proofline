#include "proofline/kernels/resource_wall.hpp"
#include <cassert>

int
main() {
    using namespace proofline::kernels;
    ResourceRequest<double> request{
        {{}, {}, {0}, {1}},
        {{1, 32}, {2, 32}, {3, 32}, {4, 32}},
        {{10, 16, {0, 3}, false, false}, {20, 16, {1, 2}, false, false}},
        true,
        false,
        true,
        4,
        8,
        36,
        64
    };
    const auto cycle = assess_wall(request, 0.);
    assert(!cycle.verified && cycle.registers == 40);
    assert(cycle.dual_bytes == 34 && cycle.dual_fits == true);
    request.claims[0].stages = {0, 2};
    request.claims[1].stages = {1, 3};
    const auto disjoint = assess_wall(request, 0.);
    assert(disjoint.verified && disjoint.registers == 24);
    const proofline::occupancy::Limits limits{
        32,
        64,
        32,
        1024,
        255,
        65536,
        65536,
        4,
        256,
        256,
        1024,
        227 * 1024,
        228 * 1024,
        true
    };
    const ResourceAdmission admitted = admit_wall(disjoint, limits, 128, 1);
    assert(admitted.feasible && admitted.resident_ctas > 0 && admitted.occupancy_pct > 0);
    assert(!admit_wall(disjoint, limits, 128, 0).feasible);
    request.claims[1].stages = {};
    request.byte_limit = 30;
    assert(!assess_wall(request, 0.).dual_fits.has_value());
    request.claims = {{10, 16, {0, 1, 2, 3}, false, false}};
    assert(!assess_wall(request, 0.).dual_bytes.has_value());
    request.claims = {{10, 16, {0, 1}, false, false}};
    const auto supplemented = assess_wall(request, 0.);
    assert(supplemented.basis == MemoryBasis::supplemented && supplemented.dual_bytes == 18);
}
