#include "proofline/nongemm.hpp"
#include <array>
#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::nongemm;
    const Machine machine{100., 100., 100., 100., 0., 1.};
    const Overlap score = overlap(machine, {100., 300., 200., 200., 1., 1., 0.5});
    assert(score.scalar == 3. && score.tensor == 2. && score.seconds == 4.);

    // Equal aggregate time on two resources: keep the first stage's winner.
    const std::array<Projection, 2> jobs{
        Projection{0., 0., 0., 0., 100.},
        Projection{100., 100., 100., 100., 0.}
    };
    const std::array<std::size_t, 2> first_memory{0, 1};
    const std::array<std::size_t, 2> first_tensor{1, 0};
    assert(grouped(machine, jobs, first_memory, 0., 0.).binding == 0);
    assert(grouped(machine, jobs, first_tensor, 0., 0.).binding == 1);
    bool rejected = false;
    try {
        const std::array<std::size_t, 1> invalid{2};
        (void)grouped(machine, jobs, invalid, 0., 0.);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    // The full-row shards dominate per-element math, but enough tail shards
    // can make per-block work the bottleneck.
    const WaveShape geometry{1., 100., 4., 10., 5.};
    assert(geometry.floor(1., 0.) == 100.);
    assert(geometry.floor(1., 30.) == 160.);
    assert(geometry.floor(0., 1.) == 5.);
    const Work local{100., 5., 5., 1., 1., 1., 0., 0., 0.};
    const Work merge{0., 0., 0., 1., 1., 0., 0., 1., 30.};
    const Duration split = reduction(machine, geometry, local, merge, false);
    assert(split.seconds == 2.6 && split.binding == 1);
    const Duration scalar = reduction(machine, geometry, local, merge, true);
    assert(scalar.seconds == 2.6 && scalar.binding == 6);
}
