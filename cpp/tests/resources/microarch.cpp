#include "proofline/microarch.hpp"

#include <array>
#include <stdexcept>

namespace {
void
check(bool value) {
    if (!value) {
        throw std::runtime_error("microarchitecture bound mismatch");
    }
}
} // namespace

int
main() {
    using namespace proofline::microarch;
    Machine hw{1e6, 2e6, 1e6, 1e6, 2e6, 1e6, 2e6, 128, 128, 32, 4, 2, 0, 1, 2, 1};
    Scenario run{256, 2, 64, 32, 32, 0, 1, 1, 1, 1, 32, 256, 0.5};
    std::array<Stage, 2> stages{
        {{4, 0, 0, 64, 128, 0, 1, 1, 32, 256, true, false},
         {0, 2, 3, 64, 48, 0, 1, 0, 0, 0, false, true}}
    };
    const Estimate gpu = evaluate(stages, hw, run);
    check(gpu.grid_syncs == 1 && gpu.cluster_syncs == 1 && gpu.sync_us == 3);
    check(gpu.wave_efficiency == 0.25 && gpu.wave_us == 16);
    check(gpu.spill == 0 && gpu.chips == 1 && gpu.total_params == 128);
    check(gpu.l2_resident && gpu.memory_us == 256 && gpu.l2_us == 128);
    run.cache = 1;
    hw.array_width = 16;
    const Estimate systolic = evaluate(stages, hw, run);
    check(systolic.spill == 1 && systolic.spill_us == 1 && systolic.chips == 2);
    check(systolic.wave_efficiency == 1.0 / 16 && systolic.fabric_us == 32);
    check(evaluate({}, hw, run).wave_efficiency == 1);
}
