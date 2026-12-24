#include "proofline/microarch.hpp"

#include <array>
#include <cmath>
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
    // Unconditional floor excludes schedule-dependent wave_us and sync_us;
    // Farkas ALU+SFU emulation bound: max(2/2e6, (2+6*3)/(2e6+6*1e6))*1e6 = 2.5 us < 3 us SFU-only.
    check(std::abs(gpu.alu_sfu_farkas_us - 2.5) < 1e-9);
    check(gpu.uncond_cold_floor_us == 256.0 && gpu.uncond_warm_floor_us == 128.0);
    run.cache = 1;
    hw.array_width = 16;
    const Estimate systolic = evaluate(stages, hw, run);
    check(systolic.spill == 1 && systolic.spill_us == 1 && systolic.chips == 2);
    check(systolic.wave_efficiency == 1.0 / 16 && systolic.fabric_us == 32);
    check(evaluate({}, hw, run).wave_efficiency == 1);

    // Phase 2B: Split-K / Stream-K schedule-conditioned pigeonhole wave quantization
    // Deep-K GEMM (256, 256, 8192) on 170-SM GPU: unconditional floor ignores 4-CTA wave inflation,
    // while ScheduleConfig(split_k=1) vs (split_k=42) vs Stream-K reflect exact SM pigeonhole.
    Machine rtx{209.5e12, 104.8e12, 6.55e12, 1792e9, 6500e9, 56e9, 56e9, 32e9, 96e6, 100e3, 170, 4, 0, 0.93, 2.0, 0.25};
    rtx.hierarchy = proofline::resources::MemoryHierarchy::from_legacy_gpu(
        356 * 1024.0, 96e6, 6500e9, 32e9, 1792e9, 170, 4.0, 56e9
    );
    const double deep_w = 2.0 * 256.0 * 256.0 * 8192.0;
    const double deep_q = 2.0 * (256.0 * 8192.0 + 8192.0 * 256.0 + 256.0 * 256.0);
    std::array<Stage, 1> deep_stage{
        {{deep_w, 0, 0, 2.0 * 8192 * 256, deep_q, 0, 1, 256, 256, 8192, true, false}}
    };
    Scenario deep_sc{deep_q, 1, 2.0 * 8192 * 256, 2.0 * 256 * 8192, 2.0 * 256 * 256, 0, 1, 1, 1, 1, 128, 4096, 0.5};
    const Estimate uncond = evaluate(deep_stage, rtx, deep_sc);
    check(uncond.uncond_cold_floor_us < 6.0);
    check(uncond.wave_us > 200.0);

    ScheduleConfig sched_no_split{.tile_m = 128, .tile_n = 128, .split_k = 1};
    ScheduleConfig sched_split42{.tile_m = 128, .tile_n = 128, .split_k = 42};
    ScheduleConfig sched_streamk{.tile_m = 64, .tile_n = 64, .tile_k = 32, .stream_k = true};
    const Estimate e_nosplit = evaluate_schedule(deep_stage, rtx, deep_sc, sched_no_split);
    const Estimate e_split42 = evaluate_schedule(deep_stage, rtx, deep_sc, sched_split42);
    const Estimate e_streamk = evaluate_schedule(deep_stage, rtx, deep_sc, sched_streamk);
    check(e_nosplit.wave_us > 200.0);
    check(e_split42.wave_us < 6.0 && e_split42.wave_efficiency > 0.95);
    check(e_streamk.wave_us < 6.0 && e_streamk.wave_efficiency > 0.95);

    // SMEM occupancy infeasibility check
    ScheduleConfig sched_oom{.tile_m = 128, .tile_n = 128, .smem_per_cta_bytes = 256e3};
    check(!evaluate_schedule(deep_stage, rtx, deep_sc, sched_oom).schedule_feasible);
}
