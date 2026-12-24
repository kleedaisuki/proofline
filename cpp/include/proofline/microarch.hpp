#pragma once

#include "proofline/resources/memory_tier.hpp"

#include <cstddef>
#include <span>

namespace proofline::microarch {

// Batch is outside the tile loop. A systolic array instead pads batch * rows as a
// single dimension. Zero rows or columns denote an unspecified matrix shape.
// Trailing fields carry default initializers to preserve aggregate initialization.
struct Stage {
    double tensor, alu, sfu;
    double params, working_set, saved;
    double batch, rows, columns, depth;
    bool matrix, barrier;
    // Phase 2B exact per-stage backward, mixed-precision, SFU-emulation & fiber fields:
    double bwd_tensor{};
    double bwd_alu{};
    double bwd_sfu{};
    bool has_explicit_bwd{false};
    double fiber_bytes{};
    double sfu_emu_cost{6.0};
    double tc_rate_override{};
    double alu_rate_override{};
    bool uses_tensor_core{true};
};

struct Machine {
    double tensor_rate, alu_rate, sfu_rate;
    double bandwidth, l2_bandwidth, spill_bandwidth, fabric_bandwidth;
    double usable_bytes, l2_bytes, on_chip_bytes;
    double sms, cluster_size, array_width;
    double launch_us, grid_sync_us, cluster_sync_us;
    // Phase 2B unified K-tier & exact hardware unit fields:
    double fp32_alu_rate{};
    double sfu_emu_cost{6.0};
    double physical_vram_bytes{};
    double l1_smem_rf_bytes{};
    resources::MemoryHierarchy hierarchy{};
};

// Policy is resolved by the frontend. The kernel knows no hardware names,
// operator names, storage formats or phases.
struct Scenario {
    double traffic, serial_steps, params, inputs, outputs, cache;
    double work_scale, sync_scale, param_copies, spill_transfers;
    double tile_side, split_depth, split_occupancy;
    // Phase 2B unified K-tier & emulation/regime controls:
    double ktier_l2_traffic{};
    double uncond_required{};
    double uncond_spill_transfers{1.0};
    bool allow_sfu_emulation{true};
    bool warm_cache{false};
};

// Explicit schedule parameters for schedule-conditioned L1 bounds (Wall 1 / Wall 4).
struct ScheduleConfig {
    double tile_m{};
    double tile_n{};
    double tile_k{};
    std::size_t split_k{1};
    bool stream_k{false};
    double smem_per_cta_bytes{};
    double regs_per_cta_bytes{};
    bool allow_sfu_emulation{true};
    bool cross_stage_concurrent{false};
    bool apply_mxu_padding{true};
};

struct Estimate {
    double tensor{}, alu{}, sfu{};
    double wave_us{}, tensor_us{}, alu_us{}, sfu_us{};
    double memory_us{}, l2_us{}, serial_us{}, sync_us{}, spill_us{}, fabric_us{};
    double wave_efficiency{}, cluster_capacity{}, total_params{}, working_set{};
    double required{}, spill{}, chips{};
    std::size_t grid_syncs{}, cluster_syncs{};
    bool l2_resident{};
    // Phase 2B sound unconditional vs schedule-conditioned L1 breakdown:
    double alu_sfu_farkas_us{};
    double ktier_cold_us{};
    double ktier_warm_us{};
    double uncond_spill_us{};
    double uncond_cold_floor_us{};
    double uncond_warm_floor_us{};
    double sched_floor_us{};
    double mxu_ws_efficiency{1.0};
    double mixed_tc_us{};
    double mixed_alu_us{};
    bool schedule_feasible{true};
};

[[nodiscard]] Estimate
evaluate(std::span<const Stage> stages, const Machine& machine, const Scenario& scenario);

[[nodiscard]] Estimate evaluate_schedule(
    std::span<const Stage> stages,
    const Machine& machine,
    const Scenario& scenario,
    const ScheduleConfig& schedule
);
} // namespace proofline::microarch
