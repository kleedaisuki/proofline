#pragma once

#include <cstddef>
#include <span>

namespace proofline::microarch {

// Batch is outside the tile loop. A systolic array instead pads batch * rows as a
// single dimension. Zero rows or columns denote an unspecified matrix shape.
struct Stage {
    double tensor, alu, sfu;
    double params, working_set, saved;
    double batch, rows, columns, depth;
    bool matrix, barrier;
};

struct Machine {
    double tensor_rate, alu_rate, sfu_rate;
    double bandwidth, l2_bandwidth, spill_bandwidth, fabric_bandwidth;
    double usable_bytes, l2_bytes, on_chip_bytes;
    double sms, cluster_size, array_width;
    double launch_us, grid_sync_us, cluster_sync_us;
};

// Policy is resolved by the frontend. The kernel knows no hardware names,
// operator names, storage formats or phases.
struct Scenario {
    double traffic, serial_steps, params, inputs, outputs, cache;
    double work_scale, sync_scale, param_copies, spill_transfers;
    double tile_side, split_depth, split_occupancy;
};

struct Estimate {
    double tensor{}, alu{}, sfu{};
    double wave_us{}, tensor_us{}, alu_us{}, sfu_us{};
    double memory_us{}, l2_us{}, serial_us{}, sync_us{}, spill_us{}, fabric_us{};
    double wave_efficiency{}, cluster_capacity{}, total_params{}, working_set{};
    double required{}, spill{}, chips{};
    std::size_t grid_syncs{}, cluster_syncs{};
    bool l2_resident{};
};

[[nodiscard]] Estimate
evaluate(std::span<const Stage> stages, const Machine& machine, const Scenario& scenario);
} // namespace proofline::microarch
