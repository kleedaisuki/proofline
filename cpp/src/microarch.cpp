#include "proofline/microarch.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::microarch {
namespace {
double
grid_size(const Stage& stage, double side, double sms) {
    if (stage.rows == 0 || stage.columns == 0) {
        return sms;
    }
    return stage.batch * std::ceil(stage.rows / side) * std::ceil(stage.columns / side);
}

double
efficiency(const Stage& stage, const Machine& machine, double blocks) {
    const double width = machine.array_width;
    if (width > 0) {
        if (stage.rows == 0 || stage.columns == 0) {
            return 1;
        }
        const auto fill = [width](double n) { return n / (std::ceil(n / width) * width); };
        return fill(stage.batch * stage.rows) * fill(stage.columns);
    }
    return blocks / (std::ceil(blocks / machine.sms) * machine.sms);
}

void
require_positive(double value, const char* message) {
    if (!std::isfinite(value) || value <= 0) {
        throw std::invalid_argument(message);
    }
}
} // namespace

Estimate
evaluate(std::span<const Stage> stages, const Machine& machine, const Scenario& scenario) {
    require_positive(machine.tensor_rate, "tensor throughput must be positive");
    require_positive(machine.alu_rate, "ALU throughput must be positive");
    require_positive(machine.sfu_rate, "SFU throughput must be positive");
    require_positive(machine.bandwidth, "memory bandwidth must be positive");
    require_positive(machine.sms, "SM count must be positive");
    require_positive(scenario.tile_side, "tile side must be positive");
    require_positive(machine.usable_bytes, "usable memory must be positive");

    Estimate result{};
    result.cluster_capacity = machine.on_chip_bytes * machine.cluster_size;
    double weighted_fill = 0;
    double matrix_work = 0;
    double activations = scenario.inputs + scenario.outputs;
    const double split_limit = std::max(1.0, std::floor(machine.sms * scenario.split_occupancy));
    for (const Stage& stage : stages) {
        const double work = stage.tensor * scenario.work_scale;
        result.tensor += work;
        result.alu += stage.alu * scenario.work_scale;
        result.sfu += stage.sfu * scenario.work_scale;
        result.total_params += stage.params;
        activations = std::max(activations, stage.saved);

        const double blocks = grid_size(stage, scenario.tile_side, machine.sms);
        if (work > 0) {
            const double fill = stage.matrix ? efficiency(stage, machine, blocks) : 1;
            result.wave_us += (work / machine.tensor_rate) * 1e6 / fill;
            if (stage.matrix) {
                weighted_fill += work * fill;
                matrix_work += work;
            }
        }

        // A split along K requires merging partial tiles even when the ordinary
        // reduction working set would have fit on a single SM.
        const bool split = stage.depth >= scenario.split_depth && blocks < split_limit;
        if (split || (stage.barrier && stage.working_set > machine.on_chip_bytes)) {
            if (stage.working_set > result.cluster_capacity || machine.cluster_size <= 1) {
                ++result.grid_syncs;
                result.sync_us += machine.grid_sync_us * scenario.sync_scale;
            } else if (stage.working_set > machine.on_chip_bytes) {
                ++result.cluster_syncs;
                result.sync_us += machine.cluster_sync_us * scenario.sync_scale;
            }
        }
    }
    result.wave_efficiency = matrix_work > 0 ? weighted_fill / matrix_work : 1;
    result.tensor_us = result.tensor / machine.tensor_rate * 1e6;
    result.alu_us = result.alu / machine.alu_rate * 1e6;
    result.sfu_us = result.sfu / machine.sfu_rate * 1e6;
    result.total_params = std::max(result.total_params, scenario.params);
    result.working_set = scenario.params + scenario.inputs + scenario.outputs;
    result.l2_resident = machine.l2_bytes > 0 && result.working_set <= machine.l2_bytes;
    result.memory_us = scenario.traffic / machine.bandwidth * 1e6;
    result.l2_us = result.l2_resident && machine.l2_bandwidth > 0
                       ? scenario.traffic / machine.l2_bandwidth * 1e6
                       : result.memory_us;
    result.serial_us = scenario.serial_steps * machine.launch_us;
    result.required = scenario.params * scenario.param_copies + scenario.cache + activations;
    result.spill = std::max(0.0, result.required - machine.usable_bytes);
    result.chips = std::max(1.0, std::ceil(result.required / machine.usable_bytes));
    if (result.spill > 0) {
        require_positive(machine.spill_bandwidth, "spill bandwidth must be positive");
        require_positive(machine.fabric_bandwidth, "fabric bandwidth must be positive");
        result.spill_us = result.spill * scenario.spill_transfers / machine.spill_bandwidth * 1e6;
        const double ring_bytes = 2 * (result.chips - 1) / result.chips * activations;
        result.fabric_us = ring_bytes / machine.fabric_bandwidth * 1e6;
    }
    return result;
}
} // namespace proofline::microarch
