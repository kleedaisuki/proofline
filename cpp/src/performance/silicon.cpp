#include "proofline/performance/silicon.hpp"
#include "proofline/performance/analysis.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace proofline::performance {
using resources::ResourceProfile;

namespace {

std::pair<std::string_view, double>
dominant_wall(const microarch::Estimate& e) {
    // Earlier walls win exact ties; synchronization and dispatch are serial.
    using Entry = std::pair<std::string_view, double>;
    const std::array<Entry, 7> walls{
        {{"wave_compute", e.wave_us},
         {"tensor_core", e.tensor_us},
         {"alu", e.alu_us},
         {"sfu", e.sfu_us},
         {"memory", e.memory_us},
         {e.sync_us > 0 ? "grid_sync" : "serial", e.serial_us + e.sync_us},
         {"pcie_offload", e.spill_us}}
    };
    return *std::ranges::max_element(walls, {}, &Entry::second);
}
} // namespace

double
SiliconPolicy::tile_side(double on_chip_bytes, double element_bytes) const {
    if (!(tile_side_min > 0
          && tile_side_min <= tile_side_max
          && tile_buffers > 0
          && element_bytes > 0))
        throw std::invalid_argument("invalid microarchitecture tile policy");
    const double budget =
        std::max(tile_memory_floor, on_chip_bytes) / (tile_buffers * element_bytes);
    const double side = std::exp2(std::floor(std::log2(std::sqrt(budget))));
    return std::clamp(side, tile_side_min, tile_side_max);
}

std::string
SiliconPolicy::effective_format(
    const ResourceProfile& profile,
    const std::string& requested
) const {
    const bool bf16 = profile.supports("supports_bf16");
    if ((requested == "bf16" && !bf16)
        || (fp8_formats.contains(requested) && !profile.supports("supports_fp8"))
        || (fp4_formats.contains(requested) && !profile.supports("supports_fp4"))) {
        if (bf16)
            return "bf16";
        return fp16_fallback_arches.contains(profile.device().architecture) ? "fp16" : "fp32";
    }
    return requested;
}

SiliconResult
assess_hardware(
    const SiliconRequest& r,
    const SiliconPolicy& policy,
    graph::Phase phase,
    const std::string& requested,
    double cache_bytes
) {
    const auto& p = r.profile;
    const auto& d = p.device();
    const auto bound = r.graph.evaluate(dag_target(p, r.trace_format), phase);
    const bool forward = phase == graph::Phase::Forward || phase == graph::Phase::PersistentForward;
    const std::string format = policy.effective_format(p, requested);
    const double on_chip = std::max(d.shared_bytes + d.tensor_memory_bytes, 1024.);
    const double width = std::max(1., std::ceil(p.storage_bytes(format)));
    const microarch::Machine machine{
        .tensor_rate = p.peak_flops(format),
        .alu_rate = p.peak_flops("fp32"),
        .sfu_rate = p.sfu_flops(r.sfu_fp32_ratio),
        .bandwidth = d.bandwidth,
        .l2_bandwidth = d.cache_bandwidth,
        .spill_bandwidth = p.spill_bandwidth(policy.unified_spill_bps),
        .fabric_bandwidth = std::max(
            1.,
            d.interconnect_bandwidth != 0 ? d.interconnect_bandwidth : d.host_bandwidth
        ),
        .usable_bytes = std::max(1., p.usable_vram_bytes(0., policy.usable_fraction)),
        .l2_bytes = d.cache_capacity,
        .on_chip_bytes = on_chip,
        .sms = std::max(1., d.sms),
        .cluster_size = std::max(1., d.cluster_size),
        .array_width = d.array_width,
        .launch_us = d.graph_seconds * 1e6,
        .grid_sync_us = d.grid_sync_seconds * 1e6,
        .cluster_sync_us = d.cluster_sync_seconds * 1e6
    };
    const microarch::Scenario scenario{
        .traffic = bound.minimum_io,
        .serial_steps = bound.steps,
        .params = r.bytes.parameters,
        .inputs = r.bytes.inputs,
        .outputs = r.bytes.outputs,
        .cache = std::max(0., cache_bytes),
        .work_scale = forward ? 1. : policy.training_work,
        .sync_scale = forward ? 1. : policy.training_syncs,
        .param_copies = forward ? 1. : policy.training_param_copies,
        .spill_transfers = forward ? 1. : policy.training_spill_transfers,
        .tile_side = policy.tile_side(on_chip, width),
        .split_depth = policy.split_depth,
        .split_occupancy = policy.split_occupancy
    };
    const auto cost = microarch::evaluate(r.demand, machine, scenario);
    const auto [wall, floor] = dominant_wall(cost);
    return {
        cost,
        format,
        bound.floor,
        on_chip,
        machine.usable_bytes,
        scenario.spill_transfers,
        wall,
        floor
    };
}

std::vector<SiliconResult>
compare_hardware(
    std::span<const SiliconRequest> requests,
    const SiliconPolicy& policy,
    graph::Phase phase,
    const std::string& requested,
    double cache_bytes
) {
    std::vector<SiliconResult> results;
    results.reserve(requests.size());
    for (const auto& r : requests)
        results.push_back(assess_hardware(r, policy, phase, requested, cache_bytes));
    return results;
}
} // namespace proofline::performance
