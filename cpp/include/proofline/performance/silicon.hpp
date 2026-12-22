#pragma once

#include "proofline/performance/stage_fusion.hpp"
#include "proofline/resources/profile.hpp"

namespace proofline::performance {

struct SiliconPolicy {
    Tokens fp16_fallback_arches, fp8_formats, fp4_formats;
    double usable_fraction, unified_spill_bps;
    double training_work, training_syncs, training_param_copies, training_spill_transfers;
    double tile_memory_floor, tile_buffers, tile_side_min, tile_side_max;
    double split_depth, split_occupancy;
    [[nodiscard]] double tile_side(double on_chip_bytes, double element_bytes) const;
    [[nodiscard]] std::string
    effective_format(const resources::ResourceProfile& profile, const std::string& requested) const;
};

// The raw graph can vary by target (the tiled-traffic bound is captured with
// a specific fast-memory budget). Each target therefore carries its own plan.
struct SiliconRequest {
    const graph::Plan& graph;
    std::span<const microarch::Stage> demand;
    graph::Boundary bytes;
    const resources::ResourceProfile& profile;
    double sfu_fp32_ratio;
    std::string_view trace_format;
};

struct SiliconResult {
    microarch::Estimate cost;
    std::string effective_format;
    double absolute_seconds;
    double on_chip_bytes;
    double usable_bytes;
    double spill_transfers;
    std::string_view dominant_wall;
    double floor_us;
};

[[nodiscard]] SiliconResult assess_hardware(
    const SiliconRequest& request,
    const SiliconPolicy& policy,
    graph::Phase phase,
    const std::string& requested,
    double cache_bytes
);

[[nodiscard]] std::vector<SiliconResult> compare_hardware(
    std::span<const SiliconRequest> requests,
    const SiliconPolicy& policy,
    graph::Phase phase,
    const std::string& requested,
    double cache_bytes
);

} // namespace proofline::performance
