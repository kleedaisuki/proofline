#pragma once

#include "proofline/evidence.hpp"

#include <optional>

namespace proofline::evidence {

// Elapsed times and analytical floors use the same clock unit (microseconds).
struct ModelFloors {
    double staged_us;
    double canonical_us;
};

struct TraceRequest {
    std::span<const Event> samples;
    Intervals windows;
    std::optional<std::size_t> steps;
    std::size_t kernel_limit;
    std::optional<ModelFloors> model;
};

struct KernelActivity {
    std::size_t label;
    double calls_per_step;
    double duration_us_per_step;
    double share_pct;
    double concurrency;
};

struct CopyActivity {
    // Source payloads may exceed machine integers. Keep references into samples
    // for the host to sum exactly, and expose any lost coverage separately.
    std::vector<std::size_t> sample_indices;
    bool clipped;
    double busy_us;
    double overlap_us;
    double exclusive_us;
};

struct TraceAttribution {
    std::size_t steps;
    double wall_us;
    double busy_us;
    double idle_us;
    // Without explicit step boundaries the observation supports GPU-span idle
    // time only, even when the caller provides a normalization count.
    std::optional<double> host_bubble_us;
    CopyActivity copies;
    std::vector<KernelActivity> kernels;
    std::optional<Attribution> model_gap;
};

[[nodiscard]] TraceAttribution attribute_trace(TraceRequest request);

struct LiveMeasurement {
    double eager_us;
    std::optional<double> replay_us;
    ModelFloors model;
};

struct LiveAttribution {
    std::optional<double> dispatch_us;
    Attribution model_gap;
};

[[nodiscard]] LiveAttribution attribute_live(LiveMeasurement sample);

// Static code evidence gives a modeled gap, independent of any wall-time observation.
struct FusionObservation {
    std::size_t launches;
    std::size_t canonical_nodes;
    double intermediate_mb;
    double canonical_traffic_mb;
    double launch_seconds;
    double bytes_per_second;
};

struct FusionGap {
    std::size_t extra_launches;
    double launch_us;
    double spill_us;

    [[nodiscard]] double
    total_us() const noexcept {
        return launch_us + spill_us;
    }
};

[[nodiscard]] FusionGap estimate_fusion_gap(FusionObservation observation);

} // namespace proofline::evidence
