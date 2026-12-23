#pragma once

#include <proofline/planning/deployment.hpp>
#include <proofline/planning/model_shape.hpp>
#include <proofline/routing.hpp>

namespace proofline::planning::deployment {

struct OffloadPolicy {
    double link_element_bytes, table_sync_rows, ssm_state_bytes;
    Count compressed_kv_stride;
};

struct ExpertTiers {
    routing::Footprint model;
    routing::Cache cache;
    routing::Tiers tiers;
};

// Physical storage of the resolved model before batch and request scaling.
// A GGUF header can supply these values directly, preserving its actual block packing.
struct ExpertStorage {
    Count layers, experts, top_k;
    double width, backbone, pool, host_table, speculative, state_elements;
    Count global_layers, sliding_layers, window, budget;
    double kv_bytes;
};

[[nodiscard]] ExpertTiers stored_tiers(
    const ExpertStorage& storage,
    const routing::Tiers& tiers,
    const OffloadPolicy& policy,
    Count prompt,
    Count generated,
    Count batch = 1,
    Count spec_tokens = 0
);

[[nodiscard]] ExpertTiers expert_tiers(
    const ModelShape& shape,
    const inference::Precision& precision,
    const routing::Tiers& tiers,
    const OffloadPolicy& policy,
    Count prompt,
    Count generated,
    Count batch = 1,
    Count spec_tokens = 0
);

struct LaunchPolicy {
    Count max_fallback_seqs, max_parallel;
    double minimum_weights_bytes, usable_bytes;
};

// A zero parallelism override inherits the matching recommendation or default.
struct LaunchTarget {
    Count devices, layers, prompt, generated;
    bool moe;
    Count tp{}, pp{}, dp{}, ep{};
};

// Only the serving facts consumed by launch planning cross this boundary.
// A prior offload assessment, including a failed assessment, wins over probing.
struct OffloadAssessment {
    bool fits;
    Count host_layers;

    [[nodiscard]] bool
    supports_pinning() const noexcept {
        return fits && host_layers > 0;
    }
};

struct LaunchSizing {
    Count degree, replicas, max_batch, batch;
    bool fits_vram, evaluate_expert_offload;
    double weights_bytes;
    std::optional<OffloadAssessment> prior{};
};

[[nodiscard]] LaunchSizing launch_sizing(const Recommendation& study);

struct LaunchPlan {
    Count tp, pp, dp, ep, context, batch, parallel, gpu_layers, expert_parallel;
    bool fits, pinned;
    std::optional<routing::Placement> offload;
};

[[nodiscard]] LaunchPlan plan_launch(
    const LaunchTarget& target,
    const LaunchPolicy& policy,
    const LaunchSizing& sizing,
    const std::optional<ExpertTiers>& tiers = {}
);
} // namespace proofline::planning::deployment
