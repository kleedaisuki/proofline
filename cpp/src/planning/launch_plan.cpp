#include <proofline/planning/launch_plan.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::planning::deployment {

ExpertTiers
stored_tiers(
    const ExpertStorage& storage,
    const routing::Tiers& tiers,
    const OffloadPolicy& policy,
    Count prompt,
    Count generated,
    Count batch,
    Count spec_tokens
) {
    // Verification and draft state apply only when the request actually decodes.
    if (!generated)
        spec_tokens = 0;
    if (!batch || spec_tokens >= std::numeric_limits<Count>::max() / batch)
        throw std::invalid_argument("invalid verification batch for tiered placement");
    const Count tokens = batch * (1 + spec_tokens);
    const double link_row = tokens * storage.width * policy.link_element_bytes;
    const routing::Footprint model{
        storage.layers,
        storage.experts,
        storage.top_k,
        tokens,
        storage.backbone,
        storage.pool,
        storage.host_table,
        spec_tokens ? storage.speculative : 0.,
        batch * storage.state_elements * policy.ssm_state_bytes,
        2 * link_row,
        policy.table_sync_rows * link_row
    };
    const routing::Cache cache{
        storage.global_layers,
        storage.sliding_layers,
        storage.window,
        storage.budget,
        policy.compressed_kv_stride,
        prompt,
        generated,
        batch * storage.kv_bytes
    };
    return {model, cache, tiers};
}

ExpertTiers
expert_tiers(
    const ModelShape& shape,
    const inference::Precision& precision,
    const routing::Tiers& tiers,
    const OffloadPolicy& policy,
    Count prompt,
    Count generated,
    Count batch,
    Count spec_tokens
) {
    const inference::Architecture arch = shape.architecture();
    const inference::Mixer& m = arch.mixer;
    const inference::FeedForward& f = arch.ff;
    const double head = m.width * arch.embedding.vocabulary;
    const double backbone = (m.layers * arch.mixer_params
                             + f.moe_layers * arch.shared_moe_params
                             + (m.layers - f.moe_layers) * arch.dense_mlp_params
                             + head * (arch.embedding.tied ? 1 : 2)
                             + arch.embedding.vision_params)
                                * precision.weight_bytes
                            + head * (precision.head_bytes - precision.weight_bytes);
    const Count recurrent = m.layers - m.global_layers - m.sliding_layers;
    const ExpertStorage storage{
        m.layers,
        f.experts,
        f.selected,
        m.width,
        backbone,
        f.moe_layers * arch.routed_moe_params * precision.weight_bytes,
        shape.ngram_params * precision.weight_bytes,
        shape.mtp_params * precision.weight_bytes,
        recurrent * m.state_elements,
        m.global_layers,
        m.sliding_layers,
        m.window,
        m.sparse_budget,
        m.kv_elements * precision.kv_bytes
    };
    return stored_tiers(storage, tiers, policy, prompt, generated, batch, spec_tokens);
}

LaunchSizing
launch_sizing(const Recommendation& study) {
    const Outcome& result = study.primary;
    return {
        result.degree,
        result.replicas,
        result.max_batch,
        result.colocated ? result.colocated->latency.batch : 0,
        result.fits_vram,
        study.evaluate_expert_offload,
        result.weights_bytes
    };
}

LaunchPlan
plan_launch(
    const LaunchTarget& target,
    const LaunchPolicy& policy,
    const LaunchSizing& sizing,
    const std::optional<ExpertTiers>& tiers
) {
    if (!target.devices || target.generated > std::numeric_limits<Count>::max() - target.prompt)
        throw std::invalid_argument("launch: invalid fleet size or context length");
    const Count tp = target.tp ? target.tp : std::max<Count>(1, sizing.degree);
    const Count pp = std::max<Count>(1, target.pp);
    const Count ep = std::max<Count>(1, target.ep);
    const Count replicas =
        sizing.replicas ? sizing.replicas : std::max<Count>(1, target.devices / tp);
    const Count dp = target.dp ? target.dp : replicas;
    const Count fallback = std::max<Count>(1, std::min(policy.max_fallback_seqs, sizing.max_batch));
    const Count batch = sizing.batch ? sizing.batch : fallback;
    std::optional<OffloadAssessment> assessment = sizing.prior;
    std::optional<routing::Placement> placement;
    if (!assessment && sizing.evaluate_expert_offload) {
        if (!tiers)
            throw std::invalid_argument("launch: requested expert placement needs memory tiers");
        placement = routing::place(tiers->model, tiers->cache, tiers->tiers);
        assessment =
            OffloadAssessment{placement->fits, tiers->model.layers - placement->resident_layers};
    }
    const bool pinned =
        target.moe && !sizing.fits_vram && assessment && assessment->supports_pinning();
    Count layers = target.layers;
    if (!sizing.fits_vram && !pinned) {
        // Reproduce the legacy generation probe's decimal GB boundary before
        // applying the user's binary GiB minimum and full layer rounding.
        const double bytes =
            std::max(policy.minimum_weights_bytes, sizing.weights_bytes / 1e9 * 1e9);
        if (!(bytes > 0 && policy.usable_bytes >= 0))
            throw std::invalid_argument("launch: invalid byte budget");
        const double available = std::floor(layers * policy.usable_bytes / bytes);
        if (available < static_cast<double>(layers))
            layers = static_cast<Count>(available);
    }
    return {
        tp,
        pp,
        dp,
        ep,
        target.prompt + target.generated,
        batch,
        std::min(batch, policy.max_parallel),
        layers,
        std::max(tp, ep),
        sizing.fits_vram,
        pinned,
        placement
    };
}
} // namespace proofline::planning::deployment
