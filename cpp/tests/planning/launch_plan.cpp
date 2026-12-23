#include <cassert>
#include <proofline/planning/launch_plan.hpp>

int
main() {
    using namespace proofline::planning::deployment;
    const LaunchPolicy policy{64, 16, 1e8, 5e9};
    const LaunchTarget target{8, 80, 1024, 256, false};
    Recommendation study{};
    study.primary.degree = 4;
    study.primary.replicas = 2;
    study.primary.weights_bytes = 8e9;
    study.primary.max_batch = 100;
    const LaunchPlan small = plan_launch(target, policy, launch_sizing(study));
    assert(small.gpu_layers == 50 && small.batch == 64 && small.parallel == 16);
    assert(small.context == 1280 && small.tp == 4 && small.dp == 2);
    study.primary.colocated = Batch{};
    study.primary.colocated->latency.batch = 5;
    study.primary.fits_vram = true;
    const LaunchPlan fit = plan_launch(target, policy, launch_sizing(study));
    assert(fit.gpu_layers == 80 && fit.batch == 5 && fit.parallel == 5);
    proofline::planning::ModelShape shape{};
    shape.n_layers = 10;
    shape.d_model = 512;
    shape.n_q_heads = 8;
    shape.d_ff = 1024;
    shape.mlp_matrices = 3;
    shape.vocab_size = 4096;
    shape.n_routed_experts = 128;
    shape.top_k = 2;
    shape.moe_layer_freq = 1;
    shape.mtp_params = 5;
    const ExpertTiers tiers = expert_tiers(
        shape,
        {2, 2, 2, 2, 0, false},
        {false, 1e9, 1e11, 1e12, 1e11, 2e10},
        {2, 2, 2, 1},
        128,
        0,
        1,
        16
    );
    assert(tiers.model.verify_tokens == 1 && tiers.model.speculative == 0);
    // File metadata carries storage, including mixed quantization overheads.
    const ExpertStorage packed{10, 128, 2, 512, 1e7, 2e8, 1024, 512, 2048, 6, 2, 128, 0, 384};
    const ExpertTiers speculative = stored_tiers(packed, tiers.tiers, {2, 3, 4, 1}, 128, 64, 3, 5);
    assert(speculative.model.verify_tokens == 18);
    assert(speculative.model.speculative == 512);
    assert(speculative.model.state == 3 * 2048 * 4);
    assert(speculative.model.link_table_bytes == 3 * 18 * 512 * 2);
    assert(speculative.cache.bytes_per_position == 3 * 384);
    const LaunchTarget moe{1, 10, 128, 0, true};
    const LaunchPlan offload = plan_launch(moe, policy, {1, 1, 0, 0, false, true, 20e9}, tiers);
    assert(offload.offload && offload.pinned && offload.gpu_layers == 10);
    const LaunchPlan replay =
        plan_launch(moe, policy, {1, 1, 0, 0, false, false, 20e9, OffloadAssessment{true, 4}});
    assert(replay.pinned && !replay.offload && replay.gpu_layers == 10);
}
