#include "proofline/planning/post_training.hpp"
#include <cassert>

int
main() {
    using namespace proofline::planning::post_training;
    const Policy policy{1, 0.01, 0.25, 1, 1, 5, 4, 50};
    const Device device{1e12, 1e10, 1e-6, 1e8};
    Adapter update{8, 7, 1, 0.55, 2, true};
    const Module trace{1e6, 1024, 1e8, 1e7, 10000, 4};
    const AdapterEstimate checkpointed = lora(trace, policy, update, device, 2, 128);
    assert(checkpointed.quantized && checkpointed.fits);
    assert(checkpointed.trainable == 8192 && checkpointed.activation_bytes == 2500);
    update.checkpointing = false;
    const AdapterEstimate stored = lora(trace, policy, update, device, 2, 128);
    assert(stored.total_bytes - checkpointed.total_bytes == 7500);
    const GenerationEstimate guided = diffusion({10, 5, 20, 500, 700}, 50, 1.1);
    assert(guided.multiplier == 2 && guided.work_tflop == 50 && guided.denoise_ms == 1);

    namespace inference = proofline::inference;
    const inference::Architecture model{
        {5, 1, 3, 65, 0, 128, 8, 2, 16, 16, 32, 64, 40960, 1, 64, 1024},
        {3, 384, 256, 256, 2, 8, 2, 1},
        {1024, 0, 0, 0, false, false}
    };
    const inference::Plan rollout{
        model,
        {30e12, 15e12, 70e9, 1e-6},
        {0.5625, 2, 1, 2, 1.05, false},
        {5, 6, 6, 6, 6, 4, 32, 128},
        {128, 16, 96, 0, inference::Routing::Balanced},
    };
    const GroupEstimate adapter =
        grpo(rollout, rollout.device, rollout.precision, device, policy, {2, 4, true, update});
    assert(adapter.sequences == 8 && adapter.policy_ms > 0 && adapter.reference_ms > 0);
    update.rank = 0;
    const GroupEstimate full =
        grpo(rollout, rollout.device, rollout.precision, device, policy, {2, 4, true, update});
    assert(full.rollout_ms == adapter.rollout_ms && full.policy_ms == 4 * full.reference_ms);
    const GroupEstimate offloaded =
        grpo(rollout, rollout.device, rollout.precision, device, policy, {2, 4, false, update});
    assert(offloaded.peak_gib < full.peak_gib && offloaded.reference_ms == full.reference_ms);
}
