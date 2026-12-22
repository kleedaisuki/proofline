#include "proofline/planning/post_training.hpp"
#include "proofline/decimal.hpp"
#include "proofline/hardware.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::planning::post_training {
AdapterEstimate
lora(
    const Base& base,
    const Policy& policy,
    const Adapter& adapter,
    const Device& device,
    Count batch,
    Count sequence
) {
    if (!adapter.rank || !adapter.accumulation || !batch || !sequence)
        throw std::invalid_argument(
            "LoRA requires positive rank, accumulation, batch and sequence"
        );
    const double tokens = double(batch) * sequence;
    const bool remat = adapter.checkpointing;
    const double repeats = remat ? 3. : 2.;
    double parameters, trainable, activation, work, traffic, stages;
    if (const auto* model = std::get_if<inference::Architecture>(&base)) {
        const auto& m = model->mixer;
        const double layers = double(m.layers);
        const auto usage = inference::layer(*model, tokens, inference::Routing::Balanced);
        const double head = model->embedding.vocabulary * m.width;
        parameters = layers * usage.stored_params
                     + head * (model->embedding.tied ? 1 : 2)
                     + model->embedding.vision_params;
        const double active = layers * usage.compute_params + head;
        const Count attention = std::min<Count>(4, adapter.target_modules);
        const Count mlp = adapter.target_modules - attention;
        trainable = layers
                    * adapter.rank
                    * (attention * (2 * m.width) + mlp * (m.width + model->ff.dense_width));
        const double forward =
            2 * tokens * active
            + layers * tokens * m.query_heads * sequence * (m.key_width + m.value_width);
        // Frozen weights incur input-gradient work only. The low-rank adapter also computes dW.
        work = forward * repeats + 6 * tokens * trainable;
        const double stream = tokens * m.width * adapter.activation_bytes;
        traffic = (layers * usage.read_params + head) * adapter.base_bytes * repeats
                  + layers * stream * (remat ? 4 : 8);
        activation = stream
                     * (remat ? layers * policy.remat_streams + policy.scratch_streams
                              : layers * policy.saved_streams);
        stages = layers * (remat ? 6 : 4);
    } else {
        const Module& model_trace = std::get<Module>(base);
        parameters = model_trace.parameters;
        trainable = model_trace.linear_widths
                        ? model_trace.linear_widths * adapter.rank
                        : std::max(1., std::trunc(parameters * policy.fallback_fraction));
        work = model_trace.forward_work * repeats;
        traffic = parameters * adapter.base_bytes * repeats + model_trace.forward_traffic * 2;
        activation = model_trace.saved * (remat ? policy.remat_fraction : 1.);
        stages = std::max(1., model_trace.stages) * repeats;
    }
    traffic += trainable * 24 / adapter.accumulation;
    const auto bound = hardware::evaluate(
        {work, traffic, stages, device.matrix_rate},
        device.bandwidth,
        device.launch_seconds
    );
    const double frozen = parameters * adapter.base_bytes;
    const double trainable_bytes = trainable * (12 + 2 * adapter.activation_bytes);
    const double total = frozen + trainable_bytes + activation;
    return {
        adapter.base_bytes <= policy.quantized_threshold,
        total <= device.usable_bytes,
        parameters,
        trainable,
        frozen,
        trainable_bytes,
        activation,
        total,
        parameters * 16 + activation,
        bound.seconds,
        std::string(hardware::binding(bound))
    };
}

GroupEstimate
grpo(
    const inference::Plan& rollout,
    const inference::Machine& ref_machine,
    const inference::Precision& ref_precision,
    const Device& device,
    const Policy& policy,
    const Group& group
) {
    constexpr double gib = 1073741824.;
    const auto& request = rollout.request;
    if (!group.prompts
        || !group.size
        || group.prompts > std::numeric_limits<Count>::max() / group.size
        || !request.prompt
        || request.generated > std::numeric_limits<Count>::max() - request.prompt)
        throw std::invalid_argument("invalid GRPO group or sequence length");
    const Count sequences = group.prompts * group.size;
    const Count length = request.prompt + request.generated;
    const inference::Plan reference{
        rollout.architecture,
        ref_machine,
        ref_precision,
        rollout.costs,
        {length, 0, 0, 0, request.routing}
    };
    const auto generation = rollout.evaluate(sequences);
    const double rollout_ms = (generation.prefill_time + generation.decode_time) * 1e3;
    const double reference_ms = reference.evaluate(sequences).prefill_time * 1e3;
    const double parameters = generation.stored_params;
    const auto& m = rollout.architecture.mixer;
    const double element_bytes = group.update.activation_bytes;
    double update_ms, policy_gib;
    if (group.update.rank) {
        const auto update =
            lora(rollout.architecture, policy, group.update, device, sequences, length);
        // Preserve the published step contract: GRPO composes the LoRA report at its original
        // precision.
        update_ms = decimal::round_scaled(update.step_seconds * 1e3, 1000);
        policy_gib = decimal::round_scaled(update.total_bytes / gib, 1000);
    } else {
        update_ms = reference_ms * policy.full_update_ratio;
        const double streams = m.layers * policy.remat_streams + policy.scratch_streams;
        policy_gib = parameters * 16 / gib
                     + double(sequences) * length * m.width * element_bytes * streams / gib;
    }
    const double reference_gib = group.resident_reference ? parameters * element_bytes / gib : 0;
    const double peak =
        policy_gib + reference_gib + (generation.kv_retained + generation.state_bytes) / gib;
    const double share = 100 * rollout_ms / std::max(rollout_ms + reference_ms + update_ms, 1e-9);
    return {
        sequences,
        rollout_ms,
        reference_ms,
        update_ms,
        peak,
        share,
        share >= policy.rollout_threshold_pct,
        peak <= device.usable_bytes / gib
    };
}

GenerationEstimate
diffusion(const Diffusion& model, Count steps, double guidance) {
    const Count multiplier = guidance > 1 ? 2 : 1;
    const double step = model.stage_us * multiplier / 1e3;
    return {
        multiplier,
        step,
        step * steps,
        model.floor_us * multiplier / 1e3 * steps,
        model.decoder_us / 1e3,
        model.work_gflop * multiplier * steps / 1e3,
        model.traffic_mb * multiplier * steps / 1e3
    };
}
} // namespace proofline::planning::post_training
