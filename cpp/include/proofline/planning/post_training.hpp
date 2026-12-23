#pragma once
#include "proofline/inference.hpp"
#include <string>
#include <variant>

namespace proofline::planning::post_training {
using inference::Count;

struct Policy {
    double quantized_threshold, fallback_fraction, remat_fraction;
    double remat_streams, scratch_streams, saved_streams;
    double full_update_ratio, rollout_threshold_pct;
};

struct Adapter {
    Count rank, target_modules, accumulation;
    double base_bytes, activation_bytes;
    bool checkpointing;
};

struct Device {
    double matrix_rate, bandwidth, launch_seconds, usable_bytes;
};

// The host binds a concrete module trace or a metadata-only architecture.
struct Module {
    double parameters, linear_widths, forward_work, forward_traffic, saved, stages;
};

using Base = std::variant<Module, inference::Architecture>;

struct AdapterEstimate {
    bool quantized, fits;
    double parameters, trainable, frozen_bytes, adapter_bytes, activation_bytes;
    double total_bytes, full_bytes, step_seconds;
    std::string binding;
};

[[nodiscard]] AdapterEstimate lora(
    const Base& base,
    const Policy& policy,
    const Adapter& adapter,
    const Device& device,
    Count batch,
    Count sequence
);

struct Group {
    Count prompts, size;
    bool resident_reference;
    // Rank zero selects a full policy update.
    Adapter update;
};

struct GroupEstimate {
    Count sequences;
    double rollout_ms, reference_ms, policy_ms, peak_gib, rollout_share;
    bool rollout_limited, fits;
};

// The rollout request owns prompt/decode lengths. Reference and update cover
// the complete trajectory with their own precision and rate.
[[nodiscard]] GroupEstimate grpo(
    const inference::Plan& rollout,
    const inference::Machine& ref_machine,
    const inference::Precision& ref_precision,
    const Device& device,
    const Policy& policy,
    const Group& group
);

struct Diffusion {
    double stage_us, floor_us, decoder_us, work_gflop, traffic_mb;
};

struct GenerationEstimate {
    Count multiplier;
    double step_ms, denoise_ms, floor_ms, decoder_ms, work_tflop, traffic_gb;
};

[[nodiscard]] GenerationEstimate diffusion(const Diffusion& model, Count steps, double guidance);
} // namespace proofline::planning::post_training
