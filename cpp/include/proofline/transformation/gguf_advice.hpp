#pragma once

#include <proofline/routing.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace proofline::transformation::gguf {

using Count = std::uint64_t;

// After GGUF decoding, the advisor only needs the second extent and the
// rank to distinguish dense matrices from expert banks and vectors.
struct Tensor {
    std::string name;
    Count rank, rows, type;
    double payload_bytes;
    bool nonlinear;
};

struct Weights {
    Count layers, width, ssm_layers, ssm_heads, ssm_inner, ssm_state;
    Count experts, active_experts;
    double active_bytes, routed_bytes, backbone_bytes, ngram_bytes, mtp_bytes;
};

struct Target {
    Count sms;
    double bandwidth, dispatch_seconds;
};

struct Policy {
    double dispatch_steps, dispatch_floor_us;
    Count rows_per_block;
    double idle_tax, nonlinear_share;
    Count mmvq_max_batch;
    double small_batch_tax, large_batch_tax, gap_share;
    Count max_draft_length;
    double moe_scale, dense_scale, min_gain;
};

struct Draft {
    Count tokens;
    double cycle_ms, proposal_ms, accepted;
    bool block_diffusion;
};

struct Study {
    Weights weights;
    Target target;
    Policy policy;
    Count batch, prompt;
    bool generating, external_draft, fits;
    double prefill_seconds, token_ms;
    std::optional<Draft> draft;
    std::optional<double> measured_ms;

    [[nodiscard]] bool
    needs_offload() const noexcept {
        return (!fits && weights.experts > 0) || weights.ngram_bytes > 0;
    }
};

enum class Change { Lookup, Horizontal, Persistent, DraftLength, Offload, Strip };

struct Recommendation {
    Change change;
    double saved_us, share_pct;
};

struct Trial {
    Count tokens, verify_batch;
    double expected, throughput;
};

struct Blocker {
    Count layer;
    std::vector<std::pair<std::string, Count>> formats;
};

struct Advice {
    std::vector<Recommendation> ranked;
    std::vector<Blocker> blockers;
    std::vector<Trial> sweep;
    Count verify_batch{}, siblings{}, pairs{}, skinny{};
    Count best_tokens{}, best_batch{};
    double nonlinear_share{}, ssm_state_bytes{}, ssm_intermediate_bytes{};
    double alpha{}, gain{};
    double floor_ms{}, reference_ms{}, headroom_ms{};
};

[[nodiscard]] Advice advise(
    const Study& study,
    std::span<const Tensor> tensors,
    const std::optional<routing::Placement>& offload = {}
);
} // namespace proofline::transformation::gguf
