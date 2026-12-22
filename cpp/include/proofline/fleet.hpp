#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace proofline::fleet {

using Count = std::int64_t;

// Link throughput is decimal GB/s, tier startup and collective durations are us.
// The same physical fabric may be shared differently at each call site.
enum class Operation { reduce, scatter, gather, exchange, send };

struct Link {
    double bandwidth;
    double latency;
    double barrier;
};

struct Network {
    Count scale_up_size, leaf_size, ranks_per_node;
    Link scale_up, leaf, spine;
    bool multicast, symmetric, sharp;
    Count local_sms, remote_sms;
    double oversubscription, ecmp, congestion;
    double bandwidth_floor, leaf_penalty, spine_latency_weight, congestion_latency_weight;
    double hop_penalty, sharp_limit, overlap_residual;
    [[nodiscard]] Link effective_leaf(double load) const;
    [[nodiscard]] Link effective_spine(double load) const;
};

struct Transfer {
    double setup_us{}, transfer_us{}, bytes{};

    [[nodiscard]] double
    duration() const noexcept {
        return setup_us + transfer_us;
    }
};

struct Collective {
    Count local_ranks{1}, leaf_ranks{1}, leaves{1};
    Transfer local, leaf, spine;
    double duration_us{};
    Count sms{};

    [[nodiscard]] double
    bytes() const noexcept {
        return local.bytes + leaf.bytes + spine.bytes;
    }
};

[[nodiscard]] Collective collective(
    const Network& network,
    Operation op,
    double bytes,
    Count ranks,
    Count stride,
    double skew,
    double share,
    double load,
    bool symmetric,
    bool overlap
);

struct Tail {
    double jitter_cv, tail_probability, slowdown;
};

struct Straggler {
    double multiplier, jitter, heavy;
};

[[nodiscard]] double normal_quantile(double p);
[[nodiscard]] Straggler straggler(Count ranks, Tail tail, std::optional<double> quantile = {});
[[nodiscard]] double erlang_c(Count servers, double rho);

struct Wait {
    double probability, mean, p50, p95, p99;
};

[[nodiscard]] Wait
wait(double service_ms, double service_cv, double arrival_cv, Count servers, double rho);

struct Depth {
    Count steps;
    double weight;
};

struct BatchMoments {
    double mean, cv, expected_max;
    Count p50, p95, p99;
};

[[nodiscard]] BatchMoments moments(std::span<const Depth> distribution, Count batch);

struct Model {
    Count layers, moe_layers, attention_layers;
    double width, query_heads, kv_heads, head_width, vocab;
    double experts, top_k, expert_unit, active_experts_per_layer;
    double backbone_layer, embeddings, active_params, total_params;
    double weight_bytes, activation_bytes;
};

struct Device {
    Count sms;
    double flops_per_sec, bytes_per_sec, step_seconds, vram_bytes, host_gbs;
};

enum class Pipeline { simple, interleaved, split_backward, bidirectional };

struct Layout {
    Count dp, tp, pp, cp, ep;
    int zero;
    Pipeline pipeline;
    bool overlap, sequence_parallel;
};

struct Checkpoint {
    double remat, traffic, stored, weight_reads;
};

struct Training {
    Count ranks, sequence, batch, micro_batch, chunks;
    double skew, efficiency;
    Checkpoint activation;
    double optimizer_bytes, gradient_bytes, duplicate_weights, inflight_multiplier;
    double min_ep_share, max_ep_share, min_compute_fraction;
    Count min_overlap_sms, max_overlap_sms, overlap_divisor;
    double launches_per_layer, ep_overlap, ep_overlap_async, dual_ep_overlap, dual_ep_overlap_async;
    double compute_overlap, tp_exposure, sp_exposure, cp_overlap, pp_exposure;
    double sparse_bubble, full_bubble, dual_short_factor, dp_overlap, zero_overlap;
    double local_load, remote_load, contended_load, tensor_load, context_load, pipeline_load;
};

// Policy selects the storage path. The mechanism only sees its startup, throughput,
// overlap and failure process, so custom storage media use the same calculation.
struct Recovery {
    Tail stragglers;
    double gpu_afr, node_afr, restart_min;
    double checkpoint_gbs, pause_seconds;
    bool asynchronous;
    std::optional<double> interval_min;
    double min_interval, max_interval;
};

struct Reliability {
    Count nodes;
    double mtbf_hours, snapshot_bytes, stall_seconds, drain_seconds;
    double optimal_min, active_min, overhead, recovery, ettr;
};

struct Step {
    Count micro_batches, micro_batch;
    double weights, gradients, optimizer, activations;
    double sm_fraction, bubble_fraction, ep_share, dp_share;
    bool contention;
    Collective ep, dp;
    double compute_us, hbm_us, tp_us, ep_us, cp_us, pp_us, bubble_us, dp_us, optimizer_us;
    double ideal_ms, elapsed_ms, ideal_mfu, mfu, tokens_per_second;
    Straggler stragglers;
    Reliability reliability;

    [[nodiscard]] double
    vram() const noexcept {
        return weights + gradients + optimizer + activations;
    }

    [[nodiscard]] double
    goodput() const noexcept {
        return tokens_per_second * reliability.ettr;
    }
};

[[nodiscard]] double mtbf_hours(Count ranks, Count nodes, double gpu_afr, double node_afr);
[[nodiscard]] std::vector<Step> train(
    const Model& model,
    const Device& device,
    const Network& network,
    const Training& workload,
    const Recovery& recovery,
    std::span<const Layout> layouts
);

struct Service {
    Model model;
    Device device;
    Network fabric;
    double backbone_bytes, expert_bytes, kv_per_token, context, skew, launches, load;
    Tail tail;
};

struct Prefill {
    double mean, p50, p95, p99;
};

struct Decode {
    double mean, p95, p99, compute, hbm, communication, p99_multiplier;
    Collective ep;
};

[[nodiscard]] Prefill
prefill(const Service& service, Count tp, Count ep, Prefill prompts, double hit_rate, double depth);
[[nodiscard]] std::vector<Decode> decode(
    const Service& service,
    Count tp,
    Count ep,
    std::span<const Count> batches,
    std::span<const double> depths
);
} // namespace proofline::fleet
