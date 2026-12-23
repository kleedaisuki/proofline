#pragma once

#include <proofline/fleet.hpp>

namespace proofline::planning::serving {

using fleet::Count;

enum class Mode { automatic, colocated, disaggregated };
enum class TransferPath { automatic, scale_up, leaf, spine };
enum class Router { kv_aware, round_robin };
enum class Limit { none, memory, ranks };
enum class Bottleneck { prefill, decode, transfer };

// The caller can supply either an empirical histogram or mean/CV pairs.
// Histogram weights are relative and need not sum to one.
struct Bucket {
    double weight, prompt, generation;
};

struct Demand {
    double prompt, generation, prompt_cv, generation_cv;
    std::vector<Bucket> histogram;
    std::optional<double> arrival_qps;
    double arrival_cv, ttft_slo_ms, tpot_slo_ms;
    // Sorted, normalized support. Empty means one pass per token.
    std::vector<fleet::Depth> depth;
    bool synchronous;
};

struct Policy {
    std::vector<Count> ep;
    Count min_wide_ep, split_pool_minimum, auto_prefill_ep;
    std::vector<Count> colocated_batches, decode_batches;
    double colocated_growth, decode_growth;
    Count split_limit;
    std::vector<double> split_fractions;
    double launches, congestion_load, tail_probability, slowdown;
    double round_robin_decay, prefix_floor, prefix_decay, imbalance_max, imbalance_growth;
    double kv_leaf_load, kv_spine_load, kv_congestion_cap, kv_saturation;
    double kv_median_delay, kv_p95_delay, kv_reuse, layerwise_exposure;
    double target_utilization, max_utilization, pd_threshold, overload_weight;
    double hol_mean, hol_p95, hol_p99, chunked_p95, chunked_p99, compaction_overhead;
};

struct Request {
    fleet::Model model;
    fleet::Device device;
    fleet::Network fabric;
    double backbone_bytes, expert_bytes, kv_per_token, pool_fraction;
    Count world_size;
    double hourly_usd_per_rank, skew, jitter;
    std::optional<Count> prefill_tp;
    Count prefill_ep;
    std::optional<Count> decode_tp, decode_ep;
    Mode mode;
    double prefix_hit;
    Router router;
    TransferPath transfer;
    bool layerwise, chunked;
    Demand demand;
    Policy policy;
};

struct Traffic {
    fleet::Prefill prompts;
    double generation, prompt_cv, generation_cv;
};

struct Latencies {
    double p50, p95, p99;
};

struct Throughput {
    bool meets_slo;
    double hit_rate, imbalance, capacity, evaluated, utilization;
    Latencies ttft_ms, tpot_ms;
    double wait_p99_ms, output_tps, usd_per_million;
};

struct DepthProfile {
    Count batch;
    fleet::BatchMoments moments;
    double waste_percent, continuous, speedup;
};

[[nodiscard]] DepthProfile
depth_profile(std::span<const fleet::Depth> distribution, Count batch, double compaction);

struct Colocated {
    Count group, replicas;
    Limit limit;
    Count batch{};
    Throughput throughput{};
    double blocking_ms{};
    std::optional<DepthProfile> depth{};
};

struct Pool {
    Count tp, ep, size;
};

struct Transfer {
    TransferPath path;
    double bytes, raw_ms, exposed_ms, capacity_gbs, capacity_qps, utilization;
    bool saturated;
};

struct Disaggregated {
    Limit limit;
    Pool prefill{}, decode{};
    Count prefill_replicas{}, decode_replicas{}, idle_gpus{}, batch{};
    Throughput throughput{};
    Transfer kv{};
    double prefill_qps{}, decode_qps{}, straggler{};
    fleet::Collective exchange{};
    Bottleneck bottleneck{};
    std::optional<DepthProfile> depth{};
};

struct Plan {
    Traffic traffic;
    double kv_per_request;
    std::optional<Colocated> colocated;
    std::optional<Disaggregated> disaggregated;
    Mode selected;
    std::optional<DepthProfile> diagnostic_depth{};
};
} // namespace proofline::planning::serving

namespace proofline::planning {
// Search both candidate families under a single immutable workload and tariff.
[[nodiscard]] serving::Plan plan_cluster_serving(const serving::Request& request);
} // namespace proofline::planning
