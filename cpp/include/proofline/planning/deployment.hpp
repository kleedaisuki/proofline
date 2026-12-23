#pragma once

#include "proofline/inference.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::planning::deployment {
using inference::Count;

// Snapshot of demand shared across a quantization sweep and every price offer.
// Raw (unrounded) deadlines apply to occupied devices, including collectives.
struct Scenario {
    Count prompt, generated;
    double prefix_hit, ttft_ms, tpot_ms;
    inference::Routing routing;
};

struct Policy {
    std::vector<Count> tp_degrees;
    double batch_growth;
    Count frontier_steps;
    double prefix_hit_cap, kv_pool_util, min_link_gbs, fallback_link_gbs;
    double fast_link_gbs, fast_collective_us, slow_collective_us, pd_min_speedup;
    bool chunked_prefill, allow_pd_disagg;
};

// Machine and precision have already been resolved against one resource profile.
// Usable capacity excludes the platform reserve; a zero link rate requests the
// policy fallback. A zero tariff is unknown and ranks after priced capacity.
struct Offer {
    inference::Machine machine;
    inference::Precision precision;
    Count devices;
    double usable_bytes, link_gbs, hourly_usd;
};

struct Rate {
    double tokens_per_second{};
    double usd_per_million{};
};

struct Batch {
    inference::BatchPoint latency;
    bool meets_slo;
    Rate output, total;
};

struct Split {
    Count degree, prefill_replicas, decode_replicas;
    inference::BatchPoint decode;
    Rate output;
};

enum class Mode { Infeasible, Prefill, Colocated, Disaggregated };

struct Outcome {
    Count degree{}, replicas{}, max_batch{};
    bool fits_vram{};
    Mode mode{Mode::Infeasible};
    // In a prefill-only study the objective is logical prompt tokens, including
    // cache hits. Otherwise it is generated tokens.
    Rate objective;
    std::optional<Batch> colocated;
    // May describe an alternative TP degree when the winner has no valid split.
    std::optional<Split> disaggregated;
    std::vector<Batch> grid;
    double weights_bytes{}, cache_bytes{}, fleet_hourly_usd{};

    [[nodiscard]] bool
    meets_slo() const noexcept {
        return mode != Mode::Infeasible;
    }
};

struct Comparison {
    std::size_t offer;
    Outcome outcome;
};

struct Recommendation {
    Outcome primary;
    std::vector<Outcome> sweep;
    std::vector<Comparison> economics;
    bool evaluate_expert_offload;
};

// Native application boundary. Construct once from policy and model snapshots;
// calls own all temporary state and may evaluate independent offers concurrently.
class Study {
public:
    Study(
        inference::Architecture model,
        inference::Coefficients costs,
        Scenario scenario,
        Policy policy
    );
    [[nodiscard]] Outcome assess(const Offer& offer) const;
    [[nodiscard]] std::vector<Outcome> sweep(std::span<const Offer> precisions) const;
    [[nodiscard]] std::vector<Comparison> compare(std::span<const Offer> offers) const;
    [[nodiscard]] Recommendation
    fit(const Offer& primary,
        std::span<const Offer> precisions,
        std::span<const Offer> comparisons) const;

private:
    inference::Architecture model_;
    inference::Coefficients costs_;
    Scenario scenario_;
    Policy policy_;
    inference::Request request_;
    Count prefill_tokens_;
};
} // namespace proofline::planning::deployment
