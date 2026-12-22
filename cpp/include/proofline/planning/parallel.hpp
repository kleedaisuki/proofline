#pragma once
#include "proofline/distributed.hpp"
#include "proofline/inference.hpp"
#include <optional>
#include <span>
#include <variant>

namespace proofline::planning::parallel {
using distributed::Count;

// The application receives a snapshot. All rates use units per microsecond;
// capacity is usable bytes after the caller's reserve.
struct Target {
    distributed::Fabric fabric;
    double matrix_rate, scalar_rate, bandwidth, launch_us, usable;
    Count shared_sms, standard_sms, symmetric_sms;
    bool pcie;
    double min_compute_fraction, async_fraction, gradient_overlap, shardable_fraction;
};

struct Strategy {
    Count dp, tp, pp, cp, ep, microbatches, zero;
    bool sequence, symmetric, async_tp;
    double skew;
    bool operator==(const Strategy&) const = default;
};

struct Microbatch {
    Count samples, blocks, attention_blocks;
    double activation_message, kv_message, attention_work;
    distributed::Module module;
};

struct Training {
    bool training;
    std::vector<Microbatch> profiles;
};
enum class Phase { prefill, decode, both };

struct Generation {
    inference::Architecture model;
    inference::Coefficients costs;
    double weight_bytes, activation_bytes, kv_bytes, state_elements, top_k;
    Count prompt, generated, batch;
    Phase phase;
};

using Workload = std::variant<Training, Generation>;

struct ModuleCost {
    distributed::Partition rank;
    distributed::Step step;
    double available_share, exposed, hidden, link_bytes;
    Count sms;
    distributed::Axes exposed_axes, hidden_axes;
};

struct GenerationCost {
    distributed::Trajectory prefill, decode;
    Count expert_degree, microbatches;
    double weights, cache, saving_ms;
};

struct Estimate {
    Strategy strategy;
    Count local_batch;
    double static_bytes, activation_bytes;
    bool fits;
    double latency_us, throughput;
    std::string bottleneck;
    std::variant<ModuleCost, GenerationCost> cost;

    [[nodiscard]] double
    peak() const {
        return static_bytes + activation_bytes;
    }
};

enum class Objective { throughput, latency, pareto };

struct Search {
    Count world, batch;
    std::vector<Count> zero_stages;
    std::vector<bool> sequence_options, symmetric_options;
    double skew;
    Objective objective;
};

struct Recommendation {
    Count candidates{}, fitting{};
    std::optional<double> least_bytes;
    std::vector<Estimate> frontier;
    std::optional<Estimate> best, comparison, toggled, larger;
    std::optional<std::pair<double, double>> protocol_us;
};

// Framework adapters trace each shape once; the optimizer then runs without callbacks.
[[nodiscard]] std::vector<Count>
required_batches(const Search& search, Count blocks, bool attention);
[[nodiscard]] Estimate
evaluate(const Target& target, const Workload& workload, const Strategy& strategy);
[[nodiscard]] Recommendation
recommend(const Target& target, const Workload& workload, const Search& search);
} // namespace proofline::planning::parallel
