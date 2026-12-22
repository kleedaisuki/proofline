#pragma once

#include <cstdint>
#include <vector>

namespace proofline::routing {
using Count = std::uint64_t;

struct Layer {
    Count tokens;
    Count experts;
    Count top_k;
    Count shared;
    Count ranks;
    Count tile;
    double width;
    double expert_params;
    double activation_flops;
    double gate_flops;
};

struct Rates {
    double tensor_flops;
    double scalar_flops;
    double bandwidth;
    double step_seconds;
    double weight_bytes;
    double activation_bytes;
};

struct Distribution {
    std::vector<Count> loads;
    Count active{};
    Count max_load{};
    Count min_active_load{};
    Count max_rank_load{};
    double work{};
    double padded_work{};
    double weight_bytes{};
    double total_bytes{};
    double seconds{};
};

struct Envelope {
    Distribution collapsed;
    Distribution uniform;
    Distribution concentrated;
    Distribution interpolated;
    double rank_optimistic_seconds;
    double expected_active;
};

[[nodiscard]] Envelope evaluate(const Layer& layer, const Rates& rates, double skew);
[[nodiscard]] Distribution
evaluate_loads(const Layer& layer, const Rates& rates, std::vector<Count> loads);

// GGUF headers and parametric architectures share the same residency algebra.
struct Footprint {
    Count layers;
    Count experts;
    Count top_k;
    Count verify_tokens;
    double backbone;
    double expert_pool;
    double host_table;
    double speculative;
    double state;
    double link_bytes_per_layer;
    double link_table_bytes;
};

struct Cache {
    Count global_layers;
    Count sliding_layers;
    Count window;
    Count budget;
    Count compression_stride;
    Count prompt;
    Count generated;
    double bytes_per_position;
};

struct Tiers {
    bool unified;
    double device_bytes;
    double host_bytes;
    double device_bandwidth;
    double host_bandwidth;
    double link_bandwidth;
};

struct Placement {
    double active_fraction;
    double pinned_bytes;
    double resident_fraction;
    Count resident_layers;
    double host_bytes;
    bool fits;
    double hybrid_seconds;
    double stream_seconds;
    double swap_seconds;
};

[[nodiscard]] Placement place(const Footprint& model, const Cache& cache, const Tiers& tiers);
} // namespace proofline::routing
