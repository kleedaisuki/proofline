#pragma once

#include <proofline/nongemm.hpp>

namespace proofline::kernels {

struct MoeProblem {
    nongemm::Count hidden, ffn;
    bool gated;
    // Expert visit order determines exact ties in dominant-resource attribution.
    std::vector<nongemm::Count> routed;
};

struct MoeSearch {
    nongemm::Machine machine;
    occupancy::Limits limits;
    std::vector<nongemm::Count> block_m, block_n, block_k, warps, stages;
    occupancy::Count register_reserve, register_cap;
    double activation_bytes, weight_bytes;
};

enum class MoeStrategy : std::size_t { Grouped, Padded, Loop };

struct MoeChoice {
    nongemm::Count block_m, block_n, block_k;
    MoeStrategy strategy;
    nongemm::Count warps, stages;
    occupancy::Count registers, resident;
    double smem_bytes, occupancy_pct;
    double seconds, waste, efficiency;
    std::size_t binding;
};

struct MoePlan {
    double useful_flops{}, weight_bytes{}, compulsory_bytes{}, floor_seconds{};

    std::size_t feasible{}, register_rejections{}, shared_rejections{}, residency_rejections{};
    std::vector<MoeChoice> choices;
    std::array<std::optional<MoeChoice>, 3> best_by_strategy;

    [[nodiscard]] std::size_t
    attempted() const noexcept {
        return feasible + register_rejections + shared_rejections + residency_rejections;
    }
};

// Rank distinct (strategy, M, N) signatures while retaining the comparison
// across all strategies independently of the presentation limit.
[[nodiscard]] MoePlan
search_moe(const MoeSearch& request, const MoeProblem& problem, std::size_t top_k);

} // namespace proofline::kernels
