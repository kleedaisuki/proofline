#pragma once

#include "proofline/resources/memory_tier.hpp"
#include "proofline/storage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace proofline::graph {

struct GemmDesc {
    double m{};
    double n{};
    double k{};
    double batch{1.};
    double b_a{2.};
    double b_b{2.};
    double b_c{2.};
    bool aliased_ab{false};
    bool output_materialized{true};
    bool g_a{false};
    bool g_b{false};
    double a_param_fraction{0.};
    double b_param_fraction{0.};
};

struct SdpaDesc {
    double batch{1.};
    double h_q{1.};
    double h_kv{1.};
    double n_q{};
    double n_k{};
    double d_q{};
    double d_v{};
    double b_q{2.};
    double b_k{2.};
    double b_v{2.};
    double b_o{2.};
    bool causal{false};
    bool bottom_right{false};
    bool g_q{true};
    bool g_k{true};
    bool g_v{true};
    bool allow_saved_p{false};
};

using Contraction = std::variant<std::monostate, GemmDesc, SdpaDesc>;

struct SdpaActiveCounts {
    double pairs_per_head{};
    double n_q_eff{};
    double n_k_eff{};
};

// Costs count FLOPs, bytes and dependent steps. Rates use seconds throughout.
struct Costs {
    double work{};
    double dx{};
    double dw{};
    double traffic{};
    double store_traffic{};
    double remat_traffic{};
    double tiled_traffic{};
    double tiled_backward{};
    double saved_bytes{};
    double recompute_work{};
    double steps{1};
    double gradient_steps{1};
    bool gradient_input{true};
    bool gradient_parameter{true};
    Contraction contraction{};
};

using Id = std::int64_t;

struct Node {
    Id id;
    Costs costs;
    std::vector<Id> parents;
};

struct Boundary {
    double inputs{};
    double parameters{};
    double outputs{};
    double diff_inputs{};
    double trainable_parameters{};
    double diff_outputs{};
    bool has_grad_boundary{false};
};

// Shared by floating-point graph plans and the exact boundary ledger.
// Excess traffic above each stage's minimum cannot cover compulsory I/O.
template <class Quantity>
struct ForwardTraffic {
    Quantity compulsory, minimum;
};

template <class Q>
[[nodiscard]] ForwardTraffic<Q>
forward_traffic(
    const Q& input_output,
    const Q& parameters,
    const Q& stage_traffic,
    const Q& tiled_excess,
    const Q& largest_spill
) {
    const Q compulsory = input_output + std::min(parameters, stage_traffic);
    return {compulsory, std::max(compulsory + tiled_excess, largest_spill)};
}

struct Machine {
    double throughput{};
    double bandwidth{};
    double step_seconds{};
    double dispatch_seconds{};
    resources::MemoryHierarchy hierarchy{};
    resources::CacheRegime cache_regime{resources::CacheRegime::Cold};
    bool allow_peer_bypass{true};
};

enum class Phase {
    Forward,
    TrainStore,
    TrainRemat,
    PersistentForward,
    PersistentTrain,
    TrainOptimal
};

struct TierEstimate {
    std::string level_name;
    double compulsory_bytes{};
    double hk_bytes{};
    double traffic_bytes{};
    double bandwidth_bps{};
    double seconds{};
};

struct Estimate {
    double forward_work{};
    double backward_work{};
    double forward_steps{};
    double backward_steps{};
    double forward_floor{};
    double forward_stages{};
    double forward_eager{};
    double work{};
    double steps{};
    double compulsory{};
    double minimum_io{};
    double stage_traffic{};
    double floor{};
    double stages{};
    double compute_seconds{};
    double memory_seconds{};
    double tiled_seconds{};
    double serial_seconds{};
    std::size_t preferred_recomputations{};
    std::vector<TierEstimate> tiers{};
    std::string binding_tier{};
};

// Exact L1 contraction I/O kernels (Theorems 2.1-2.4, 3.2, 4.1-4.2).
[[nodiscard]] SdpaActiveCounts
sdpa_active_counts(double n_q, double n_k, bool causal, bool bottom_right = false) noexcept;

[[nodiscard]] double sdpa_f_seg_exact(double L, double d_out, double d_eff_sq) noexcept;

[[nodiscard]] double gemm_compulsory_fwd(const GemmDesc& desc) noexcept;
[[nodiscard]] double gemm_compulsory_bwd(const GemmDesc& desc) noexcept;

[[nodiscard]] double gemm_hk_exact(
    const GemmDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool backward = false
) noexcept;

[[nodiscard]] double gemm_io_exact(
    const GemmDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool backward = false
) noexcept;

[[nodiscard]] double sdpa_compulsory_fwd(const SdpaDesc& desc) noexcept;
[[nodiscard]] double sdpa_compulsory_bwd(const SdpaDesc& desc, bool allow_saved_p = false) noexcept;

[[nodiscard]] double sdpa_hk_fwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sdpa_hk_bwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sdpa_io_fwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sdpa_io_bwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool allow_saved_p = false
) noexcept;

// An immutable numerical snapshot. The dependency graph is reduced to its
// critical chains at compile time, so evaluating another machine needs no edges.
class Plan {
public:
    Plan(
        std::span<const Node> nodes,
        Boundary boundary,
        StorageScale scale = {},
        std::span<const double> parameter_reads = {}
    );
    [[nodiscard]] Estimate evaluate(const Machine& machine, Phase phase) const;
    [[nodiscard]] std::vector<Estimate> sweep(std::span<const Machine> machines, Phase phase) const;

private:
    std::vector<Costs> stages_;
    Boundary boundary_;
    double forward_work_{};
    double backward_work_{};
    double persistent_backward_work_{};
    double forward_steps_{};
    double backward_steps_{};
    double forward_traffic_{};
    double store_traffic_{};
    double remat_traffic_{};
    double forward_compulsory_{};
    double forward_minimum_{};
    double store_minimum_{};
    double remat_minimum_{};
    double train_compulsory_{};
    double persistent_forward_{};
    double persistent_train_{};
    double eff_diff_inputs_{};
    double eff_trainable_params_{};
    double eff_diff_outputs_{};
    bool has_grad_{false};
    double monostate_fwd_excess_{};
    double monostate_max_fwd_{};
    double monostate_bwd_excess_{};
    double monostate_max_bwd_{};
    double monostate_max_persistent_bwd_{};
};

[[nodiscard]] double gemm_io(
    double m,
    double n,
    double k,
    double batch,
    double element_bytes,
    double compulsory,
    double fast_bytes
) noexcept;
[[nodiscard]] double sdpa_io(
    double heads,
    double queries,
    double keys,
    double dimension,
    double element_bytes,
    double compulsory,
    double fast_bytes,
    bool causal
) noexcept;
} // namespace proofline::graph
