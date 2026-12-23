#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace proofline::transformation {

struct GradientWork {
    std::int64_t op;
    double dx_flops;
    double dw_flops;
};

struct GradientKernel {
    std::vector<std::int64_t> operations;
    bool recomputation;
    bool infeasible;
    bool spatial_reduction;
    double unfused_us;
    double fused_us;
};

struct SavedActivation {
    bool compact_lse;
    double bytes;
    double traffic_saved_bytes;
};

struct GradientStep {
    bool infeasible;
    double activation_mb;
    double fused_us;
};

struct GradientStudy {
    GradientStep store;
    GradientStep recompute;
    double unfused_us;
    double backward_serial_us;
    double backward_overlap_us;
    double recompute_gflop;
    double fp32_flops_per_second;
    double bandwidth_bytes_per_second;
    std::size_t weight_kernels;
    std::size_t collapsed_attention;
    std::vector<GradientWork> work;
    std::vector<GradientKernel> kernels;
    std::vector<SavedActivation> activations;
};

// An absent saving means no prescription. A zero saving still represents
// an eligible memory-only or deterministic-reduction recommendation.
struct GradientAdvice {
    bool infeasible{};
    double joint_headroom_us{};
    double saved_mb{};
    double dx_gflop{};
    double dw_gflop{};
    double dw_share{};
    double recompute_us{};
    double step_delta_us{};
    double hbm_us{};
    std::optional<double> checkpoint_saving_us;
    std::optional<double> overlap_saving_us;
    std::optional<double> attention_saving_us;
    std::optional<double> spatial_saving_us;
    std::size_t compact_count{};
    double compact_mb{};
    double avoided_mb{};
    // Indices into the supplied kernel list retain the host's opaque IDs.
    std::vector<std::size_t> infeasible_kernels;
    std::vector<std::size_t> spatial_kernels;
};

[[nodiscard]] GradientAdvice advise_gradients(const GradientStudy& study);

} // namespace proofline::transformation
