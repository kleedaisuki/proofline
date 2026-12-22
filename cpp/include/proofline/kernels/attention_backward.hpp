#pragma once

#include <proofline/kernels/attention_contract.hpp>
#include <proofline/performance/recipes.hpp>

namespace proofline::kernels::flash {

struct Gradients {
    bool query, key, value, mask;
};

struct BackwardRequest {
    Shape shape;
    std::uint64_t key_heads, value_heads;
    double query_bytes, key_bytes, value_bytes, output_bytes;
    double mask_bytes;
    std::vector<std::uint64_t> mask_shape;
    Gradients requested;
    bool packed, bias, mask, floating_mask, softcap, dropout, causal, bottom_right;
    std::int64_t left{-1}, right{-1};
    // The unfused manual path stores quadratic score matrices. A native
    // baseline instead prices the trace and retains every merge obligation.
    bool native_baseline;
    double baseline_bytes;
    std::size_t baseline_kernels;
};

struct Reduction {
    double adds{}, traffic{}, duration_us{};
};

struct BackwardPlan {
    Allocation allocation{};
    Count pairs{};
    Gradients active{}, partial{};
    bool empty{};
    double empty_write_bytes{}, empty_us{};
    std::uint64_t key_group{}, value_group{};
    std::uint64_t blocks{}, mask_writers{1}, ctas{}, row_ctas{};
    std::vector<unsigned> broadcast_axes;
    double wave_efficiency{}, reduction_occupancy{};
    double packed_score_width{}, lse_bytes{}, query_bytes{}, reread_bytes{};
    double query_part{}, key_part{}, value_part{}, mask_part{};
    double tensor{}, alu{}, sfu{};
    double traffic{}, baseline_traffic{}, duration_us{}, baseline_us{};
    Reduction preprocess, query_merge, kv_merge, mask_merge;
    enum class RowDomain { Valid, ArbitraryMask, EmptyLeadingRows } domain{};
};

[[nodiscard]] BackwardPlan plan_backward(
    const BackwardRequest& request,
    const Machine& machine,
    const Policy& policy,
    const fusion::TileSpace& tiles,
    const performance::AttentionAccounting& work,
    double max_registers,
    double backward_ratio
);
} // namespace proofline::kernels::flash
