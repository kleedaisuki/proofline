#pragma once

#include <optional>
#include <proofline/kernels/attention_contract.hpp>
#include <proofline/performance/recipes.hpp>

namespace proofline::kernels::flash {

struct Forward {
    Shape shape;
    // Explicit storage sizes account for broadcasting and packed tensors. A
    // missing value derives a dense extent from the independent Q/K/V shapes.
    std::optional<double> q_bytes, k_bytes, v_bytes, output_bytes;
    double mask_bytes{};
    bool masked{}, causal{}, softcap{}, dropout{};
    bool bottom_right{};
    std::int64_t left{-1}, right{-1};
    bool native_sdpa{}, absorbed_gqa{}, packed{}, aliased_qk{};
    bool inference{true};
    double max_registers{255};
};

struct Access {
    double traffic;
    std::optional<double> output;
};

struct ForwardPlan {
    Allocation tile{};
    Count group{1}, split{1}, base_ctas{}, ctas{}, pairs{}, reduction_ctas{};
    std::optional<Count> key_group{}, value_group{};
    double wave{}, output{}, unfused{}, main{}, partial_output{}, lse{}, reduction{};
    double work{}, reduction_work{};
    double unfused_us{}, main_us{}, reduction_us{}, reduction_occupancy{};
    bool empty{};
};

// Policy order defines candidate preference, not the standalone SDPA tuning
// objective. The chosen split owns both its producer and its reducer costs.
[[nodiscard]] ForwardPlan plan_forward(
    const Forward& request,
    const Machine& machine,
    const Policy& policy,
    const fusion::TileSpace& tiles,
    const performance::AttentionAccounting& accounting,
    std::span<const Access> baseline = {}
);

[[nodiscard]] fusion::TileSpace tile_space(
    std::span<const std::uint32_t> rows,
    std::span<const std::uint32_t> columns,
    std::span<const std::uint32_t> threads,
    Count wide_threshold,
    bool backward
);
} // namespace proofline::kernels::flash
