#pragma once

#include "proofline/compiler.hpp"
#include "proofline/semantics/region.hpp"

#include <optional>
#include <span>
#include <variant>

namespace proofline::transformation {

// Estimates belong to a stage-fused cost model. They are alternatives for
// the analytical solver, not a certificate that a kernel is executable.
struct StageCost {
    double work{}, traffic{}, steps{};
};

struct MatrixStage {
    compiler::Dimension batch, m, k, n;
    std::optional<semantics::Id> projection_root;
    bool reassociable, nonlinear, external_merge;
    std::optional<double> input_bytes, parameter_bytes, output_bytes;
    std::uint64_t projection_view{};
};

struct ConvolutionStage {
    compiler::Dimension batch, input_channels, output_channels, height, width, kh, kw;
    bool unit_stride;
};

struct StageFacts {
    StageCost baseline;
    std::variant<std::monostate, MatrixStage, ConvolutionStage> operation;
    double activation_bytes{}, recompute_work{};
    bool needs_gradient{};
};

struct AlternativePolicy {
    bool matrix_chain, shared_input, winograd, fft, rematerialization;
    double write_cost, minimum_gain;
    std::size_t projection_min_count;
    compiler::Dimension winograd_channel_tile, fft_min_kernel;
    double fft_butterfly_cost, complex_multiply_cost;
};

struct Association {
    std::vector<compiler::Dimension> dimensions;
    double original_score, optimal_score;
    std::optional<StageCost> improvement;
};

struct PackedColumns {
    semantics::Id root;
    compiler::Dimension width;
    StageCost packed;
};

struct ConvolutionMethods {
    compiler::Dimension kh, kw;
    std::optional<double> winograd_work, fft_work;
    double tile_bytes;
};

struct Recompute {
    double work;
};

struct AlternativeGroup {
    std::vector<semantics::Id> members;
    StageCost baseline;
    std::variant<Association, PackedColumns, ConvolutionMethods, Recompute> choice;
};

// Facts follow Region::operations() order. Association claims stages before
// projection packing; activation storage is an independent training decision.
[[nodiscard]] std::vector<AlternativeGroup> enumerate_alternatives(
    const semantics::Region& region,
    std::span<const StageFacts> stages,
    double element_bytes,
    double sm_sram_bytes,
    bool training,
    const AlternativePolicy& policy,
    const expression::Expression& contraction
);
} // namespace proofline::transformation
