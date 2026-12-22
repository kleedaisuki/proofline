#pragma once

#include "proofline/expression.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace proofline::compiler {

using Dimension = std::uint64_t;
using Index = std::size_t;
using Edge = std::pair<Index, Index>;

// For n input matrices, step k reads two earlier slots and writes slot n+k.
// The executable order, rather than a scalar estimate alone, is shared by the
// abstract cost pass and FX lowering.
struct ChainPlan {
    double work{};
    double written_elements{};
    std::vector<Edge> steps;
};

// The built-in work model; custom callers can supply a replacement tape.
[[nodiscard]] const expression::Expression& default_contraction();

// The expression frame is (batch * rows * inner * columns, real_pair_factor, bias_adds).
// A plan represents a pure real product and therefore fixes the last two slots to (1, 0).
ChainPlan matrix_chain(
    std::span<const Dimension> dimensions,
    double write_cost = 0,
    const expression::Expression& contraction = default_contraction(),
    Dimension batch = 1
);

// A child points into the same topologically ordered table of single-use
// products. A missing child is a leaf: an input, shared result, or barrier.
struct Product {
    Dimension rows;
    Dimension inner;
    Dimension columns;
    Dimension batch;
    std::optional<Index> left;
    std::optional<Index> right;
};

struct ProductTree {
    Index root;
    std::vector<Index> members;
    // Leaf references: (product index, operand number).
    std::vector<Edge> leaves;
    std::vector<Dimension> dimensions;
    double original_work{};
    double original_written_elements{};
    ChainPlan plan;
};

std::vector<ProductTree> plan_products(
    std::span<const Product> products,
    double write_cost,
    const expression::Expression& contraction
);

struct ConvolutionCost {
    double winograd_work;
    double tile_bytes;
    double fft_work;
};

ConvolutionCost convolution_cost(
    Dimension batch,
    Dimension channels_in,
    Dimension channels_out,
    Dimension height,
    Dimension width,
    double element_bytes,
    Dimension channel_tile,
    double fft_butterfly_cost,
    double complex_multiply_cost
);

} // namespace proofline::compiler
