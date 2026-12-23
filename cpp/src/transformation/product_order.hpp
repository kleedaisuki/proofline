#pragma once

#include "proofline/compiler.hpp"

#include <functional>

namespace proofline::compiler::detail {

// Keep the same interval recurrence, shape cache and postorder slot scheme
// for arithmetic and latency. Prices include any I/O of the priced kernel.
using Price = std::function<double(Dimension, Dimension, Dimension)>;
[[nodiscard]] std::vector<Edge>
order_products(std::span<const Dimension> dimensions, const Price& price);

// With mixed broadcast prefixes, equal M,K,N triples can have different
// batch multiplicities. Price the operand intervals [i,k) and [k,j) instead.
using IntervalPrice = std::function<double(Index, Index, Index)>;
[[nodiscard]] std::vector<Edge>
order_intervals(std::span<const Dimension> dimensions, const IntervalPrice& price);

[[nodiscard]] double multiply_work(
    const expression::Expression& contraction,
    Dimension m,
    Dimension k,
    Dimension n,
    Dimension batch
);
[[nodiscard]] std::vector<ProductTree> product_forest(std::span<const Product> products);

} // namespace proofline::compiler::detail
