#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace proofline::pareto {

/// Return original indices of all undominated rows of a row-major objective
/// matrix. Every column is minimized. A dominates B if A <= B + tolerance
/// everywhere and A < B - tolerance somewhere. Ties retain their input order.
/// Omitted tolerances mean exact comparisons. +/-infinity are ordered, NaN is not.
[[nodiscard]] std::vector<std::size_t>
frontier(std::span<const double> rows, std::size_t columns, std::span<const double> tolerance = {});

} // namespace proofline::pareto
