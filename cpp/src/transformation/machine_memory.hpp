#pragma once

#include "proofline/compiler.hpp"

#include <functional>

namespace proofline::transformation::machine {

struct MemoryOrder {
    std::vector<compiler::Edge> steps;
    double peak_bytes{}, score{};
};

// Half-open intervals in the original operand order. Storage returns the
// raw output size of [i,j). Price(i,k,j) gives additive latency (or work)
// and the extra device workspace held during this particular multiplication.
using Storage = std::function<double(std::size_t, std::size_t)>;
using Price = std::function<std::pair<double, double>(std::size_t, std::size_t, std::size_t)>;

// Exact frontier for left-before-right execution, in increasing peak bytes.
// Resident factors and the common final result are outside the temporary budget.
[[nodiscard]] std::vector<MemoryOrder>
memory_orders(std::size_t factors, const Storage& bytes, const Price& price);

} // namespace proofline::transformation::machine
