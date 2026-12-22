#pragma once

#include "proofline/discovery.hpp"
#include "proofline/projection_lp.hpp"

#include <array>
#include <functional>
#include <optional>
#include <span>

namespace proofline::transformation::projection {
using Axes = std::vector<std::vector<std::size_t>>;

struct Problem {
    std::vector<std::string> operands;
    std::string output;
    std::unordered_map<char, double> dimensions;
    std::string atomic;
};

struct Target {
    discovery::Machine machine;
    // Capacities in bytes in register, shared-memory and chip-cache order.
    std::array<double, 3> bytes;
};

struct Search {
    std::size_t pivot_limit, fill_rounds, balance_rounds;
    double tolerance;
    // Null represents the pure I/O study, zero requests greedy contractions.
    std::optional<std::size_t> exact_operand_limit;
};

struct Level {
    double bytes, words, minimum_io, objective;
    bool atomic_exceeds;
    std::vector<double> tiles;
};

enum class Binding { Compute, Memory, Launch };

struct Study {
    std::string free_axes;
    Axes projections;
    std::vector<Level> levels;
    double compulsory, work, compute_seconds, memory_seconds, floor_seconds;
    Binding binding;
    std::optional<std::array<discovery::Path, 3>> paths;
};

// Each certificate stores unrounded primal/dual numerators, their LP
// objective and the common denominator. Capped capacities use microbits.
inline constexpr std::int64_t scale = 1'000'000;

template <class Integer>
struct Certificate {
    std::vector<Integer> primal, dual;
    Integer objective, denominator;
};

template <class Integer>
struct Result {
    Study study;
    // Uncapped LP followed by the three capped LPs, empty for an atomic nest.
    std::vector<Certificate<Integer>> certificates;
};

namespace detail {
struct Prices {
    std::vector<double> primal, dual;
    double objective;
};

using Price =
    std::function<Prices(std::size_t, const Axes&, const std::vector<std::int64_t>&, std::size_t)>;

Study evaluate(const Problem&, const Target&, const Search&, const Price&);

// Keep exact arithmetic local to the LP and its witness. Both the ordinary
// and arbitrary-precision paths use the same domain accounting and tiling.
template <class Arithmetic>
Prices
price(
    Result<typename Arithmetic::Int>& context,
    std::size_t axes,
    const Axes& projections,
    const std::vector<std::int64_t>& capacities,
    std::size_t limit
) {
    using Int = typename Arithmetic::Int;
    auto [x, y, total, d] =
        discovery::projection_lp<Arithmetic>(axes, projections, capacities, limit);
    const Int zero(0), one(1);
    const auto add = [](const Int& a, const Int& b) {
        return Arithmetic::determinant(a, Int(1), b, Int(-1));
    };
    const auto ratio = [&](const Int& value) {
        if constexpr (requires { Arithmetic::ratio(value, d); })
            return Arithmetic::ratio(value, d);
        else
            return static_cast<double>(value) / static_cast<double>(d);
    };
    Prices prices;
    Int weight(0), sum(0);
    std::vector<Int> cover(axes, zero);
    for (const Int& value : x) {
        if (value < zero)
            throw std::runtime_error("Negative HBL tile exponent");
        sum = add(sum, value);
        prices.primal.push_back(ratio(value));
    }
    for (std::size_t j = 0; j < y.size(); ++j) {
        if (y[j] < zero)
            throw std::runtime_error("Negative HBL projection price");
        Int load(0);
        for (std::size_t i : projections[j]) {
            load = add(load, x[i]);
            cover[i] = add(cover[i], y[j]);
        }
        if (Arithmetic::determinant(Int(capacities[j]), d, load, one) < zero)
            throw std::runtime_error("HBL projection exceeds a capacity");
        weight = Arithmetic::determinant(y[j], Int(capacities[j]), weight, Int(-1));
        prices.dual.push_back(ratio(y[j]));
    }
    for (const Int& price : cover)
        if (price < d)
            throw std::runtime_error("Uncovered HBL axis");
    if (sum < total || total < sum || weight < total || total < weight)
        throw std::runtime_error("HBL primal/dual mismatch");
    prices.objective = ratio(total);
    context.certificates.push_back({std::move(x), std::move(y), std::move(total), std::move(d)});
    return prices;
}
} // namespace detail

template <class Arithmetic = discovery::WordArithmetic>
[[nodiscard]] Result<typename Arithmetic::Int>
analyze(const Problem& problem, const Target& target, const Search& search) {
    Result<typename Arithmetic::Int> result{};
    result.study = detail::evaluate(
        problem,
        target,
        search,
        [&](std::size_t axes,
            const Axes& projections,
            const std::vector<std::int64_t>& capacities,
            std::size_t limit) {
            return detail::price<Arithmetic>(result, axes, projections, capacities, limit);
        }
    );
    return result;
}
} // namespace proofline::transformation::projection
