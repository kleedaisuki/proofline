#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace proofline::discovery {
struct WordArithmetic {
    using Int = std::int64_t;

    static unsigned
    width(Int value) {
        // Magnitude in unsigned arithmetic also covers the most negative integer.
        const auto bits = static_cast<std::uint64_t>(value);
        return static_cast<unsigned>(std::bit_width(value < 0 ? 0 - bits : bits));
    }

    static Int
    determinant(Int a, Int b, Int c, Int d) {
        // Two products strictly below 2^62 leave one bit for subtraction
        // and one for sign. Larger tableaux are replayed with wide integers.
        if (width(a) + width(b) > 62 || width(c) + width(d) > 62) {
            throw std::overflow_error("projection LP requires wider products");
        }
        return a * b - c * d;
    }

    static Int
    divide(Int a, Int b) {
        return a / b;
    }
};

// Maximize sum(x) subject to x >= 0 and sum(x[k] for k in row) <= capacity[row].
// The objective and primal share the input capacities' units; dual prices are
// dimensionless. All three are returned as numerators with a common denominator.
// A caller can instantiate the identical pivot loop with arbitrary-precision
// integer operations when the checked machine-word implementation overflows.
template <class Arithmetic = WordArithmetic>
auto
projection_lp(
    std::size_t axes,
    const std::vector<std::vector<std::size_t>>& projections,
    const std::vector<std::int64_t>& capacity,
    std::size_t pivot_limit
) {
    using Int = typename Arithmetic::Int;
    const Int zero(0);
    const Int one(1);
    const std::size_t rows = projections.size();
    if (capacity.size() != rows || axes == std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("Invalid projection LP dimensions");
    }

    // Keep only nonbasic columns. A basic slack column is an implicit unit
    // vector, which bounds storage by O(rows * axes), even for many tensors.
    std::vector<std::vector<Int>> tab(rows + 1, std::vector<Int>(axes + 1, zero));
    std::vector<std::size_t> basic(rows);
    std::vector<std::size_t> free(axes);
    for (std::size_t i = 0; i < rows; ++i) {
        if (capacity[i] < 0) {
            throw std::invalid_argument("Negative projection capacity");
        }
        for (std::size_t axis : projections[i]) {
            if (axis >= axes) {
                throw std::invalid_argument("Projection index out of range");
            }
            tab[i][axis] = one;
        }
        tab[i][axes] = Int(capacity[i]);
        basic[i] = axes + i;
    }
    for (std::size_t j = 0; j < axes; ++j) {
        free[j] = j;
        tab[rows][j] = Int(-1);
    }

    Int denominator = one;
    for (std::size_t iteration = 0;; ++iteration) {
        // Bland's rule uses original variable IDs, not the current positions.
        std::size_t enter = axes;
        for (std::size_t j = 0; j < axes; ++j) {
            if (tab[rows][j] < zero && (enter == axes || free[j] < free[enter])) {
                enter = j;
            }
        }
        if (enter == axes) {
            break;
        }
        if (iteration == pivot_limit) {
            throw std::runtime_error(
                "Projection LP exhausted the configured simplex iteration limit"
            );
        }
        std::size_t leave = rows;
        for (std::size_t i = 0; i < rows; ++i) {
            if (!(tab[i][enter] > zero)) {
                continue;
            }
            if (leave == rows) {
                leave = i;
                continue;
            }
            const Int difference = Arithmetic::determinant(
                tab[i][axes],
                tab[leave][enter],
                tab[leave][axes],
                tab[i][enter]
            );
            if (difference < zero || (!(difference > zero) && basic[i] < basic[leave])) {
                leave = i;
            }
        }
        if (leave == rows) {
            throw std::invalid_argument("Unbounded projection LP: an axis has no covering tensor");
        }

        // Fraction-free Gauss-Jordan pivot: the represented dictionary is
        // tab / denominator. Its next denominator is the pivot numerator.
        // Each entry is a minor of the original integer tableau, so division
        // by the previous basis determinant is exact (Bareiss recurrence).
        const Int pivot = tab[leave][enter];
        for (std::size_t i = 0; i <= rows; ++i) {
            if (i == leave) {
                continue;
            }
            const Int factor = tab[i][enter];
            for (std::size_t j = 0; j <= axes; ++j) {
                if (j != enter) {
                    const Int numerator =
                        Arithmetic::determinant(tab[i][j], pivot, factor, tab[leave][j]);
                    tab[i][j] = Arithmetic::divide(numerator, denominator);
                }
            }
            tab[i][enter] = Int(-factor);
        }
        tab[leave][enter] = denominator;
        denominator = pivot;
        std::swap(basic[leave], free[enter]);
    }
    std::vector<Int> primal(axes, zero);
    std::vector<Int> dual(rows, zero);
    for (std::size_t i = 0; i < rows; ++i) {
        if (basic[i] < axes) {
            primal[basic[i]] = tab[i][axes];
        }
    }
    for (std::size_t j = 0; j < axes; ++j) {
        if (free[j] >= axes) {
            dual[free[j] - axes] = tab[rows][j];
        }
    }
    return std::make_tuple(std::move(primal), std::move(dual), tab[rows][axes], denominator);
}
} // namespace proofline::discovery
