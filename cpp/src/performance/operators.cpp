#include "proofline/operators.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace proofline::operators {
namespace {
using Count = std::uint64_t;

Count
add_product(Count total, Count a, Count b) {
    if (a && b > (std::numeric_limits<Count>::max() - total) / a)
        throw std::overflow_error("matrix band size exceeds uint64");
    return total + a * b;
}

// For each column j intersecting the strict lower triangle, the column
// contributes min(width, rows - j - 1) entries. Sum a rectangle and a ramp.
Count
below(Count total, Count rows, Count cols, std::int64_t extent) {
    const Count max_height = rows - 1;
    const Count width = extent < 0 ? max_height : std::min(max_height, Count(extent));
    const Count columns = std::min(max_height, cols);
    const Count plateau = std::min(columns, max_height - width);
    total = add_product(total, plateau, width);
    const Count ramp = columns - plateau;
    const Count endpoints = width + (rows - columns);
    return ramp % 2 ? add_product(total, ramp, endpoints / 2)
                    : add_product(total, ramp / 2, endpoints);
}
} // namespace

std::uint64_t
band_size(
    std::int64_t rows,
    std::int64_t cols,
    std::int64_t left,
    std::int64_t right,
    bool bottom_right
) {
    if (rows <= 0 || cols <= 0)
        return 0;
    // Rotation by 180 degrees exchanges the two anchors and the two half-bands.
    if (bottom_right)
        std::swap(left, right);
    const Count lower = below(std::min(rows, cols), rows, cols, left);
    return below(lower, cols, rows, right);
}
} // namespace proofline::operators
