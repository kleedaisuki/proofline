#include <bit>
#include <limits>
#include <numeric>
#include <proofline/kernels/bank_repair.hpp>

namespace proofline::kernels {
namespace {
using layout::Axis;
using layout::Bytes;
using layout::Tile;

// Rows and columns advance by a physical row; diagonals advance one
// additional scalar. A single legal vector start is aligned at the origin.
Bytes
stride_residue(Tile tile, Axis axis) {
    const Bytes width = tile.width / tile.element;
    if (tile.rows == 1 || (axis == Axis::diagonal && tile.cols == width))
        return 0;
    return (tile.stride % width + (axis == Axis::diagonal)) % width;
}

std::optional<PaddingChoice>
best_padding(
    Tile tile,
    Axis axis,
    layout::Banks banks,
    Bytes residue,
    Bytes period,
    Bytes baseline
) {
    std::optional<PaddingChoice> best;
    const Bytes maximum = std::numeric_limits<Bytes>::max();
    const Bytes step =
        tile.rows == 1 || (axis == Axis::diagonal && tile.cols == tile.width / tile.element)
            ? 1
            : tile.width / tile.element;
    // The aligned subsequence is ordered by strictly increasing storage.
    // Ties therefore retain the smallest possible allocation.
    for (Bytes pad = step - residue; pad <= period;) {
        if (pad > maximum - tile.stride)
            throw std::overflow_error("padded row stride exceeds 64 bits");
        Tile candidate = tile;
        candidate.stride += pad;
        const Bytes degree = layout::bank_conflicts(candidate, axis, banks, {}).degree;
        if (degree < baseline) {
            best = PaddingChoice{pad, degree};
            baseline = degree;
            if (degree == 1)
                break;
        }
        if (step > period - pad)
            break;
        pad += step;
    }
    return best;
}

std::optional<SwizzleChoice>
best_swizzle(
    Tile tile,
    Axis axis,
    layout::Banks banks,
    std::span<const layout::Swizzle> permutations,
    Bytes baseline
) {
    // A swizzle must preserve vector accesses throughout the matrix,
    // including rows outside a requested diagonal.
    if (stride_residue(tile, Axis::row))
        return std::nullopt;
    std::optional<SwizzleChoice> best;
    for (std::size_t i = 0; i < permutations.size(); ++i) {
        const layout::Swizzle swizzle = permutations[i];
        if (swizzle.shift < swizzle.bits
            || swizzle.base < static_cast<unsigned>(std::bit_width(tile.width - 1))
            || !layout::mapped_extent(tile, swizzle).fits)
            continue;
        Bytes degree = layout::bank_conflicts(tile, axis, banks, swizzle).degree;
        if (degree >= baseline)
            continue;
        if (axis == Axis::column)
            degree =
                std::max(degree, layout::bank_conflicts(tile, Axis::row, banks, swizzle).degree);
        if (degree < baseline) {
            best = SwizzleChoice{i, degree};
            baseline = degree;
            if (degree == 1)
                break;
        }
    }
    return best;
}
} // namespace

BankRepair
repair_banks(
    Tile tile,
    Axis axis,
    BankGeometry geometry,
    std::span<const layout::Swizzle> permutations
) {
    constexpr Bytes maximum = std::numeric_limits<Bytes>::max();
    if (!tile.element
        || !std::has_single_bit(tile.width)
        || tile.width % tile.element
        || !tile.rows
        || tile.cols < tile.width / tile.element
        || tile.stride < tile.cols
        || !geometry.width
        || !geometry.count
        || geometry.count > maximum / geometry.width)
        throw std::invalid_argument("invalid bank repair geometry");
    const layout::Banks banks{
        geometry.count,
        geometry.width,
        geometry.warp,
        bank_phase_lanes(geometry.warp, tile.width, geometry.phase_lane_bytes)
    };
    const Bytes cycle = banks.count * banks.width;
    const Bytes period = cycle / std::gcd(cycle, tile.element);
    const Bytes residue = stride_residue(tile, axis);
    BankRepair repair;
    if (!residue) {
        repair.baseline = layout::bank_conflicts(tile, axis, banks, {});
        if (repair.baseline->degree == 1)
            return repair;
        repair.swizzle = best_swizzle(tile, axis, banks, permutations, repair.baseline->degree);
    }
    repair.padding = best_padding(
        tile,
        axis,
        banks,
        residue,
        period,
        repair.baseline ? repair.baseline->degree : maximum
    );
    return repair;
}
} // namespace proofline::kernels
