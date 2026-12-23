#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <proofline/layout.hpp>
#include <span>
#include <stdexcept>

namespace proofline::kernels {

// Vector load/store phases use a fixed byte budget per lane. Matrix
// instructions require their own mapping and are outside this model.
[[nodiscard]] inline layout::Bytes
bank_phase_lanes(layout::Bytes warp, layout::Bytes vector_bytes, layout::Bytes phase_lane_bytes) {
    if (!warp || !vector_bytes || !phase_lane_bytes)
        throw std::invalid_argument("phase geometry must be positive");
    return std::max<layout::Bytes>(
        1,
        warp / std::max<layout::Bytes>(1, vector_bytes / phase_lane_bytes)
    );
}

struct BankGeometry {
    layout::Bytes count, width, warp, phase_lane_bytes;
};

struct PaddingChoice {
    layout::Bytes elements, degree;
};

struct SwizzleChoice {
    std::size_t index;
    layout::Bytes degree;
};

struct BankRepair {
    // An unaligned original tile has no executable baseline and can only
    // be repaired by changing its stride. An aligned tile always has a score.
    std::optional<layout::Conflicts> baseline;
    std::optional<PaddingChoice> padding;
    std::optional<SwizzleChoice> swizzle;
};

[[nodiscard]] BankRepair repair_banks(
    layout::Tile tile,
    layout::Axis axis,
    BankGeometry geometry,
    std::span<const layout::Swizzle> permutations
);

} // namespace proofline::kernels
